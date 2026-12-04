"""Device transports. Both have the same interface:

    dev.info()               -> dict(id, version, rows, cols, psum_bw, act_bw, irq_mode, clk_hz, link,
                                     link_gen, link_width, transport, path)
    dev.run(cmds)            -> (results, RunStats(cycles, err, cmd_done, wall, res_count, ...,
                                                   job_clocks, clk_hz))
    dev.reset()              CTRL.SOFT_RESET (job state, ERR, IRQ_STATUS, CYCLES; SRAMs kept)

Two kinds of time (device.md 7): RunStats.wall is how long the call took on this machine
(simulation and transport), RunStats.hw_time = job_clocks / clk_hz is the modelled hardware
time of the run: the bus clocks the device was BUSY, at CLK_HZ, over the modelled PCIe link.

PciTransport  /dev/welsi0 through the driver's ioctls (pcie/include/welsi_ioctl.h), fcntl.ioctl
              with ctypes structs, no compiled extension.
SimTransport  libwelsidev.so (pcie/include/welsi_dev.h) loaded with ctypes: run() uses
              welsi_dev_run_local; run_mmio() drives the registers and the DMA callbacks itself.

welsi.open(): /dev/welsi0 if it exists, else $WELSI_DEV_LIB, else the libwelsidev.so bundled in a
platform wheel, else (source tree) pcie/build/sim/libwelsidev.so.
"""
from __future__ import annotations

import ctypes
import errno
import fcntl
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import _paths, hw

DEFAULT_PATH = "/dev/welsi0"


class DeviceError(RuntimeError):
    def __init__(self, msg, stats=None):
        super().__init__(msg)
        self.stats = stats


@dataclass
class RunStats:
    cycles: int          # core clocks of this run (CYCLES register delta; = command entries played)
    err: int             # WELSI_ERR_* of the run
    cmd_done: int        # command entries executed
    wall: float          # seconds in the device call (simulation wall time, not hardware time)
    res_count: int       # result entries returned
    cycles_total: int | None = None   # CYCLES register after the run
    job_clocks: int | None = None     # bus clocks the device was BUSY (JOB_CLOCKS, summed over jobs)
    clk_hz: int | None = None         # CLK_HZ

    @property
    def hw_time(self) -> float | None:
        """Modelled hardware time of the run in seconds: job_clocks / clk_hz."""
        return self.job_clocks / self.clk_hz if self.job_clocks is not None and self.clk_hz else None

    @property
    def duty(self) -> float | None:
        """Fraction of the job's bus clocks in which the core clock ran: cycles / job_clocks."""
        return self.cycles / self.job_clocks if self.job_clocks else None


def n_captures(cmds: np.ndarray) -> int:
    caps = (cmds["w0"] >> np.uint64(49)) & np.uint64(0x1F)
    return int(sum(((caps >> np.uint64(i)) & np.uint64(1)).sum() for i in range(5)))


def _as_cmds(cmds) -> np.ndarray:
    a = np.ascontiguousarray(cmds)
    if a.dtype != hw.CMD_DTYPE:
        if a.dtype == np.uint8 and a.size % hw.CMD_BYTES == 0:
            a = a.view(hw.CMD_DTYPE)
        else:
            raise TypeError("cmds must be an array of welsi.hw.CMD_DTYPE (struct welsi_cmd)")
    return a


def _info_dict(id_, version, caps, transport, path, irq_mode=None, clk_hz=None, link=None) -> dict:
    d = dict(id=id_, version=version, caps=caps, transport=transport, path=str(path))
    d.update(hw.caps_fields(caps))
    d["id_ok"] = id_ == hw.ID_VALUE
    if irq_mode is not None:
        d["irq_mode"] = hw.IRQ_MODES.get(irq_mode, str(irq_mode))
    d["clk_hz"] = clk_hz
    gen, width = link if link is not None else (0, 0)
    d["link_gen"], d["link_width"] = gen, width
    d["link"] = hw.link_describe(gen, width) if gen else ("none reported" if transport == "pci" else "no limit")
    return d


def _env_link():
    """$WELSI_LINK as libwelsidev reads it at create time (a bad value is ignored there too)."""
    v = os.environ.get("WELSI_LINK")
    if v:
        try:
            return hw.parse_link(v)
        except ValueError:
            pass
    return hw.LINK_DEFAULT


def _env_clk_hz():
    v = os.environ.get("WELSI_CLK_HZ")
    if v:
        try:
            hz = float(v)
            if 1 <= hz <= 0xFFFFFFFF:
                return int(hz + 0.5)
        except ValueError:
            pass
    return hw.CLK_HZ_DEFAULT


# ----------------------------------------------------------------------------- /dev/welsi0
class PciTransport:
    """The kernel driver. One WELSI_IOC_RUN per run(); the driver splits long programs into jobs."""

    def __init__(self, path: str = DEFAULT_PATH, timeout_ms: int = 0):
        self.path = path
        self.timeout_ms = timeout_ms
        self.fd = os.open(path, os.O_RDWR | getattr(os, "O_CLOEXEC", 0))
        self._last_cycles = None
        self._clk_hz = None

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def info(self) -> dict:
        buf = bytearray(ctypes.sizeof(hw.welsi_info))
        fcntl.ioctl(self.fd, hw.IOC_INFO, buf, True)
        i = hw.welsi_info.from_buffer_copy(buf)
        self._clk_hz = int(i.clk_hz)
        # the negotiated link as the guest sees it (Link Status); 0 / 0: no link registers
        return _info_dict(i.id, i.version, i.caps, "pci", self.path, i.irq_mode, int(i.clk_hz),
                          (int(i.link_speed), int(i.link_width)))

    def reset(self):
        fcntl.ioctl(self.fd, hw.IOC_RESET, 0)
        self._last_cycles = 0

    def run(self, cmds, res_cap: int | None = None):
        cmds = _as_cmds(cmds)
        cap = n_captures(cmds) if res_cap is None else res_cap
        res = np.zeros(max(cap, 1), dtype=hw.RES_DTYPE)
        # > 1024 bytes: fcntl.ioctl passes the buffer itself, so the driver's outputs are kept
        # even when the ioctl fails (-EIO still fills res_count, cmd_done, err)
        buf = bytearray(4096)
        r = hw.welsi_run.from_buffer(buf)
        r.prog = cmds.ctypes.data
        r.res = res.ctypes.data
        r.prog_len = len(cmds)
        r.res_cap = cap
        r.timeout_ms = self.timeout_ms
        t0 = time.perf_counter()
        failure = None
        try:
            fcntl.ioctl(self.fd, hw.IOC_RUN, buf, True)
        except OSError as e:
            failure = e
        wall = time.perf_counter() - t0
        cyc = int(r.cycles) - self._last_cycles if self._last_cycles is not None else int(r.cmd_done)
        self._last_cycles = int(r.cycles)
        if self._clk_hz is None:
            self.info()
        st = RunStats(cyc, int(r.err), int(r.cmd_done), wall, int(r.res_count), int(r.cycles),
                      int(r.job_clocks), self._clk_hz)
        count = min(int(r.res_count), cap)
        del r
        if failure is not None:
            what = "timed out" if failure.errno == errno.ETIMEDOUT else "failed (%s)" % failure
            raise DeviceError("WELSI_IOC_RUN %s: err %s, %d of %d entries, %d results"
                              % (what, hw.err_names(st.err), st.cmd_done, len(cmds), st.res_count), st)
        if st.err & hw.ERR_FATAL:
            raise DeviceError("device error %s after %d of %d entries" % (hw.err_names(st.err), st.cmd_done, len(cmds)), st)
        return res[:count], st


# ----------------------------------------------------------------------------- libwelsidev
class _HostOps(ctypes.Structure):
    _fields_ = [("opaque", ctypes.c_void_p),
                ("dma_read", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t)),
                ("dma_write", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t)),
                ("irq", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int))]


def find_lib(lib=None) -> Path:
    for cand in (lib, os.environ.get("WELSI_DEV_LIB"), _paths.bundled_lib(), _paths.repo_lib()):
        if cand and Path(cand).is_file():
            return Path(cand)
    raise FileNotFoundError("libwelsidev.so not found: pass lib=, set $WELSI_DEV_LIB, install the platform "
                            "wheel, or build it (make -C pcie/sim lib)")


class SimTransport:
    """The Verilated device model in this process (libwelsidev.so, ctypes).

    link: 'gen4x4', 'gen1x1', (3, 2), 'none' (no limit) ...; clk_hz: the bus clock. Default:
    $WELSI_LINK / $WELSI_CLK_HZ, else Gen4 x4 at 74 MHz (device.md 7). They change the
    modelled time (RunStats.job_clocks), never the results."""

    def __init__(self, lib=None, link=None, clk_hz=None):
        self.path = find_lib(lib)
        L = ctypes.CDLL(str(self.path))
        L.welsi_dev_create.restype = ctypes.c_void_p
        L.welsi_dev_create.argtypes = [ctypes.POINTER(_HostOps)]
        L.welsi_dev_destroy.argtypes = [ctypes.c_void_p]
        L.welsi_dev_mmio_read.restype = ctypes.c_uint32
        L.welsi_dev_mmio_read.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.welsi_dev_mmio_write.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
        L.welsi_dev_busy.restype = ctypes.c_int
        L.welsi_dev_busy.argtypes = [ctypes.c_void_p]
        L.welsi_dev_step.restype = ctypes.c_uint64
        L.welsi_dev_step.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        L.welsi_dev_run_local.restype = ctypes.c_int
        L.welsi_dev_run_local.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
                                          ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
        try:
            L.welsi_dev_set_link.restype = ctypes.c_int
            L.welsi_dev_set_link.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            L.welsi_dev_set_clk_hz.restype = ctypes.c_int
            L.welsi_dev_set_clk_hz.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        except AttributeError:
            raise DeviceError("%s predates contract v1.1 (no welsi_dev_set_link); rebuild it "
                              "(make -C pcie/sim lib)" % self.path) from None
        self.lib = L
        self._regions: list[tuple[int, int]] = []
        self.irq_level = 0
        self.irq_edges = 0
        self.dma_errors = 0
        ops_t = _HostOps
        self._ops = _HostOps(None, ops_t._fields_[1][1](self._dma_read), ops_t._fields_[2][1](self._dma_write),
                             ops_t._fields_[3][1](self._irq))
        self.dev = L.welsi_dev_create(ctypes.byref(self._ops))
        if not self.dev:
            raise DeviceError("welsi_dev_create failed (%s)" % self.path)
        self.link = (0, 0)
        self.set_clk_hz(_env_clk_hz() if clk_hz is None else clk_hz)
        self.set_link(_env_link() if link is None else link)

    def set_link(self, link):
        """The modelled PCIe link: 'gen4x4', (1, 1), 'none' ... Between jobs."""
        gen, width = hw.parse_link(link)
        if self.lib.welsi_dev_set_link(self.dev, gen, width) != 0:
            raise ValueError("welsi_dev_set_link(%d, %d) refused" % (gen, width))
        self.link = (gen, width)

    def set_clk_hz(self, hz):
        hz = int(hz)
        if not 1 <= hz <= 0xFFFFFFFF or self.lib.welsi_dev_set_clk_hz(self.dev, hz) != 0:
            raise ValueError("bad clock %r Hz" % hz)

    def close(self):
        if getattr(self, "dev", None):
            self.lib.welsi_dev_destroy(self.dev)
            self.dev = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    # bus side: bus address = this process's virtual address, only inside mapped arrays
    def _ok(self, addr, n):
        return any(a <= addr and addr + n <= a + size for a, size in self._regions)

    def _dma_read(self, _opaque, addr, buf, n):
        if not self._ok(addr, n):
            self.dma_errors += 1
            return -1
        ctypes.memmove(buf, addr, n)
        return 0

    def _dma_write(self, _opaque, addr, buf, n):
        if not self._ok(addr, n):
            self.dma_errors += 1
            return -1
        ctypes.memmove(addr, buf, n)
        return 0

    def _irq(self, _opaque, level):
        if level and not self.irq_level:
            self.irq_edges += 1
        self.irq_level = level

    def mmio_read(self, off: int) -> int:
        return int(self.lib.welsi_dev_mmio_read(self.dev, off))

    def mmio_write(self, off: int, val: int):
        self.lib.welsi_dev_mmio_write(self.dev, off, val & 0xFFFFFFFF)

    def busy(self) -> bool:
        return bool(self.lib.welsi_dev_busy(self.dev))

    def step(self, max_clocks: int) -> int:
        return int(self.lib.welsi_dev_step(self.dev, max_clocks))

    def cycles(self) -> int:
        lo = self.mmio_read(hw.REG_CYCLES_LO)
        return lo | (self.mmio_read(hw.REG_CYCLES_HI) << 32)

    def job_clocks(self) -> int:
        lo = self.mmio_read(hw.REG_JOB_CLOCKS_LO)
        return lo | (self.mmio_read(hw.REG_JOB_CLOCKS_HI) << 32)

    def info(self) -> dict:
        return _info_dict(self.mmio_read(hw.REG_ID), self.mmio_read(hw.REG_VERSION), self.mmio_read(hw.REG_CAPS),
                          "sim", self.path, None, self.mmio_read(hw.REG_CLK_HZ), self.link)

    def reset(self):
        self.mmio_write(hw.REG_CTRL, hw.CTRL_SOFT_RESET)

    def run(self, cmds, res_cap: int | None = None):
        """One job through welsi_dev_run_local (the register and DMA path, local buffers)."""
        cmds = _as_cmds(cmds)
        cap = n_captures(cmds) if res_cap is None else res_cap
        res = np.zeros(max(cap, 1), dtype=hw.RES_DTYPE)
        count, err = ctypes.c_uint32(), ctypes.c_uint32()
        c0 = self.cycles()
        t0 = time.perf_counter()
        rc = self.lib.welsi_dev_run_local(self.dev, cmds.ctypes.data, len(cmds), res.ctypes.data, cap,
                                          ctypes.byref(count), ctypes.byref(err))
        wall = time.perf_counter() - t0
        if rc != 0:
            raise DeviceError("welsi_dev_run_local returned %d" % rc)
        c1 = self.cycles()
        st = RunStats(c1 - c0, int(err.value), self.mmio_read(hw.REG_CMD_DONE), wall, int(count.value), c1,
                      self.job_clocks(), self.mmio_read(hw.REG_CLK_HZ))
        if st.err & hw.ERR_FATAL:
            raise DeviceError("device error %s after %d of %d entries" % (hw.err_names(st.err), st.cmd_done, len(cmds)), st)
        return res[:min(st.res_count, cap)], st

    def run_mmio(self, cmds, res_cap: int | None = None, irq: bool = True, chunk: int = 1 << 16,
                 max_clocks: int | None = None):
        """One job driven through BAR0 and the DMA callbacks, as a driver would (tests)."""
        cmds = _as_cmds(cmds).copy()
        cap = n_captures(cmds) if res_cap is None else res_cap
        res = np.zeros(max(cap, 1), dtype=hw.RES_DTYPE)
        self._regions = [(cmds.ctypes.data, cmds.nbytes), (res.ctypes.data, res.nbytes)]
        try:
            pa, ra = cmds.ctypes.data, res.ctypes.data
            self.mmio_write(hw.REG_IRQ_STATUS, 0xFFFFFFFF)
            self.mmio_write(hw.REG_PROG_ADDR_LO, pa & 0xFFFFFFFF)
            self.mmio_write(hw.REG_PROG_ADDR_HI, pa >> 32)
            self.mmio_write(hw.REG_PROG_LEN, len(cmds))
            self.mmio_write(hw.REG_RES_ADDR_LO, ra & 0xFFFFFFFF)
            self.mmio_write(hw.REG_RES_ADDR_HI, ra >> 32)
            self.mmio_write(hw.REG_RES_CAP, cap)
            edges0 = self.irq_edges
            c0 = self.cycles()
            t0 = time.perf_counter()
            self.mmio_write(hw.REG_CTRL, hw.CTRL_START | (hw.CTRL_IRQ_EN if irq else 0))
            clocks = 0
            while self.busy():
                clocks += self.step(chunk)
                if max_clocks is not None and clocks > max_clocks:
                    raise DeviceError("job still busy after %d bus clocks" % clocks)
            wall = time.perf_counter() - t0
            status = self.mmio_read(hw.REG_STATUS)
            irq_status = self.mmio_read(hw.REG_IRQ_STATUS)
            st = RunStats(self.cycles() - c0, self.mmio_read(hw.REG_ERR), self.mmio_read(hw.REG_CMD_DONE), wall,
                          self.mmio_read(hw.REG_RES_COUNT), self.cycles(), self.job_clocks(),
                          self.mmio_read(hw.REG_CLK_HZ))
            extra = dict(status=status, irq_status=irq_status, irq_edges=self.irq_edges - edges0,
                         irq_level=self.irq_level, bus_clocks=clocks)
            self.mmio_write(hw.REG_IRQ_STATUS, hw.IRQ_DONE)
            extra["irq_level_after_clear"] = self.irq_level
            self.mmio_write(hw.REG_CTRL, 0)
        finally:
            self._regions = []
        return res[:min(st.res_count, cap)], st, extra


def open(path=None, timeout_ms: int = 0, link=None, clk_hz=None):
    """A transport: `path` may be a device node, a libwelsidev.so, 'sim' or None (auto).
    link / clk_hz apply to the simulator only (the guest's link is set by guest-run --link)."""
    if path is not None and path != "sim":
        p = str(path)
        if p.endswith(".so") or Path(p).suffix == ".so":
            return SimTransport(p, link=link, clk_hz=clk_hz)
        return PciTransport(p, timeout_ms)
    if path is None and os.path.exists(DEFAULT_PATH):
        return PciTransport(DEFAULT_PATH, timeout_ms)
    return SimTransport(link=link, clk_hz=clk_hz)
