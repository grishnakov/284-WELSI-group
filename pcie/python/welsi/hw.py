"""pcie/include/welsi_hw.h and welsi_ioctl.h in Python: registers, command and result entries,
ioctl numbers. tests/test_layout.py checks every value here against the C headers (compiled)."""
from __future__ import annotations

import ctypes

import numpy as np

# ---- PCI identity
PCI_VENDOR_ID = 0x1234
PCI_DEVICE_ID = 0x0284
BAR0_SIZE = 0x1000

# ---- BAR0 registers
REG_ID = 0x000
REG_VERSION = 0x004
REG_CAPS = 0x008
REG_CTRL = 0x00C
REG_STATUS = 0x010
REG_ERR = 0x014
REG_IRQ_STATUS = 0x018
REG_PROG_ADDR_LO = 0x020
REG_PROG_ADDR_HI = 0x024
REG_PROG_LEN = 0x028
REG_RES_ADDR_LO = 0x030
REG_RES_ADDR_HI = 0x034
REG_RES_CAP = 0x038
REG_RES_COUNT = 0x03C
REG_CMD_DONE = 0x040
REG_CYCLES_LO = 0x048
REG_CYCLES_HI = 0x04C
REG_CLK_HZ = 0x050
REG_JOB_CLOCKS_LO = 0x058
REG_JOB_CLOCKS_HI = 0x05C

ID_VALUE = 0x57454C53
VERSION_VALUE = 0x00010001
CLK_HZ_DEFAULT = 74000000

CTRL_START = 1 << 0
CTRL_SOFT_RESET = 1 << 2
CTRL_IRQ_EN = 1 << 8

STATUS_BUSY = 1 << 0
STATUS_DONE = 1 << 1
STATUS_ERROR = 1 << 2
STATUS_MODE_ERR = 1 << 8
STATUS_OFIFO_VALID = 1 << 9

ERR_RES_OVERFLOW = 1 << 0
ERR_DMA = 1 << 1
ERR_BAD_CMD = 1 << 2
ERR_MODE = 1 << 3
ERR_NAMES = {ERR_RES_OVERFLOW: "RES_OVERFLOW", ERR_DMA: "DMA", ERR_BAD_CMD: "BAD_CMD", ERR_MODE: "MODE"}
ERR_FATAL = ERR_RES_OVERFLOW | ERR_DMA | ERR_BAD_CMD

IRQ_DONE = 1 << 0

# ---- command entry
CMD_BYTES = 16
CMD_INST_BITS = 43
CMD_INST_MASK = (1 << 43) - 1
CMD_RESET = 1 << 48
CMD_CAP_SFP = 1 << 49
CMD_CAP_XD = 1 << 50
CMD_CAP_XQ = 1 << 51
CMD_CAP_PQ = 1 << 52
CMD_CAP_STAT = 1 << 53
CMD_CAP_MASK = 0x1F << 49
CMD_RSVD_MASK = ((1 << 64) - 1) & ~(CMD_INST_MASK | CMD_RESET | CMD_CAP_MASK)

# ---- result entry
RES_BYTES = 32
RES_SFP = 1
RES_XD = 2
RES_XQ = 3
RES_PQ = 4
RES_STAT = 5
RES_NAMES = {RES_SFP: "SFP", RES_XD: "XD", RES_XQ: "XQ", RES_PQ: "PQ", RES_STAT: "STAT"}
# capture flag -> result kind, in the order the results of one command appear (device.md 3.4)
CAP_ORDER = ((CMD_CAP_SFP, RES_SFP), (CMD_CAP_XD, RES_XD), (CMD_CAP_XQ, RES_XQ),
             (CMD_CAP_PQ, RES_PQ), (CMD_CAP_STAT, RES_STAT))

CMD_DTYPE = np.dtype([("w0", "<u8"), ("d_xmem", "<u4"), ("tag", "<u4")])
RES_DTYPE = np.dtype([("kind", "u1"), ("rsvd", "u1", (3,)), ("tag", "<u4"), ("data", "u1", (24,))])
assert CMD_DTYPE.itemsize == CMD_BYTES and RES_DTYPE.itemsize == RES_BYTES


def caps_fields(caps: int) -> dict:
    """WELSI_REG_CAPS: [7:0] rows, [15:8] cols, [23:16] psum_bw, [31:24] act bw."""
    return dict(rows=caps & 0xFF, cols=(caps >> 8) & 0xFF, psum_bw=(caps >> 16) & 0xFF, act_bw=(caps >> 24) & 0xFF)


def err_names(err: int) -> str:
    return "|".join(n for b, n in ERR_NAMES.items() if err & b) or "0"


# ---- the link and time model (device.md 7)
# usable bytes per second of one lane after line coding: 8b/10b for Gen1/2, 128b/130b after
LANE_BYTES_PER_S = {1: 2.5e9 * 8 / 10 / 8, 2: 5e9 * 8 / 10 / 8, 3: 8e9 * 128 / 130 / 8,
                    4: 16e9 * 128 / 130 / 8, 5: 32e9 * 128 / 130 / 8}
PACKET_EFFICIENCY = 256 / (256 + 24)       # 256-byte payload, 24 bytes of TLP / DLLP overhead
LINK_GTS = {1: "2.5", 2: "5", 3: "8", 4: "16", 5: "32"}
LINK_DEFAULT = (4, 4)                       # Gen4 x4
LINK_WIDTHS = (1, 2, 4, 8, 16)


def parse_link(s) -> tuple[int, int]:
    """'gen4x4' / 'Gen3x2' / (4, 4) -> (gen, width); 'none' / 0 / None-like -> (0, 0) (no limit)."""
    if isinstance(s, tuple):
        g, w = s
    else:
        t = str(s).strip().lower()
        if t in ("none", "off", "0", "unlimited"):
            return (0, 0)
        if t.startswith("gen"):
            t = t[3:]
        elif t.startswith("g"):
            t = t[1:]
        try:
            g, w = (int(x) for x in t.split("x"))
        except ValueError:
            raise ValueError("bad link %r: genNxW with N 1..5, W 1|2|4|8|16, or 'none'" % (s,)) from None
    if g == 0:
        return (0, 0)
    if g not in LANE_BYTES_PER_S or w not in LINK_WIDTHS:
        raise ValueError("bad link %r: genNxW with N 1..5, W 1|2|4|8|16, or 'none'" % (s,))
    return (g, w)


def link_name(gen: int, width: int) -> str:
    return "gen%dx%d" % (gen, width) if gen else "none"


def link_describe(gen: int, width: int) -> str:
    """'Gen4 x4 (16 GT/s, 7.20 GB/s)'; gen 0: 'no limit'."""
    if not gen:
        return "no limit"
    return "Gen%d x%d (%s GT/s, %.2f GB/s)" % (gen, width, LINK_GTS.get(gen, "?"), link_bytes_per_s(gen, width) / 1e9)


def link_bytes_per_s(gen: int, width: int) -> float:
    """Usable bytes per second in each direction (0 = no limit)."""
    return LANE_BYTES_PER_S[gen] * width * PACKET_EFFICIENCY if gen else 0.0


# ---- welsi_ioctl.h
class welsi_info(ctypes.Structure):
    _fields_ = [("id", ctypes.c_uint32), ("version", ctypes.c_uint32), ("caps", ctypes.c_uint32),
                ("irq_mode", ctypes.c_uint32), ("clk_hz", ctypes.c_uint32), ("link_speed", ctypes.c_uint32),
                ("link_width", ctypes.c_uint32), ("rsvd", ctypes.c_uint32)]


class welsi_run(ctypes.Structure):
    _fields_ = [("prog", ctypes.c_uint64), ("res", ctypes.c_uint64), ("prog_len", ctypes.c_uint32),
                ("res_cap", ctypes.c_uint32), ("res_count", ctypes.c_uint32), ("err", ctypes.c_uint32),
                ("cycles", ctypes.c_uint64), ("cmd_done", ctypes.c_uint32), ("timeout_ms", ctypes.c_uint32),
                ("job_clocks", ctypes.c_uint64)]


IRQ_MODES = {0: "polling", 1: "INTx", 2: "MSI", 3: "MSI-X"}

# asm-generic/ioctl.h (x86, arm64, riscv): dir << 30 | size << 16 | type << 8 | nr
_IOC_NONE, _IOC_WRITE, _IOC_READ = 0, 1, 2


def _ioc(d: int, t: str, nr: int, size: int) -> int:
    return (d << 30) | (size << 16) | (ord(t) << 8) | nr


IOC_MAGIC = "W"
IOC_INFO = _ioc(_IOC_READ, IOC_MAGIC, 1, ctypes.sizeof(welsi_info))
IOC_RUN = _ioc(_IOC_READ | _IOC_WRITE, IOC_MAGIC, 2, ctypes.sizeof(welsi_run))
IOC_RESET = _ioc(_IOC_NONE, IOC_MAGIC, 3, 0)
