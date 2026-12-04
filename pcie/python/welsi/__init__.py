"""welsi: run 4-bit PyTorch models on the WELSI 8x8 systolic-array PCIe device.

    import welsi
    dev = welsi.open()                                    # /dev/welsi0, else libwelsidev.so (simulator)
    cm = welsi.compile(model, (3, 16, 16), device=dev, check="layer")
    logits = cm(x)                                        # float64, per image on the device
    cm.last_stats                                         # cycles, job_clocks, hw_time, captures, times, mismatches

Modules: welsi.asm (assemble in memory, program.txt I/O), welsi.progbin (program -> command
entries, result checks), welsi.transport (PciTransport, SimTransport), welsi.runtime
(compile, CompiledModel), welsi.trace (input / check maps from the compiler). CLIs:
python -m welsi.info | welsi.play <dir> | welsi.demo --model lenet16.
"""
from __future__ import annotations

__version__ = "0.2.0"


def open(path=None, timeout_ms: int = 0, link=None, clk_hz=None):
    """/dev/welsi0 if present, else $WELSI_DEV_LIB, else a bundled libwelsidev.so (see welsi.transport).
    link / clk_hz: the simulator's modelled PCIe link and clock (default Gen4 x4, 74 MHz)."""
    from .transport import open as _open
    return _open(path, timeout_ms, link=link, clk_hz=clk_hz)


def compile(model, input_shape, device=None, check: str = "final", mode: str = "auto", **kw):
    """See welsi.runtime.compile."""
    from .runtime import compile as _compile
    return _compile(model, input_shape, device=device, check=check, mode=mode, **kw)


def __getattr__(name):
    if name in ("CompiledModel", "CheckMismatch"):
        from . import runtime
        return getattr(runtime, name)
    if name in ("PciTransport", "SimTransport", "DeviceError"):
        from . import transport
        return getattr(transport, name)
    raise AttributeError(name)
