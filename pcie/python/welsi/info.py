"""python -m welsi.info [--device PATH]: versions, where the compiler comes from, and the device."""
from __future__ import annotations

import argparse
import os
import platform
import sys

from . import __version__, _paths, hw


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m welsi.info", description=__doc__.splitlines()[0])
    ap.add_argument("--device", default=None, help="/dev/welsi0, sim, or a libwelsidev.so (default: welsi.open())")
    a = ap.parse_args(argv)
    import numpy
    import torch
    print("welsi %s  python %s (%s)  torch %s  numpy %s" % (__version__, platform.python_version(), platform.machine(),
                                                           torch.__version__, numpy.__version__))
    print("package   %s" % _paths.PKG)
    print("compiler  %s (%s)" % (_paths.base(), "vendored in the wheel" if _paths.vendored() else "repository"))
    from ._compiler import modules
    m = modules()
    if m.stubbed:
        print("note      not installed, stubbed for qvgg (unused at run time): %s" % ", ".join(m.stubbed))
    ck = sorted(p.name for p in _paths.checkpoints_dir().glob("*.pt"))
    print("models    %s" % ", ".join(ck))
    lib = _paths.bundled_lib()
    print("bundled   libwelsidev.so: %s" % ("yes" if lib.is_file() else "no"))
    print("/dev/welsi0: %s   $WELSI_DEV_LIB: %s" % ("present" if os.path.exists("/dev/welsi0") else "absent",
                                                     os.environ.get("WELSI_DEV_LIB", "unset")))
    from .transport import open as open_device
    try:
        dev = open_device(a.device)
        i = dev.info()
    except Exception as e:                     # report, do not crash: info is a diagnostic
        print("device    none: %s: %s" % (type(e).__name__, e))
        return 1
    print("device    %s %s" % (i["transport"], i["path"]))
    print("          id 0x%08x (%s)  version %d.%d  rows %d cols %d psum_bw %d act_bw %d%s" % (
        i["id"], "ok" if i["id"] == hw.ID_VALUE else "WRONG", i["version"] >> 16, i["version"] & 0xFFFF, i["rows"],
        i["cols"], i["psum_bw"], i["act_bw"], "  irq %s" % i["irq_mode"] if "irq_mode" in i else ""))
    hz = i.get("clk_hz")
    print("          clock %s  link %s%s" % (
        "%.3f MHz" % (hz / 1e6) if hz else "not reported (device older than v1.1)", i.get("link"),
        "  (PCIe Link Status in the guest)" if i["transport"] == "pci" else "  (modelled by libwelsidev)"))
    return 0 if i["id"] == hw.ID_VALUE else 1


if __name__ == "__main__":
    sys.exit(main())
