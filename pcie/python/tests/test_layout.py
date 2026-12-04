"""welsi.hw against the C headers: a tiny C program prints every size, offset, ioctl number and
#define, compiled with the host compiler against pcie/include."""
import ctypes
import re
import shutil
import subprocess

import pytest

from conftest import REPO
from welsi import hw

INC = REPO / "pcie" / "include"


def _defines():
    names = []
    for h in ("welsi_hw.h",):
        for m in re.finditer(r"^#define\s+(WELSI_[A-Z0-9_]+)\s+\S", (INC / h).read_text(), re.M):
            if m.group(1) != "WELSI_HW_H":
                names.append(m.group(1))
    return names


@pytest.fixture(scope="module")
def c_values(tmp_path_factory):
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no C compiler")
    d = tmp_path_factory.mktemp("layout")
    lines = ['#include <stdio.h>', '#include <stddef.h>', '#include "welsi_hw.h"', '#include "welsi_ioctl.h"',
             'int main(void) {']
    pr = lambda name, expr: lines.append('  printf("%%s %%llu\\n", "%s", (unsigned long long)(%s));' % (name, expr))
    for s, fields in (("welsi_cmd", ("w0", "d_xmem", "tag")),
                      ("welsi_res", ("kind", "rsvd", "tag", "data")),
                      ("welsi_info", ("id", "version", "caps", "irq_mode", "clk_hz", "link_speed", "link_width",
                                      "rsvd")),
                      ("welsi_run", ("prog", "res", "prog_len", "res_cap", "res_count", "err", "cycles", "cmd_done",
                                     "timeout_ms", "job_clocks"))):
        pr("sizeof." + s, "sizeof(struct %s)" % s)
        for f in fields:
            pr("offsetof.%s.%s" % (s, f), "offsetof(struct %s, %s)" % (s, f))
    for name in ("WELSI_IOC_INFO", "WELSI_IOC_RUN", "WELSI_IOC_RESET"):
        pr(name, name)
    for name in _defines():
        pr(name, name)
    lines += ["  return 0;", "}"]
    src = d / "layout.c"
    src.write_text("\n".join(lines) + "\n")
    exe = d / "layout"
    subprocess.run([cc, "-std=c11", "-Wall", "-Werror", "-I", str(INC), str(src), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    return {k: int(v) for k, v in (l.split() for l in out.splitlines())}


def test_struct_sizes(c_values):
    assert c_values["sizeof.welsi_cmd"] == hw.CMD_DTYPE.itemsize == 16
    assert c_values["sizeof.welsi_res"] == hw.RES_DTYPE.itemsize == 32
    assert c_values["sizeof.welsi_info"] == ctypes.sizeof(hw.welsi_info) == 32      # v1.1: 8 x u32
    assert c_values["sizeof.welsi_run"] == ctypes.sizeof(hw.welsi_run) == 56        # v1.1: + job_clocks


def test_v11_fields(c_values):
    """The v1.1 additions sit where the header puts them, and every header field has a twin."""
    assert [f for f, _ in hw.welsi_info._fields_][4:] == ["clk_hz", "link_speed", "link_width", "rsvd"]
    assert hw.welsi_run._fields_[-1] == ("job_clocks", ctypes.c_uint64)
    assert c_values["offsetof.welsi_info.clk_hz"] == 16 and c_values["offsetof.welsi_run.job_clocks"] == 48
    assert c_values["WELSI_REG_CLK_HZ"] == hw.REG_CLK_HZ == 0x50
    assert (c_values["WELSI_REG_JOB_CLOCKS_LO"], c_values["WELSI_REG_JOB_CLOCKS_HI"]) == (0x58, 0x5C)
    assert c_values["WELSI_VERSION_VALUE"] == hw.VERSION_VALUE == 0x00010001
    assert c_values["WELSI_CLK_HZ_DEFAULT"] == hw.CLK_HZ_DEFAULT
    for h, struct in (("welsi_ioctl.h", "welsi_info"), ("welsi_ioctl.h", "welsi_run")):
        body = re.search(r"struct %s \{(.*?)\};" % struct, (INC / h).read_text(), re.S).group(1)
        names = re.findall(r"__u(?:8|16|32|64)\s+(\w+)", body)
        assert names == [f for f, _ in getattr(hw, struct)._fields_], (struct, names)


def test_link_rates():
    """device.md 7: Gen4 x4 is 7.20 GB/s, 97 bytes per bus clock at 74 MHz."""
    assert round(hw.link_bytes_per_s(4, 4) / 1e9, 2) == 7.20
    assert int(hw.link_bytes_per_s(4, 4) / hw.CLK_HZ_DEFAULT) == 97
    assert hw.link_bytes_per_s(1, 1) == 250e6 * 256 / 280
    assert hw.parse_link("Gen3x2") == (3, 2) and hw.parse_link("none") == (0, 0) and hw.parse_link((4, 4)) == (4, 4)
    for bad in ("gen6x1", "gen4x3", "fast", "4"):
        with pytest.raises(ValueError):
            hw.parse_link(bad)


def test_struct_offsets(c_values):
    for name, dt in (("welsi_cmd", hw.CMD_DTYPE), ("welsi_res", hw.RES_DTYPE)):
        for f in dt.names:
            assert c_values["offsetof.%s.%s" % (name, f)] == dt.fields[f][1], (name, f)
    for name, st in (("welsi_info", hw.welsi_info), ("welsi_run", hw.welsi_run)):
        for f, _ in st._fields_:
            assert c_values["offsetof.%s.%s" % (name, f)] == getattr(st, f).offset, (name, f)


def test_ioctl_numbers(c_values):
    assert c_values["WELSI_IOC_INFO"] == hw.IOC_INFO
    assert c_values["WELSI_IOC_RUN"] == hw.IOC_RUN
    assert c_values["WELSI_IOC_RESET"] == hw.IOC_RESET


def test_every_define(c_values):
    names = _defines()
    assert len(names) > 50
    missing = []
    for name in names:
        py = name[len("WELSI_"):]
        if not hasattr(hw, py):
            missing.append(name)
            continue
        want = getattr(hw, py)
        assert c_values[name] == want & ((1 << 64) - 1), name
    # every #define has a Python twin, except the PCI identity details the runtime does not use
    assert set(missing) <= {"WELSI_PCI_CLASS", "WELSI_PCI_REVISION", "WELSI_IRQ_VECTORS",
                            "WELSI_MSIX_BAR"}, missing
