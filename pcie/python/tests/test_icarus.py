"""Slow ground truth without the device model: play the ENCODED program (Encoded.tb_program: the
entries as the device plays them, every memory check on the entry whose read verifies it, the
other checks where they were) on the RTL with Icarus (hardware/ `make prog`, +static). Proves on
the real core that the reads of device.md 4 do not disturb the program and that a moved check
reads the checked word. Opt-in: W284_RTL=1 (mlp and lenet16 with check="layer"; ws_signed from
the pcie/sim regression, whose checks move)."""
import os
import re
import subprocess

import pytest

from conftest import REPO

pytestmark = pytest.mark.skipif(os.environ.get("W284_RTL") != "1", reason="set W284_RTL=1 (Icarus, minutes)")


def play_icarus(prog, out_dir, psum_bw=24):
    out_dir.mkdir(parents=True, exist_ok=True)
    prog.write(out_dir)
    vvp = out_dir / "vvp_nodump.sh"
    vvp.write_text('#!/bin/sh\nexec vvp "$@" -none\n')
    vvp.chmod(0o755)
    r = subprocess.run(["make", "-s", "prog", "DIR=%s" % out_dir, "BUILD=%s" % (out_dir / "bin"), "VVP=%s" % vvp,
                        "DEFS=-Pcore_prog_tb.psum_bw=%d" % psum_bw, "PLUSARGS=+static"],
                       cwd=REPO / "hardware", capture_output=True, text=True)
    log = r.stdout + r.stderr
    (out_dir / "run.log").write_text(log)
    return log


@pytest.mark.parametrize("name", ["mlp", "lenet16"])
def test_encoded_program_passes_core_prog_tb(name, tmp_path):
    import welsi
    from welsi.asm import Program
    from welsi.data import load_model
    model, shape, _ = load_model(name)
    cm = welsi.compile(model, shape, check="layer", name=name)
    enc = cm.build.enc
    assert enc.converted["xmem"] > 0
    src = cm.build.program
    played = enc.tb_program(src)
    assert (played.inst != src.inst).sum() == enc.converted["xmem"] + enc.converted["pmem"]
    assert len(played.expects) == len(src.expects)
    log = play_icarus(played, tmp_path / name)
    assert "TB_PASS core_prog_tb" in log, log[-3000:]
    m = re.search(r"cycles (\d+) \(wait cycles (\d+)\)\s+checks (\d+)\s+mismatches (\d+)", log)
    assert m and int(m.group(1)) == len(src) + 2 and int(m.group(2)) == 0 and int(m.group(4)) == 0


@pytest.mark.skipif(not (REPO / "pcie" / "build" / "sim" / "regress" / "ws_signed" / "program.txt").is_file(),
                    reason="make -C pcie/sim regress first")
def test_moved_checks_pass_core_prog_tb(tmp_path):
    from welsi.asm import read_program
    from welsi.progbin import encode
    src = read_program(REPO / "pcie" / "build" / "sim" / "regress" / "ws_signed")
    enc = encode(src, psum_bw=16)
    a = enc.accounting()["pmem"]
    assert a["later"] + a["earlier"] > 0
    log = play_icarus(enc.tb_program(src), tmp_path / "ws_signed", psum_bw=16)
    assert "TB_PASS core_prog_tb" in log, log[-3000:]
    m = re.search(r"cycles (\d+) \(wait cycles 0\)\s+checks (\d+)\s+mismatches 0", log)
    assert m and int(m.group(1)) == len(src) + 2 and int(m.group(2)) == len(enc.chk_line)
