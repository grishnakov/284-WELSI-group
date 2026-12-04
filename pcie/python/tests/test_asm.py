"""welsi.asm.assemble (in memory) is byte for byte tools/assemble_prog.py --static, in the tight
placement (the default, what the compiler flow runs) and in --placement seq."""
import subprocess
import sys

import numpy as np
import pytest

from conftest import REPO
from welsi.asm import assemble, read_program

EXAMPLES = sorted((REPO / "hardware" / "compiled" / "examples").glob("*.cmd"))
REGRESS = sorted((REPO / "hardware" / "regress").glob("*.cmd"))


def cli(cmd_file, out, psum_bw, placement="tight"):
    subprocess.run([sys.executable, str(REPO / "tools" / "assemble_prog.py"), str(cmd_file), "--out", str(out),
                    "--psum-bw", str(psum_bw), "--static", "--placement", placement], check=True, capture_output=True)
    return (out / "program.txt").read_text(), (out / "expect.txt").read_text()


@pytest.mark.parametrize("placement", ["tight", "seq"])
@pytest.mark.parametrize("cmd", EXAMPLES + REGRESS, ids=lambda p: p.parent.name[:3] + "_" + p.stem)
def test_identical_to_cli(cmd, placement, tmp_path):
    bw = 16 if cmd.stem.startswith(("m1", "c16")) or cmd.parent.name == "regress" else 24
    prog_txt, exp_txt = cli(cmd, tmp_path, bw, placement)
    p = assemble(cmd.read_text().splitlines(), psum_bw=bw, placement=placement)
    assert p.program_text() == prog_txt
    assert p.expect_text() == exp_txt
    back = read_program(tmp_path)
    assert (back.flags == p.flags).all() and (back.inst == p.inst).all() and (back.d == p.d).all()
    assert back.expects == p.expects and back.quiet == p.quiet and back.name == p.name and back.macs == p.macs
    assert back.placement == p.placement


def test_default_is_tight_and_shorter():
    cmd = (REPO / "hardware" / "compiled" / "examples" / "conv_pool.cmd").read_text().splitlines()
    tight, seq = assemble(cmd), assemble(cmd, placement="seq")
    assert tight.placement == "tight" and seq.placement == "seq"
    assert len(tight) < len(seq) and tight.program_text().splitlines()[3].endswith("one line per cycle")
    # a mode-guard test keeps the sequential placement, as the CLI does
    guard = (REPO / "hardware" / "regress" / "mode_switch.cmd").read_text().splitlines()
    assert assemble(guard).placement == "seq"


@pytest.mark.parametrize("name", ["mlp", "lenet16"])
def test_compiled_model_identical(name, tmp_path):
    import welsi
    from welsi.data import load_model
    model, shape, _ = load_model(name)
    cm = welsi.compile(model, shape, check="layer", name=name)
    cmd = tmp_path / "m.cmd"
    cmd.write_text("\n".join(cm.build.commands) + "\n")
    prog_txt, exp_txt = cli(cmd, tmp_path / "out", 24)
    assert cm.build.program.program_text() == prog_txt
    assert cm.build.program.expect_text() == exp_txt


def test_xwrites_follow_command_order():
    """Every xmem write is attributed to its command: LOAD words in order, the write-back of a
    REQUANT / XSRC_WRITE, even where the tight placement overlaps the commands."""
    cmd = (REPO / "hardware" / "compiled" / "examples" / "conv_pool.cmd").read_text().splitlines()
    p = assemble(cmd)
    lines = [ln.split("#", 1)[0].split() for ln in cmd]
    seen = {}
    for c, k, line in p.xwrites:
        toks = lines[c]
        if toks[0].upper() == "LOAD":
            assert int(p.d[line]) == int(toks[2 + k], 16)
        seen[c] = seen.get(c, 0) + 1
    loads = {i: len(t) - 2 for i, t in enumerate(lines) if t and t[0].upper() == "LOAD"}
    assert all(seen[i] == n for i, n in loads.items())
    assert [line for _, _, line in p.xwrites] == sorted(line for _, _, line in p.xwrites)
    assert len(p.xwrites) == int(((p.inst >> np.uint64(18)) & np.uint64(3) == 0).sum())
