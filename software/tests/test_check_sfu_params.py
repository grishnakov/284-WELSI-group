"""tools/check_sfu_params.py: the SFU constants' 2-cycle rule checked offline (no RTL).

The RTL side is core_prog_tb's +static monitor and `make limits` (param_hold); the checker
applies the same rule to program.txt files or to per-cycle arrays."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import assemble_prog as ap  # noqa: E402
import check_sfu_params as chk  # noqa: E402
import static_sched  # noqa: E402

EX = ROOT / "hardware" / "compiled" / "examples"


def place(name, slack=0):
    old = static_sched.SLACK["param_hold"]
    static_sched.SLACK["param_hold"] = slack
    try:
        cmds = ap.parse_cmds(str(EX / name))
        return static_sched.place(ap.Asm(ap.load_defs(), 8, 8, 24), cmds).program()
    finally:
        static_sched.SLACK["param_hold"] = old


def write(tmp_path, lines, name):
    d = tmp_path / name
    d.mkdir()
    (d / "program.txt").write_text("\n".join(lines) + "\n")
    return d


def arrays(lines):
    words, flags = [], []
    for l in lines:
        if l.startswith("#"):
            continue
        f, w, _d = l.split()
        flags.append(int(f, 16))
        words.append(int(w, 16))
    return words, flags


def test_passing_and_violating_program(tmp_path):
    good, _, _ = place("conv_pool.cmd")
    bad, _, _ = place("conv_pool.cmd", slack=-1)          # make limits param_hold: last word at W - 2
    rg = chk.check_file(write(tmp_path, good, "good"))
    rb = chk.check_file(write(tmp_path, bad, "bad"))
    assert rg.ok and rg.consumptions > 0 and rg.min_gap >= 3
    assert not rb.ok and rb.violation[0] - rb.violation[1] == 2 and rb.consumptions == rg.consumptions
    for lines, ref in ((good, rg), (bad, rb)):                # the array entry point agrees
        ra = chk.check_arrays(*arrays(lines))
        assert (ra.consumptions, ra.min_gap, ra.violation) == (ref.consumptions, ref.min_gap, ref.violation)
    assert chk.main([str(tmp_path / "good")]) == 0 and chk.main([str(tmp_path / "bad")]) == 1


def test_wait_bit_program_is_refused(tmp_path):
    asm = ap.Asm(ap.load_defs(), 8, 8, 24)
    for op, args, kv, _n in ap.parse_cmds(str(EX / "conv_pool.cmd")):
        asm.cmd(op, args, kv)
    asm.write(str(tmp_path / "w"), 0.0, 1, static=False)
    r = chk.check_file(tmp_path / "w")
    assert r.error and "WAIT" in r.error and chk.main([str(tmp_path / "w")]) == 2


@pytest.mark.parametrize("name", sorted(p.name for p in EX.glob("*.cmd")))
def test_every_example_keeps_the_rule(name, tmp_path):
    """Tight and sequential placement of every compiled example (the requant ones are checked)."""
    lines, _, _ = place(name)
    assert chk.check_arrays(*arrays(lines)).ok
    asm = ap.Asm(ap.load_defs(), 8, 8, 24)
    for op, args, kv, _n in ap.parse_cmds(str(EX / name)):
        asm.cmd(op, args, kv)
    asm.write(str(tmp_path / "s"), 0.0, 1, static=True)
    assert chk.check_file(tmp_path / "s").ok


def test_placer_arrays():
    """check_placed: the placer's own flat arrays (program_arrays, the fast path's storage)."""
    for slack, ok in ((0, True), (-1, False)):
        old = static_sched.SLACK["param_hold"]
        static_sched.SLACK["param_hold"] = slack
        try:
            p = static_sched.place(ap.Asm(ap.load_defs(), 8, 8, 24), ap.parse_cmds(str(EX / "conv_pool.cmd")))
        finally:
            static_sched.SLACK["param_hold"] = old
        r = chk.check_placed(p)
        lines, _e, _s = p.program()
        ref = chk.check_arrays(*arrays(lines))
        assert r.ok is ok and (r.consumptions, r.min_gap, r.violation) == (ref.consumptions, ref.min_gap, ref.violation)
