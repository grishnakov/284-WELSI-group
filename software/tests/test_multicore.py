"""N-core split (compiler/multicore.py): slicing, identical control streams, merge format.
No RTL by default; W284_RTL=1 also plays a 2- and 4-core run (as `make ncore-regress`)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from compiler import multicore as mc
from compiler.ir import Conv, HwConfig, MaxPool, Requant

ROOT = Path(__file__).resolve().parents[2]


def _layer(ci=8, co=24, hw=4, pool=False, seed=1):
    rng = np.random.default_rng(seed)
    w = rng.integers(-8, 8, size=(co, ci, 3, 3), dtype=np.int64)
    x = rng.integers(0, 16, size=(ci, hw, hw), dtype=np.int64)
    rq = Requant(M=rng.integers(200, 900, size=co, dtype=np.int64),
                 B=rng.integers(-2000, 2000, size=co, dtype=np.int64),
                 S=np.full((co + 7) // 8, 12, dtype=np.int64))
    return Conv("L", "input", "L", w, stride=1, padding=1, requant=rq, pool=MaxPool() if pool else None), x


def test_slice_pads_and_covers():
    op, _ = _layer(co=24)
    seen = []
    for i in range(4):                              # 3 tiles on 4 cores: q = 1, core 3 all padding
        sub, lo, real = mc.slice_op(op, 4, i)
        assert sub.w.shape[0] == 8 and lo == 8 * i
        assert real == (8 if i < 3 else 0)
        if real:
            assert np.array_equal(sub.w[:real], op.w[lo:lo + real])
            assert np.array_equal(sub.requant.M[:real], op.requant.M[lo:lo + real])
            seen.append(lo)
        else:
            assert not sub.w.any() and not sub.requant.M.any()
    assert seen == [0, 8, 16]


@pytest.mark.parametrize("n,pool", [(2, False), (3, True)])
def test_merge_shares_control(tmp_path, n, pool):
    op, x = _layer(co=24, pool=pool)
    hw = HwConfig()
    dirs, ests = [], set()
    for i in range(n):
        sub, _, _ = mc.slice_op(op, n, i)
        c = mc.compile_one(mc.one_op_graph(sub, x, "t%d" % i), x, hw, "auto", tmp_path / ("c%d" % i))
        dirs.append(c["dir"])
        ests.add(c["est_cycles"])
    assert len(ests) == 1
    info = mc.merge(dirs, tmp_path / "m")
    lines = [l for l in (tmp_path / "m" / "program.txt").read_text().splitlines() if not l.startswith("#")]
    assert len(lines) == info["lines"] == ests.pop() - 2
    for l in lines:
        f = l.split()
        assert len(f) == 3 and len(f[2]) == 8 * n
    exp = [l.split() for l in (tmp_path / "m" / "expect.txt").read_text().splitlines()]
    assert exp and all(len(e) == n for e in exp)


def test_merge_rejects_different_control(tmp_path):
    op, x = _layer(co=16)
    hw = HwConfig()
    a = mc.compile_one(mc.one_op_graph(mc.slice_op(op, 2, 0)[0], x, "a"), x, hw, "ws", tmp_path / "a")
    b = mc.compile_one(mc.one_op_graph(mc.slice_op(op, 2, 1)[0], x, "b"), x, hw, "os", tmp_path / "b")
    with pytest.raises(ValueError):
        mc.merge([a["dir"], b["dir"]], tmp_path / "m")


@pytest.mark.skipif(os.environ.get("W284_RTL") != "1", reason="W284_RTL=1 plays the RTL")
def test_rtl_bit_identical(tmp_path):
    op, x = _layer(co=32)
    rep = mc.run_layer(op, x, "rtl", [2, 4], tmp_path, psum_bw=24)
    c1 = rep["runs"][0]
    assert c1["passed"] and c1["out_equals_reference"] and c1["cycles"] == c1["est_cycles"]
    for r in rep["runs"][1:]:
        assert r["passed"] and r["bit_identical_to_1core"] and r["cycles"] == r["est_cycles"]
        assert r["cycles"] < c1["cycles"]
