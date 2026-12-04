"""Backend (software/compiler/backend.py): ir.Graph -> command file for tools/assemble_prog.py.

Graphs are built by hand (random weights -8..7, requant constants calibrated so the codes spread
over 0..15) and the expected values come from the small numpy reference below, which uses
qvgg.requant.requant_code for the requant formula. It is independent of the backend's own
evaluation.

The RTL runs (assemble + `make prog` on hardware/tb/core_prog_tb.v at psum_bw 24) take seconds
to a few minutes each and run only with W284_RTL=1:

    W284_RTL=1 .venv/bin/python -m pytest tests/test_compiler_backend.py -k rtl -s

    .venv/bin/python tests/test_compiler_backend.py [--out DIR] [--run] [--mode ws|os|auto] [case ...]
writes (and with --run plays) the command files of the cases (default mode ws: the committed
hardware/compiled/examples/ files, which are the backend's current output with its defaults).
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compiler import backend  # noqa: E402
from compiler.ir import Conv, Graph, HwConfig, Linear, MaxPool, Requant, Tensor  # noqa: E402
from qvgg.requant import requant_code  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HW_DIR = ROOT / "hardware"
ASM = ROOT / "tools" / "assemble_prog.py"
SCRATCH = Path(os.environ.get("W284_SCRATCH", str(Path.home() / "Documents/dev/tmp/w284c-backend-scratch")))


# ----------------------------------------------------------------------------- numpy reference
def ref_conv(x, w, stride, pad):
    ci, h, ww = x.shape
    co, _, kh_, kw_ = w.shape
    xp = np.zeros((ci, h + 2 * pad, ww + 2 * pad), dtype=np.int64)
    xp[:, pad:pad + h, pad:pad + ww] = x
    ho = (h + 2 * pad - kh_) // stride + 1
    wo = (ww + 2 * pad - kw_) // stride + 1
    out = np.zeros((co, ho, wo), dtype=np.int64)
    for y in range(ho):
        for xx in range(wo):
            win = xp[:, y * stride:y * stride + kh_, xx * stride:xx * stride + kw_]
            out[:, y, xx] = np.tensordot(w, win, axes=([1, 2, 3], [0, 1, 2]))
    return out


def ref_requant(acc, rq):
    out = np.zeros_like(acc)
    for c in range(acc.shape[0]):
        for idx in np.ndindex(acc.shape[1:]):
            out[(c,) + idx] = requant_code(int(acc[(c,) + idx]), int(rq.M[c]), int(rq.B[c]), int(rq.S[c // 8]))
    return out


def ref_pool(x, k, s):
    c, h, w = x.shape
    return np.array([[[x[ch, y * s:y * s + k, xx * s:xx * s + k].max() for xx in range((w - k) // s + 1)]
                      for y in range((h - k) // s + 1)] for ch in range(c)], dtype=np.int64)


def reference(graph: Graph, x: np.ndarray) -> dict:
    vals = {graph.input.name: np.asarray(x, dtype=np.int64)}
    cur = vals[graph.input.name]
    for op in graph.ops:
        if isinstance(op, Conv):
            acc = ref_conv(cur, op.w, op.stride, op.padding)
        else:
            acc = (np.asarray(op.w, dtype=np.int64) @ cur.reshape(-1)).reshape(-1, 1, 1)
        if op.requant is None:
            cur = np.maximum(acc, 0) if getattr(op, "relu", False) else acc
        else:
            cur = ref_requant(acc, op.requant)
            if isinstance(op, Conv) and op.pool is not None:
                cur = ref_pool(cur, op.pool.kernel, op.pool.stride)
        vals[op.out] = cur
    return vals


# ----------------------------------------------------------------------------- graph builders
def calibrate(acc: np.ndarray) -> Requant:
    """Constants that spread the codes of acc [Co, ...] over 0..15 (5th..95th percentile)."""
    co = acc.shape[0]
    m, b = np.zeros(co), np.zeros(co)
    for c in range(co):
        lo, hi = np.percentile(acc[c], 5), np.percentile(acc[c], 95)
        m[c] = 15.0 / max(hi - lo, 4.0)
        b[c] = -m[c] * lo + 0.3
    S, M, B = [], np.zeros(co, dtype=np.int64), np.zeros(co, dtype=np.int64)
    for t in range(math.ceil(co / 8)):
        sl = slice(8 * t, min(co, 8 * t + 8))
        s = 24
        while s > 0 and (np.abs(np.round(m[sl] * 2 ** s)).max() >= 2 ** 15 or np.abs(np.round(b[sl] * 2 ** s)).max() >= 2 ** 31):
            s -= 1
        S.append(s)
        M[sl] = np.round(m[sl] * 2 ** s)
        B[sl] = np.round(b[sl] * 2 ** s)
    return Requant(M=M, B=B, S=np.array(S, dtype=np.int64))


class Builder:
    """Builds a sequential graph op by op, calibrating each requant on the actual input."""

    def __init__(self, name, shape, seed, signed=False):
        self.rng = np.random.default_rng(seed)
        lo, hi = (-8, 8) if signed else (0, 16)
        self.x = self.rng.integers(lo, hi, size=shape).astype(np.int64)
        inp = Tensor("x", tuple(shape), signed)
        self.g = Graph(name, inp, [], {"x": inp})
        self.cur, self.val, self.n = "x", self.x, 0

    def _add(self, op, out_val, shape):
        self.g.ops.append(op)
        self.g.tensors[op.out] = Tensor(op.out, shape)
        self.cur, self.val = op.out, out_val

    def conv(self, co, k, pad=None, stride=1, pool=False, requant=True):
        self.n += 1
        pad = k // 2 if pad is None else pad
        w = self.rng.integers(-8, 8, size=(co, self.val.shape[0], k, k)).astype(np.int64)
        acc = ref_conv(self.val, w, stride, pad)
        rq = calibrate(acc) if requant else None
        op = Conv("conv%d" % self.n, self.cur, "t%d" % self.n, w, stride, pad, rq,
                  MaxPool() if pool else None)
        out = acc if rq is None else ref_requant(acc, rq)
        if pool:
            out = ref_pool(out, 2, 2)
        self._add(op, out, out.shape)
        return self

    def linear(self, n_out, requant=False):
        self.n += 1
        n_in = self.val.size
        w = self.rng.integers(-8, 8, size=(n_out, n_in)).astype(np.int64)
        acc = (w @ self.val.reshape(-1)).reshape(-1, 1, 1)
        rq = calibrate(acc.reshape(n_out, 1)) if requant else None
        op = Linear("fc%d" % self.n, self.cur, "t%d" % self.n, w, requant=rq,
                    scale=None if requant else np.full(n_out, 0.01), bias=None if requant else np.zeros(n_out))
        out = acc if rq is None else ref_requant(acc, rq)
        self._add(op, out, (n_out, 1, 1))
        return self

    def done(self):
        return self.g, self.x


def cases() -> dict:
    """name -> (graph, x). The RTL list of the backend task."""
    return {
        "conv3x3_c8": Builder("conv3x3_c8", (8, 4, 4), 1).conv(8, 3).done(),
        "conv_signed_c3_co16": Builder("conv_signed_c3_co16", (3, 5, 5), 2, signed=True).conv(16, 3).done(),
        "conv_ci16": Builder("conv_ci16", (16, 4, 4), 3).conv(8, 3).done(),
        "conv1x1": Builder("conv1x1", (8, 5, 5), 4).conv(8, 1).done(),
        "conv_pool": Builder("conv_pool", (8, 6, 6), 5).conv(8, 3, pool=True).done(),
        "chain2": Builder("chain2", (8, 5, 5), 6).conv(8, 3).conv(8, 3).done(),
        "linear_final": Builder("linear_final", (8, 4, 4), 7).conv(8, 3, pool=True).linear(10).done(),
        "big_batched": Builder("big_batched", (16, 10, 10), 8).conv(8, 3).done(),
        # with the activation region cut to 160 words: the first layer streams its input in
        # bands from the host and pools band by band; the next two layers' maps overlap
        # (output written over input words that are dead by then, liveness-checked)
        "stream_overlap": Builder("stream_overlap", (3, 12, 12), 10, signed=True)
        .conv(8, 3, pool=True).conv(16, 3).conv(8, 3).done(),
    }


CASE_HW = {"stream_overlap": HwConfig(xmem_act_words=160)}


def hw_of(name):
    return CASE_HW.get(name, HwConfig())


def model_cases() -> dict:
    """Shapes of the frontend's example models (compiler/models.py) with random weights; long
    RTL runs (minutes), so only played on request: tests/test_compiler_backend.py --run lenet16."""
    return {
        "lenet16": Builder("lenet16", (3, 16, 16), 11, signed=True).conv(16, 3, pool=True)
        .conv(16, 3, pool=True).conv(32, 3, pool=True).linear(10).done(),
        "mlp": Builder("mlp", (3, 16, 16), 12, signed=True).linear(64, requant=True)
        .linear(32, requant=True).linear(10).done(),
        "bottleneck": Builder("bottleneck", (3, 16, 16), 13).conv(16, 3, pool=True).conv(8, 1, pad=0)
        .conv(16, 3, pool=True).conv(32, 1, pad=0).conv(32, 3, pad=0).linear(10).done(),
        "lenet32": Builder("lenet32", (3, 32, 32), 14, signed=True).conv(16, 3, pool=True)
        .conv(32, 3, pool=True).conv(32, 3, pool=True).linear(10).done(),
    }


def mixed_case():
    """A larger program for structure checks only: signed input, chain, pool, two Linears."""
    return (Builder("mixed", (3, 8, 8), 9, signed=True).conv(16, 3).conv(8, 3, pool=True)
            .linear(24, requant=True).linear(10).done())


# ----------------------------------------------------------------------------- RTL runner
def assemble(cmd_path: Path, out: Path, psum_bw: int = 24, static: bool = False) -> None:
    subprocess.run([sys.executable, str(ASM), str(cmd_path), "--out", str(out), "--psum-bw", str(psum_bw)]
                   + (["--static"] if static else []), check=True, capture_output=True, text=True)


def run_rtl(name: str, prog, work: Path, static: bool = True) -> dict:
    """Assemble and play a program (static schedule and +static by default); returns
    {'pass', 'cycles', 'wait', 'lines', 'checks', 'log'}. A static run passes only with no wait
    cycle and cycles = lines + 2."""
    work.mkdir(parents=True, exist_ok=True)
    cmd = work / (name + ".cmd")
    backend.write_cmd(prog, str(cmd))
    assemble(cmd, work, prog.psum_bw, static)
    vvp = work / "vvp_nodump.sh"                       # skip the VCD: long runs make GBs of it
    vvp.write_text('#!/bin/sh\nexec vvp "$@" -none\n')
    vvp.chmod(0o755)
    env = dict(os.environ, TMPDIR=str(SCRATCH))
    r = subprocess.run(["make", "-s", "prog", "DIR=%s" % work, "BUILD=%s" % (work / "bin"), "VVP=%s" % vvp,
                        "DEFS=-Pcore_prog_tb.psum_bw=%d" % prog.psum_bw, "PLUSARGS=%s" % ("+static" if static else "")],
                       cwd=HW_DIR, capture_output=True, text=True, env=env)
    log = r.stdout + r.stderr
    (work / "run.log").write_text(log)
    m = re.search(r"^cycles (\d+) \(wait cycles (\d+)\)\s+checks (\d+)", log, re.M)
    n = re.search(r"^program lines (\d+)", log, re.M)
    res = {"pass": "TB_PASS core_prog_tb" in log, "cycles": int(m.group(1)) if m else None,
           "wait": int(m.group(2)) if m else None, "checks": int(m.group(3)) if m else None,
           "lines": int(n.group(1)) if n else None, "log": log}
    if static:
        res["pass"] = bool(res["pass"] and res["wait"] == 0 and res["lines"] is not None
                           and res["cycles"] == res["lines"] + 2)
    return res


# ----------------------------------------------------------------------------- tests
HW = HwConfig()


@pytest.mark.parametrize("name", list(cases()))
def test_backend_evaluation_matches_reference(name):
    g, x = cases()[name]
    ref = reference(g, x)
    vals = backend.evaluate(backend.lower(g), x, ref)
    assert np.array_equal(vals[-1]["out"], ref[g.ops[-1].out])
    if g.ops[-1].requant is not None:       # the calibration spreads codes
        assert len(np.unique(ref[g.ops[-1].out])) >= 8


@pytest.mark.parametrize("mode", backend.MODES)
@pytest.mark.parametrize("name", list(cases()))
def test_compile_and_assemble(name, mode, tmp_path):
    g, x = cases()[name]
    prog = backend.compile_graph(g, x, reference(g, x), hw_of(name), check="layer", mode=mode)
    assert prog.commands[-1] == "END" and prog.psum_bw == 24 and prog.final_output == g.ops[-1].out
    st = prog.stats
    assert st["xmem_act_high"] <= hw_of(name).xmem_act_words and st["xmem_w_high"] <= 0x800 and st["pmem_high"] <= 2048
    assert st["array_passes"] == st["weight_loads"] and st["array_passes"] + st["os_tiles"] > 0
    assert len(st["modes"]) == len(g.ops)
    if mode == "ws":
        assert set(st["modes"]) == {"ws"} and st["os_tiles"] == 0
    if mode == "os":                    # OS wherever a plan fits (l0_tr for chained layers)
        assert st["modes"][0] == "os"
        assert all(m == "os" or ls["os_reason"] for m, ls in zip(st["modes"], st["layers"]))
    if mode == "auto":
        assert all(ls["est_cycles"] == min(c for c in (ls["est_cycles_ws"], ls["est_cycles_os"]) if c)
                   for ls in st["layers"])
    assemble_dir = tmp_path / "asm"
    cmd = tmp_path / "p.cmd"
    backend.write_cmd(prog, str(cmd))
    assemble(cmd, assemble_dir)
    prog_lines = [l for l in (assemble_dir / "program.txt").read_text().splitlines() if not l.startswith("#")]
    expect = (assemble_dir / "expect.txt").read_text().split()
    assert len(prog_lines) > 0 and len(expect) == st["xmem_checks"] + st["sfp_checks"] + 1


@pytest.mark.parametrize("mode", backend.MODES)
@pytest.mark.parametrize("name", list(model_cases()))
def test_model_shapes_compile(name, mode):
    g, x = model_cases()[name]
    prog = backend.compile_graph(g, x, reference(g, x), HW, check="final", mode=mode)
    assert prog.stats["sfp_checks"] == 2 and prog.stats["xmem_act_high"] <= 0x400
    assert prog.stats["modes"][0] == ("ws" if mode == "ws" else "os")      # OS wins the first layer of all four


# The WS programs of hardware/compiled/examples/ are this file's main() output (check layer) with
# the backend's defaults (WS_GATHER, OS_IM2COL_SHARE on, plan search off); mode='ws' must emit
# them line for line. With both switches off it emits the first version's programs (the files
# before the gather / im2col-sharing change, git history).
EXAMPLES = ROOT / "hardware" / "compiled" / "examples"


@pytest.mark.parametrize("name", [n for n in cases() if (EXAMPLES / (n + ".cmd")).is_file()])
def test_ws_mode_reproduces_committed_examples(name):
    g, x = cases()[name]
    prog = backend.compile_graph(g, x, reference(g, x), hw_of(name), check="layer", mode="ws")
    want = (EXAMPLES / (name + ".cmd")).read_text().splitlines()
    assert prog.commands[1:] == want[1:]                 # line 0 is the generator comment


def test_chained_os_through_transposed_l0(monkeypatch):
    """The graph input feeds OS from host im2col words; a chained layer (SFU-written pixel words)
    through the transposed L0 write (GEMM_TILE OS tr=, K = 9 * 8 * groups). auto keeps WS there
    (about 9 cycles per pixel word); with L0_TRANSPOSED_WRITE off, OS is the first layer only."""
    g, x = mixed_case()                  # conv 3->16, conv 16->8 + pool, Linear 128->24, Linear 24->10
    prog = backend.compile_graph(g, x, reference(g, x), HW, mode="os")
    assert prog.stats["modes"] == ["os"] * 4
    l0, l1, l2 = prog.stats["layers"][:3]
    assert l0["os_source"] == "host" and l0["k"] == 27
    assert l1["os_source"] == "l0_tr" and l1["k"] == 9 * 8 * 2 and l2["k"] == 16 * 8
    tr = [c for c in prog.commands if c.startswith("GEMM_TILE OS tr=")]
    assert tr and all(len(c.split()[2].split("=")[1].split(",")) == int(c.split()[4].split("=")[1]) for c in tr)
    assert backend.compile_graph(g, x, reference(g, x), HW, mode="auto").stats["modes"] == ["os", "ws", "ws", "ws"]
    monkeypatch.setattr(backend, "L0_TRANSPOSED_WRITE", False)
    prog = backend.compile_graph(g, x, reference(g, x), HW, mode="os")
    assert prog.stats["modes"] == ["os", "ws", "ws", "ws"]
    assert "transposed" in prog.stats["layers"][1]["os_reason"] and prog.stats["mode_switches"] == 1
    i_ws = prog.commands.index("CONFIG mode=WS")
    assert all(not c.startswith("GEMM_TILE OS") for c in prog.commands[i_ws:])


def test_tr_addresses_and_weights():
    """l0_tr tile: per (kh, kw, g) one pixel word per L0 row; weight word k = ((kh*3+kw)*G+g)*8+c."""
    g, x = cases()["chain2"]
    L = backend.lower(g)[1]                                   # 8 -> 8, 3x3 pad 1 on 5x5
    lin = backend.Layout(0x100, 1, 5, 5, 1)
    pos = [(0, m) for m in range(5)] + [(1, 0), (1, 1), (1, 2)]
    a = backend.os_tr_addrs(L, lin, pos)
    assert len(a) == 72 and a[:8] == [lin.addr(0, y, xx) for (y, xx) in pos]
    assert a[8 * 4 + 7] == lin.addr(0, 1 + 1, 2 + 1)          # kh = kw = 1, row 7 = position (1, 2)
    assert backend.os_tr_addrs(L, lin, pos[:3])[3:8] == [lin.addr(0, 0, 0)] * 5   # unused rows repeat position 0
    w = backend.os_weight_words_tr(L, 0)
    assert len(w) == 72 and w[8 * 4 + 3] == backend.vec([int(L.w[n, 3, 1, 1]) for n in range(8)], 4)


def test_assembler_tr_slots(tmp_path):
    """GEMM_TILE OS tr=: 9 cycles per pixel word (read, wr + tr, IFIFO weight, 6 busy), then K
    execute words; the static schedule assembles it (tools/assemble_prog.py)."""
    sys.path.insert(0, str(ROOT / "tools"))
    import assemble_prog as ap
    a = ap.Asm(ap.load_defs(), 8, 8, 24)
    a.cfg["mode"] = 1
    a.cmd("GEMM_TILE", ["OS"], {"tr": ",".join(str(i) for i in range(16)), "w": "0x400", "k": "16"})
    bit = lambda n: 1 << a.b["INST_" + n][1]
    words = [w for _, w, _, _ in a.lines]
    trw = [i for i, w in enumerate(words) if w & bit("L0_TR")]
    assert len(trw) == 16 and all(b - a_ == 9 for a_, b in zip(trw, trw[1:]))
    assert sum(1 for w in words if w & bit("IFIFO_WR")) == 16 and sum(1 for w in words if w & bit("EXECUTE")) == 16
    assert len(words) == 1 + 16 * 9 + 16
    with pytest.raises(ValueError):
        a.cmd("GEMM_TILE", ["OS"], {"tr": "1,2,3", "w": "0x400", "k": "3"})


def test_os_tile_layout():
    """Squeezed shape in OS: 2 position tiles, K = 72 (no channel padding), one SFU word per
    output, drained rows read bottom first (OFIFO entry i = row 7 - i, regress_gen.os_squeezed)."""
    g, x = cases()["conv3x3_c8"]
    prog = backend.compile_graph(g, x, reference(g, x), HW, mode="os")
    gemm = [c for c in prog.commands if c.startswith("GEMM_TILE OS")]
    assert len(gemm) == 2 and all(" k=72 " in c for c in gemm)
    assert prog.commands.count("CLEAR_OS_ACC") == prog.commands.count("DRAIN_OS") == 2
    rq = [c for c in prog.commands if c.startswith("REQUANT ")]
    assert [int(c.split()[1].split("=")[1]) for c in rq[:8]] == list(range(7, -1, -1))
    L = backend.lower(g)[0]
    w = backend.os_weight_words(L, 0)
    assert len(w) == 72 and w[1] == backend.vec([int(L.w[n, 1, 0, 0]) for n in range(8)], 4)
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    a = backend.os_act_words(L, xp, [(0, 0), (0, 1)])
    assert a[8 * 4 + 3] == backend.vec([xp[3, 1, 1], xp[3, 1, 2]] + [0] * 6, 4)      # k = (1*3+1)*8 + 3


def test_auto_takes_the_cheaper_estimate():
    for name in ("conv1x1", "conv3x3_c8", "linear_final"):
        g, x = cases()[name]
        prog = backend.compile_graph(g, x, reference(g, x), HW, mode="auto")
        for ls in prog.stats["layers"]:
            ests = [c for c in (ls["est_cycles_ws"], ls["est_cycles_os"]) if c is not None]
            assert ls["est_cycles"] == min(ests)
    g, x = cases()["conv1x1"]                            # 1x1, 25 pixels: one WS pass beats 4 OS tiles
    assert backend.compile_graph(g, x, reference(g, x), HW, mode="auto").stats["modes"] == ["ws"]


# RTL cycles (core_prog_tb +static, real RTL) with the tight static placement, WS gather and
# shared im2col words; without those two: 168, 717, 1235, 605, 1387, 1823, 917, 3879, 1292; the
# sequential placement gave 346, 1499, 2744, 896, 2142, 3652, 1482, 5027, 1726 (README RTL table).
@pytest.mark.parametrize("name,mode,cycles", [
    ("conv1x1", "ws", 168), ("conv3x3_c8", "ws", 663), ("conv_pool", "ws", 1145),
    ("conv3x3_c8", "os", 581), ("conv_pool", "os", 1387), ("chain2", "auto", 1679),
    ("linear_final", "auto", 893), ("chain2", "os", 3879), ("linear_final", "os", 1268)])
def test_cycle_estimate_matches_rtl(name, mode, cycles):
    g, x = cases()[name]
    assert backend.compile_graph(g, x, reference(g, x), HW, check="layer", mode=mode).stats["est_cycles"] == cycles


@pytest.mark.parametrize("name", ["conv3x3_c8", "chain2", "linear_final", "stream_overlap"])
def test_estimate_is_the_static_schedule(name, tmp_path):
    """cycles.estimate places the commands with the assembler's static placement, so the
    program's est_cycles equals the --static program's line count + 2; for the sequential
    placement the older calibrated model (fallback) agrees with the assembler's Timing."""
    from compiler import cycles
    g, x = cases()[name]
    for mode in ("ws", "os"):
        prog = backend.compile_graph(g, x, reference(g, x), hw_of(name), check="layer", mode=mode)
        backend.write_cmd(prog, str(tmp_path / "p.cmd"))
        assemble(tmp_path / "p.cmd", tmp_path / mode, static=True)
        lines = [l for l in (tmp_path / mode / "program.txt").read_text().splitlines() if not l.startswith("#")]
        assert prog.stats["est_cycles"] == len(lines) + cycles.TAIL
        if not any(" tr=" in c for c in prog.commands):    # the fallback model predates l0_tr
            a = cycles.assemble_lines(prog.commands)
            assert cycles._estimate_calibrated(a, cycles._asm_module()) == \
                cycles.estimate(prog.commands, placement="seq")


@pytest.mark.parametrize("name", ["chain2", "linear_final", "conv_pool"])
def test_layer_marginals_sum_to_the_program(name):
    """With the tight placement layers overlap: the whole program is placed once, and the
    per-layer costs in place telescope exactly to it."""
    from compiler import cycles
    g, x = cases()[name]
    for mode in ("ws", "os", "auto"):
        st = backend.compile_graph(g, x, reference(g, x), hw_of(name), check="layer", mode=mode).stats
        assert st["est_head"] + sum(ls["est_marginal"] for ls in st["layers"]) + st["est_end"] + cycles.TAIL \
            == st["est_cycles"]


# WS mechanics (the first layer would otherwise pick OS)
def test_big_case_needs_bursts_and_batches(monkeypatch):
    """Contiguous runs (WS_GATHER off): 118 pixels per pass need 2 bursts and 2 pmem batches.
    Gathered, a pass stores its 100 used pixels only, so the 18 passes fit pmem in one batch."""
    g, x = cases()["big_batched"]
    prog = backend.compile_graph(g, x, reference(g, x), HW, mode="ws")
    (L,) = prog.stats["layers"]
    assert L["gather"] and L["pixels_per_pass"] == 100 and L["batches"] == 1
    assert prog.stats["gemm_bursts"] == 2 * prog.stats["array_passes"]     # 64 + 36 pixels
    monkeypatch.setattr(backend, "WS_GATHER", False)
    prog = backend.compile_graph(g, x, reference(g, x), HW, mode="ws")
    (L,) = prog.stats["layers"]
    assert L["batches"] > 1 and not L["gather"]
    assert prog.stats["gemm_bursts"] > prog.stats["array_passes"]          # > 64 pixels per pass
    assert any(c.startswith("SFU ") and "wb=" in c for c in prog.commands)  # raw partial sums


def test_ws_gather_streams_only_used_pixels(monkeypatch):
    """3x3 on a 4x4 map: each of the 9 passes streams the 16 pixels its outputs use (pix=), not
    the 22-pixel run with the border pixels between rows; the psums are stored contiguously and
    every SFU window reads pass j at j * 16 + y * 4 + x. A 1x1 conv streams no border pixel and
    keeps act= n=."""
    g, x = cases()["conv3x3_c8"]
    prog = backend.compile_graph(g, x, reference(g, x), HW, check="layer", mode="ws")
    gemm = [c for c in prog.commands if c.startswith("GEMM_TILE WS")]
    assert len(gemm) == 9 and all(c.split()[2].startswith("pix=") for c in gemm)
    L = backend.lower(g)[0]
    lin = backend.Layout(prog.stats["layers"][0]["in_base"], 1, 4, 4, 1)
    first = [int(a) for a in gemm[4].split()[2][4:].split(",")]           # pass k(1, 1)
    assert first == [lin.addr(0, y + 1, xx + 1) for y in range(4) for xx in range(4)]
    rq = [c for c in prog.commands if c.startswith("REQUANT ")]
    assert [int(a) for a in rq[5].split()[1][6:].split(",")] == [j * 16 + 5 for j in range(9)]  # (1, 1)
    gathered = prog.stats["est_cycles"]
    monkeypatch.setattr(backend, "WS_GATHER", False)
    prog = backend.compile_graph(g, x, reference(g, x), HW, check="layer", mode="ws")
    assert all(" n=22 " in c for c in prog.commands if c.startswith("GEMM_TILE WS"))
    assert gathered < prog.stats["est_cycles"]
    g, x = cases()["conv1x1"]
    prog = backend.compile_graph(g, x, reference(g, x), HW, mode="ws")
    assert not prog.stats["layers"][0]["gather"]
    assert all(" act=" in c for c in prog.commands if c.startswith("GEMM_TILE WS"))


def _replay_os_tiles(prog, layer, wo, signed):
    """Replays LOAD / FILL into an xmem model and returns, per host-fed GEMM_TILE OS of the first
    layer, the products [positions, channels] and the (output group, first position, band row)."""
    lanes = lambda w, sg: [((w >> (4 * i)) & 15) - (16 if sg and (w >> (4 * i)) & 8 else 0) for i in range(8)]
    xmem, out, cur = {}, [], None
    for c in prog.commands:
        m = re.match(r"# OS tile o(\d+), positions (\d+)\.\.(\d+) of rows (\d+)", c)
        if m:
            cur = tuple(int(v) for v in m.groups())
        t = c.split("#", 1)[0].split()
        if not t:
            continue
        if t[0] == "LOAD":
            for i, w in enumerate(t[2:]):
                xmem[int(t[1], 0) + i] = int(w, 16)
        elif t[0] == "FILL":
            for i in range(int(t[2])):
                xmem[int(t[1], 0) + i] = int(t[3], 16) if len(t) > 3 else 0
        elif t[0] == "GEMM_TILE" and t[1] == "OS" and "act=" in c:
            kv = dict(s.split("=", 1) for s in t[2:])
            act, w, k = int(kv["act"], 0), int(kv["w"], 0), int(kv["k"])
            A = np.array([lanes(xmem[act + i], signed) for i in range(k)])
            W = np.array([lanes(xmem[w + i], True) for i in range(k)])
            out.append((A.T @ W, cur))
    return out


@pytest.mark.parametrize("shape,wo", [((8, 4, 4), 4), ((3, 16, 16), 16)])
def test_os_im2col_words_shared_across_kernel_rows(monkeypatch, shape, wo):
    """Graph-input OS layer with OS_IM2COL_SHARE: every tile's GEMM (replayed from the program's
    LOAD words) equals the conv sums at its positions, with fewer host words than one K-word
    block per tile (Wo = 4: tiles of 2 rows; Wo = 16: 2 blocks of 8 positions per row)."""
    signed = shape[0] == 3
    g, x = Builder("share", shape, 21, signed=signed).conv(16, 3).done()
    prog = backend.compile_graph(g, x, reference(g, x), HW, check="final", mode="os")
    L = backend.lower(g)[0]
    acc = backend.conv_acc(x, L.w, 1, 1)
    tiles = _replay_os_tiles(prog, L, wo, signed)
    assert len(tiles) == 2 * shape[1] * shape[2] // 8
    for prod, (o, p0, p1, y0) in tiles:
        for m in range(p1 - p0 + 1):
            y, xx = y0 + (p0 + m) // wo, (p0 + m) % wo
            assert list(prod[m]) == [int(acc[8 * o + n, y, xx]) for n in range(8)]
    shared = prog.stats["bus_words"]
    monkeypatch.setattr(backend, "OS_IM2COL_SHARE", False)
    prog = backend.compile_graph(g, x, reference(g, x), HW, check="final", mode="os")
    assert shared < prog.stats["bus_words"]


def test_per_layer_mode_list():
    g, x = mixed_case()
    ref = reference(g, x)
    prog = backend.compile_graph(g, x, ref, HW, mode=["os", "ws", "os", "ws"])
    assert prog.stats["modes"] == ["os", "ws", "os", "ws"]
    with pytest.raises(ValueError):
        backend.compile_graph(g, x, ref, HW, mode=["os", "ws"])


def test_plan_search_takes_the_cheapest_plan():
    """24 -> 8, 3x3 + pool on 12x12: band_cost's first plan (12 rows, 3 pmem batches) is not the
    cheapest once placed; search=True keeps 6-row bands in one batch. Off by default."""
    g, x = Builder("search", (24, 12, 12), 31).conv(8, 3, pool=True).done()
    ref = reference(g, x)
    plain = backend.compile_graph(g, x, ref, HW, check="final", mode="ws")
    found = backend.compile_graph(g, x, ref, HW, check="final", mode="ws", search=True)
    assert not plain.stats["plan_search"] and found.stats["plan_search"]
    assert (plain.stats["layers"][0]["rows_per_band"], plain.stats["layers"][0]["batches"]) == (12, 3)
    assert (found.stats["layers"][0]["rows_per_band"], found.stats["layers"][0]["batches"]) == (6, 1)
    assert found.stats["est_cycles"] < plain.stats["est_cycles"]


def test_stream_and_overlap_plans():
    g, x = cases()["stream_overlap"]
    prog = backend.compile_graph(g, x, reference(g, x), hw_of("stream_overlap"), mode="ws")
    l1, l2, l3 = prog.stats["layers"]
    assert l1["streamed_input"] and l1["rows_per_band"] < 12 and not l1["overlap"]
    assert l2["overlap"] and l3["overlap"]
    assert prog.stats["xmem_act_high"] <= 160


def test_unsafe_overlap_is_rejected(monkeypatch):
    """conv3's output would overwrite input words that its second output group still reads: no
    resident plan, so it spills (host spill), or without spill does not fit."""
    hw = HwConfig(xmem_act_words=160)
    g, x = Builder("unsafe", (3, 6, 6), 4).conv(8, 3).conv(16, 3).conv(8, 3).done()
    prog = backend.compile_graph(g, x, reference(g, x), hw, mode="ws")
    assert prog.stats["layers"][1]["overlap"]                   # safe: written after the last read
    g, x = Builder("unsafe", (3, 6, 6), 4).conv(8, 3).conv(16, 3).conv(16, 3).done()
    prog = backend.compile_graph(g, x, reference(g, x), hw, mode="ws")
    assert [ls["spill_in"] or ls["spill_out"] for ls in prog.stats["layers"]] == [False, False, True]
    monkeypatch.setattr(backend, "HOST_SPILL", False)
    with pytest.raises(ValueError, match="conv3: does not fit"):
        backend.compile_graph(g, x, reference(g, x), hw, mode="ws")


def test_lenet32_shape_fits():
    """A 3x32x32 input (1156 padded words) needs streaming; 16x16x16 -> 32x8x8 needs overlap."""
    g, x = (Builder("lenet32", (3, 32, 32), 1, signed=True).conv(16, 3, pool=True).conv(32, 3, pool=True)
            .conv(32, 3, pool=True).linear(10).done())
    prog = backend.compile_graph(g, x, reference(g, x), HW, check="final", mode="ws")
    l1, l2 = prog.stats["layers"][:2]
    assert l1["streamed_input"] and l2["overlap"]


def test_linear_on_graph_input_is_flattened():
    g, x = Builder("mlp", (3, 4, 4), 3, signed=True).linear(16, requant=True).linear(10).done()
    prog = backend.compile_graph(g, x, reference(g, x), HW, mode="ws")
    assert prog.stats["layers"][0]["array_passes"] == 6 * 2      # 48 inputs = 6 groups, 2 out groups


def test_requant_window_layout():
    """PARAMS once per output group, REQUANT windows read every pass word of their pixel."""
    g, x = cases()["conv_signed_c3_co16"]
    prog = backend.compile_graph(g, x, reference(g, x), HW, mode="ws")
    assert sum(c.startswith("PARAMS ") for c in prog.commands) == 2
    rq = [c for c in prog.commands if c.startswith("REQUANT ")]
    assert len(rq) == 2 * 25
    assert all(len(c.split()[1].split("=")[1].split(",")) == 9 for c in rq)
    i = prog.commands.index("CONFIG act_signed=1")
    assert i < next(k for k, c in enumerate(prog.commands) if c.startswith("PRELOAD_W"))


def test_check_final_only_checks_outputs():
    g, x = mixed_case()
    ref = reference(g, x)
    full = backend.compile_graph(g, x, ref, HW, check="layer")
    fin = backend.compile_graph(g, x, ref, HW, check="final")
    assert fin.stats["xmem_checks"] == 0 and fin.stats["sfp_checks"] == 2    # 10 logits, 2 groups
    assert full.stats["xmem_checks"] > 0
    assert len(fin.commands) < len(full.commands)


def test_ref_mismatch_is_reported():
    g, x = cases()["conv3x3_c8"]
    ref = reference(g, x)
    ref[g.ops[-1].out] = ref[g.ops[-1].out].copy()
    ref[g.ops[-1].out][0, 0, 0] ^= 1
    with pytest.raises(ValueError, match="differs"):
        backend.compile_graph(g, x, ref, HW)


def test_does_not_fit_is_reported(monkeypatch):
    """Without host spill a map that does not fit is an error; with it (the default) it spills."""
    g, x = Builder("too_big", (8, 32, 32), 1).conv(8, 3).done()
    prog = backend.compile_graph(g, x, reference(g, x), HW, mode="ws")
    assert prog.stats["layers"][0]["spill_out"]
    monkeypatch.setattr(backend, "HOST_SPILL", False)
    with pytest.raises(ValueError, match="does not fit"):
        backend.compile_graph(g, x, reference(g, x), HW, mode="ws")


def test_params_words():
    """The 13-word constant order of interfaces.md 7, as tools/assemble_prog.py packs it."""
    sys.path.insert(0, str(ROOT / "tools"))
    import assemble_prog
    w = assemble_prog.Asm.param_words([], {"m": "1,-2,3", "b": "-1,7", "s": "17"})
    assert w[0] == (1 | (0xfffe << 16)) and w[1] == 3 and w[4] == 0xffffffff and w[5] == 7 and w[12] == 17
    assert len(w) == 13


rtl = pytest.mark.skipif(os.environ.get("W284_RTL") != "1", reason="RTL runs need W284_RTL=1")


@rtl
@pytest.mark.parametrize("mode", ("ws", "os"))
@pytest.mark.parametrize("name", list(cases()))
def test_rtl(name, mode):
    g, x = cases()[name]
    prog = backend.compile_graph(g, x, reference(g, x), hw_of(name), check="layer", mode=mode)
    res = run_rtl(name, prog, SCRATCH / "rtl" / ("%s_%s" % (name, mode)))
    print("%-22s %-3s %s cycles %s (est %s) checks %s" % (name, mode, "PASS" if res["pass"] else "FAIL", res["cycles"],
                                                          prog.stats["est_cycles"], res["checks"]))
    assert res["pass"], "\n".join(l for l in res["log"].splitlines() if "MISMATCH" in l or "ERROR" in l)[:2000]


# Requantize + 2x2 max-pool in one SFU window (backend.SFU_POOL_FUSE, REQUANT_POOL, sfu_op 5)
def test_pool_fuse_is_off_by_default():
    assert backend.SFU_POOL_FUSE is False
    g, x = cases()["conv_pool"]
    prog = backend.compile_graph(g, x, reference(g, x), HW, check="layer", mode="ws")
    assert not any(c.startswith("REQUANT_POOL") for c in prog.commands) and prog.stats["rq_pool_windows"] == 0


@pytest.mark.parametrize("mode", ("ws", "os"))
def test_pool_fuse_one_window_per_pooled_output(monkeypatch, mode):
    """conv 8 -> 8 + 2x2 pool on 6x6: 9 pooled outputs, each one REQUANT_POOL over its four
    pixels' pmem words (9 per pixel in WS, 1 in OS), no POOL, no pool-temp REQUANT, no
    sfu_op 3; the expected codes are the pooled outputs; fewer cycles."""
    g, x = cases()["conv_pool"]
    ref = reference(g, x)
    plain = backend.compile_graph(g, x, ref, HW, check="layer", mode=mode)
    monkeypatch.setattr(backend, "SFU_POOL_FUSE", True)
    prog = backend.compile_graph(g, x, ref, HW, check="layer", mode=mode)
    fused = [c for c in prog.commands if c.startswith("REQUANT_POOL")]
    assert len(fused) == 9 == prog.stats["rq_pool_windows"]
    assert not any(c.startswith(("POOL ", "REQUANT ", "CONFIG sfu_op=3")) for c in prog.commands)
    per_px = 9 if mode == "ws" else 1
    for c in fused:
        groups = c.split()[1][len("addrs="):].split(";")
        assert len(groups) == 4 and all(len(gr.split(",")) == per_px for gr in groups)
    out = ref[g.ops[0].out]
    first = fused[0].split()
    lout = backend.Layout(plain.stats["layers"][0]["out_base"], 1, 3, 3, 0)
    assert first[2] == "xwb=0x%03x" % lout.at(0, 0, 0)
    assert first[3] == "expect=" + backend.vec([int(out[t, 0, 0]) for t in range(8)], 4)
    assert prog.stats["est_cycles"] < plain.stats["est_cycles"]


def test_pool_fuse_falls_back_on_a_negative_multiplier(monkeypatch):
    """A negative M_c makes the code decreasing in the sum, so requant(max) is not max(requant):
    that output group keeps REQUANT + POOL, the other group is fused."""
    g, x = Builder("neg_m", (8, 6, 6), 41).conv(16, 3, pool=True).done()
    g.ops[0].requant.M[3] = -g.ops[0].requant.M[3]          # group 0 only
    monkeypatch.setattr(backend, "SFU_POOL_FUSE", True)
    prog = backend.compile_graph(g, x, reference(g, x), HW, check="layer", mode="ws")
    pools = [c for c in prog.commands if c.startswith("POOL ")]
    assert len(pools) == 9 and prog.stats["rq_pool_windows"] == 9


@rtl
@pytest.mark.parametrize("mode", ("ws", "os", "auto"))
@pytest.mark.parametrize("name", ["conv_pool", "linear_final", "stream_overlap"])
def test_rtl_pool_fuse(monkeypatch, name, mode):
    monkeypatch.setattr(backend, "SFU_POOL_FUSE", True)
    g, x = cases()[name]
    prog = backend.compile_graph(g, x, reference(g, x), hw_of(name), check="layer", mode=mode)
    assert prog.stats["rq_pool_windows"] > 0
    res = run_rtl(name, prog, SCRATCH / "rtl" / ("%s_%s_poolfuse" % (name, mode)))
    print("%-22s %-4s pool-fuse %s cycles %s (est %s) checks %s" % (
        name, mode, "PASS" if res["pass"] else "FAIL", res["cycles"], prog.stats["est_cycles"], res["checks"]))
    assert res["pass"], "\n".join(l for l in res["log"].splitlines() if "MISMATCH" in l or "ERROR" in l)[:2000]
    assert res["cycles"] == prog.stats["est_cycles"]


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--out", default=str(SCRATCH / "cmd"))
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--check", default="layer")
    ap.add_argument("--mode", default="ws", choices=backend.MODES)
    ap.add_argument("--pool-fuse", action="store_true", help="backend.SFU_POOL_FUSE (REQUANT_POOL windows)")
    a = ap.parse_args(argv)
    backend.SFU_POOL_FUSE = a.pool_fuse
    all_cases = dict(cases(), mixed=mixed_case(), **model_cases())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in a.names or list(cases()):
        g, x = all_cases[name]
        prog = backend.compile_graph(g, x, reference(g, x), hw_of(name), check=a.check, mode=a.mode)
        backend.write_cmd(prog, str(out / (name + ".cmd")))
        st = {k: v for k, v in prog.stats.items() if k != "layers"}
        line = "%-22s lines %-6d %s" % (name, len(prog.commands), st)
        if a.run:
            res = run_rtl(name, prog, SCRATCH / "rtl" / ("%s_%s" % (name, a.mode)))
            line = "%-22s %s %s cycles %s (wait %s, est %s) checks %s" % (
                name, a.mode, "PASS" if res["pass"] else "FAIL", res["cycles"], res["wait"],
                prog.stats["est_cycles"], res["checks"])
        print(line, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])


def test_rearm_estimate_is_the_rearm_schedule(tmp_path):
    """HwConfig(weight_rearm=True): the selector and est_cycles use the re-arm placement, and
    est_cycles = the --static --rearm program's lines + 2."""
    from compiler import cycles
    from dataclasses import replace
    g, x = cases()["conv_pool"]
    hw = replace(hw_of("conv_pool"), weight_rearm=True)
    for mode in ("ws", "auto"):
        prog = backend.compile_graph(g, x, reference(g, x), hw, check="layer", mode=mode)
        backend.write_cmd(prog, str(tmp_path / "p.cmd"))
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "tools" / "assemble_prog.py"), str(tmp_path / "p.cmd"),
                        "--out", str(tmp_path / mode), "--psum-bw", str(hw.psum_bw), "--static", "--rearm"],
                       check=True, capture_output=True)
        lines = [l for l in (tmp_path / mode / "program.txt").read_text().splitlines() if not l.startswith("#")]
        assert prog.stats["est_cycles"] == len(lines) + cycles.TAIL
    ws_default = backend.compile_graph(g, x, reference(g, x), hw_of("conv_pool"), check="layer", mode="ws")
    ws_rearm = backend.compile_graph(g, x, reference(g, x), hw, check="layer", mode="ws")
    assert ws_rearm.commands == ws_default.commands                      # same program text
    assert ws_rearm.stats["est_cycles"] < ws_default.stats["est_cycles"]
