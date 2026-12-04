"""Host spill (docs/vgg16_full.md): feature maps that do not fit xmem live in host RAM.

  - Every program that compiled before host spill is byte-identical: the command file, the tight
    static program and its expected values of 131 programs (the backend cases, the model shapes,
    `mixed`, the trained example models, M1 and C16, every mode and check, with and without
    weight re-arm) against hashes recorded before the change (data/golden_programs.json).
  - The planner: spill only when no resident plan fits; every spilled plan fits xmem and pmem.
  - VGG16-sq shapes (random weights, no checkpoint): every layer has a plan, the deep layers use
    8x8 tiles with channel-group batches, and the estimate is the program's.
  - Spilled code words are checked where they are written, also with check='final'.
  - With W284_RTL=1: a spilled network on the RTL (core_prog_tb +static): PASS, cycles = estimate.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from compiler import backend, cycles, run  # noqa: E402
from compiler.ir import HwConfig  # noqa: E402
import test_compiler_backend as T  # noqa: E402

GOLDEN = Path(__file__).resolve().parent / "data" / "golden_programs.json"
HAVE_CIFAR = (run.data_root() / "cifar-10-batches-py" / "test_batch").is_file()


def _hash(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def program_hashes(prog, hw: HwConfig) -> dict:
    """{'cmd', 'prog', 'est'}: the command file, the tight static program + expects (as
    tools/assemble_prog.py --static writes them) and the estimate."""
    tools = str(T.ROOT / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import assemble_prog
    import static_sched
    parsed = cycles._parsed(prog.commands)
    a = assemble_prog.Asm(assemble_prog.load_defs(), 8, 8, prog.psum_bw)
    for op, args, kv, _n in parsed:
        a.cmd(op, args, kv)
    if static_sched.tight_capable(parsed) is not None:
        text = "seq"
    else:
        p = static_sched.place(assemble_prog.Asm(a.b, 8, 8, prog.psum_bw), parsed, hw.weight_rearm)
        lines, exp, _st = p.program()
        text = "\n".join(lines) + "\n--\n" + "\n".join(exp)
    return dict(cmd=_hash("\n".join(prog.commands)), prog=_hash(text), est=prog.stats["est_cycles"])


def golden_programs():
    """(key, thunk -> (Program, HwConfig)) of every program in data/golden_programs.json."""
    allc = dict(T.cases(), mixed=T.mixed_case(), **T.model_cases())
    for name in allc:
        for mode in backend.MODES:
            for check in ("layer", "final"):
                yield "%s/%s/%s" % (name, mode, check), (lambda n=name, m=mode, c=check: (
                    backend.compile_graph(*allc[n], T.reference(*allc[n]), T.hw_of(n), check=c, mode=m), T.hw_of(n)))
        hw = replace(T.hw_of(name), weight_rearm=True)
        yield "%s/auto/layer/rearm" % name, (lambda n=name, h=hw: (
            backend.compile_graph(*allc[n], T.reference(*allc[n]), h, check="layer", mode="auto"), h))
    for name in ("lenet16", "lenet32", "mlp", "bottleneck"):
        for mode in ("auto", "ws", "os"):
            for check in ("final", "layer"):
                yield "trained_%s/%s/%s" % (name, mode, check), (lambda n=name, m=mode, c=check: (
                    run.compile_model(n, 0, c, mode=m)["prog"], HwConfig()))
    for mode in ("ws", "os", "auto"):
        yield "m1/%s" % mode, (lambda m=mode: (run.compile_m1(m)["prog"], HwConfig(psum_bw=16)))
        for rq in (False, True):
            yield "c16/%s/%s" % (mode, rq), (lambda m=mode, r=rq: (run.compile_c16(m, requant=r)["prog"],
                                                                   HwConfig(psum_bw=16)))


def test_default_programs_are_byte_identical():
    want = json.loads(GOLDEN.read_text())
    seen = 0
    for key, thunk in golden_programs():
        if key.startswith("trained_") and not HAVE_CIFAR:
            continue
        prog, hw = thunk()
        assert not any(ls.get("spill_in") or ls.get("spill_out") for ls in prog.stats["layers"]), key
        assert program_hashes(prog, hw) == want[key], key
        seen += 1
    assert seen >= (131 if HAVE_CIFAR else 131 - 24)


# ----------------------------------------------------------------------------- the planner
def vgg_like(shape, co, pool, seed=0, signed=False):
    """One conv layer (3x3, padding 1, requant [+ pool]) followed by a 1x1 conv, so its output is
    an intermediate map with a padded consumer."""
    b = T.Builder("vgg_like", shape, seed, signed=signed).conv(co, 3, pool=pool).conv(8, 1, pad=0)
    return b.done()


@pytest.mark.parametrize("shape,co,pool", [((64, 32, 32), 64, True), ((128, 16, 16), 128, True),
                                           ((256, 8, 8), 256, False), ((512, 2, 2), 512, False),
                                           ((512, 2, 2), 512, True)])
def test_spill_plans_fit(shape, co, pool):
    """VGG16-sq's spilled shapes: every candidate keeps its buffer, zero word, window or map and
    pool temp inside xmem without overlap and its passes inside pmem; the cheapest uses tiles of
    at least 4 pixels and, where 8x8 tiles exist, channel-group batches when all groups do not fit."""
    hw = HwConfig()
    g, _x = vgg_like(shape, co, pool)
    L = backend.lower(g)[0]
    plans = backend.spill_plan_candidates(L, None, True, 0, hw)
    assert plans
    for P in plans[:50]:
        regions = []
        if P.in_host:
            regions.append((P.buf_base, P.gb * P.buf_rows * P.buf_cols))
            regions.append((P.zero, 1))
        if P.lout is not None:
            regions.append((P.lout.base, P.lout.words))
        if P.temp_base is not None and P.temp_base < hw.xmem_w_base:
            regions.append((P.temp_base, P.rows * P.cols))
        regions.sort()
        for (a, n), (b, _m) in zip(regions, regions[1:]):
            assert a + n <= b
        assert all(0 <= a and a + n <= hw.xmem_act_words for a, n in regions)
        assert P.cap * P.cnt + (P.cnt if P.batches > 1 else 0) <= hw.pmem_words
        assert P.batches == math.ceil(P.n_pass / P.cap)
        if P.gb < math.ceil(L.ci / 8):
            assert P.cap == P.gb * 9
    best = plans[0]
    assert best.rows * best.cols >= min(4, L.conv_hw[0] * L.conv_hw[1])
    if L.ci >= 256 and L.conv_hw[0] >= 8:
        assert (best.rows, best.cols) == (8, 8) and best.gb < L.ci // 8


def test_spill_only_when_nothing_fits():
    """A layer that fits with resident maps never spills; one that does not gets a spill plan."""
    g, x = T.cases()["big_batched"]
    prog = backend.compile_graph(g, x, T.reference(g, x), HwConfig(), check="final")
    assert not any(ls["spill_in"] or ls["spill_out"] for ls in prog.stats["layers"])
    g, x = vgg_like((16, 16, 16), 32, False)
    prog = backend.compile_graph(g, x, T.reference(g, x), HwConfig(xmem_act_words=256), check="final", mode="ws")
    l0, l1 = prog.stats["layers"]
    assert l0["spill_out"] and l1["spill_in"]


def test_spilled_codes_are_checked_where_written():
    """check='final' checks only the last layer, except the codes that go to the host: every
    Window write has an XMEM_CHECK, so a core_prog_tb run confirms the values later LOADs assume."""
    g, x = vgg_like((16, 16, 16), 32, False)
    prog = backend.compile_graph(g, x, T.reference(g, x), HwConfig(xmem_act_words=256), check="final", mode="ws")
    l0 = prog.stats["layers"][0]
    assert l0["host_out_words"] == 4 * 16 * 16 and l0["xmem_checks"] == l0["host_out_words"]
    tot = prog.stats["est_head"] + sum(ls["est_marginal"] for ls in prog.stats["layers"]) + prog.stats["est_end"]
    assert tot + cycles.TAIL == prog.stats["est_cycles"]


def test_vgg16_sq_shapes_compile_per_layer():
    """Every VGG16-sq layer shape (random weights) has a plan; the 512-channel 2x2 layers run as
    one 2x2 tile with all 64 input groups resident and the weights through the ring."""
    from qvgg import models as qm
    spec = qm.VGG16_SQ_CFG
    shapes, c, h = [], 3, 32
    for v in spec:
        if v == "M":
            h //= 2
            shapes[-1] = shapes[-1][:2] + (True,)
            continue
        co = int(v[1:]) if isinstance(v, str) else int(v)
        shapes.append(((c, h, h), co, False))
        c = co
    hw = HwConfig()
    for (shape, co, pool) in shapes:
        g, _x = vgg_like(shape, co, pool, signed=shape[0] == 3)
        L = backend.lower(g)[0]
        fits = backend.plan_candidates(L, None, True, 1, hw)
        plans = fits or backend.spill_plan_candidates(L, None, True, 1, hw) or \
            backend.os_plan_candidates(L, True, 1, hw, None, spill=True)
        assert plans, (shape, co)
    L = backend.lower(vgg_like((512, 2, 2), 512, False)[0])[0]
    best = backend.spill_plan_candidates(L, None, True, 1, hw)[0]
    assert (best.rows, best.cols, best.gb, best.batches) == (2, 2, 64, 2)     # 576 passes x 4 words > pmem


rtl = pytest.mark.skipif(os.environ.get("W284_RTL") != "1", reason="RTL runs need W284_RTL=1")


def spill_net():
    """The small network of pcie/python/tests/test_spill.py ('small'): conv 3->16 + pool (OS,
    spill out), conv 16->16 (spill in and out, 6x6 tiles), conv 16->8 + pool (spilled in), FC, on
    a 128-word activation region."""
    b = T.Builder("spill_net", (3, 12, 12), 21, signed=True).conv(16, 3, pool=True).conv(16, 3) \
        .conv(8, 3, pool=True).linear(10)
    return b.done()


def test_spill_net_spills():
    g, x = spill_net()
    prog = backend.compile_graph(g, x, T.reference(g, x), HwConfig(xmem_act_words=128), check="layer")
    ls = prog.stats["layers"]
    assert ls[0]["spill_out"] and ls[1]["spill_in"] and ls[1]["spill_out"] and ls[2]["spill_in"]


@rtl
@pytest.mark.parametrize("check", ["layer", "final"])
def test_spill_net_rtl(check):
    """The spilled program is a legal static program: core_prog_tb +static (physical monitors,
    no wait cycle) PASSes with cycles = the estimate, every spilled code checked where written."""
    g, x = spill_net()
    prog = backend.compile_graph(g, x, T.reference(g, x), HwConfig(xmem_act_words=128), check=check)
    res = T.run_rtl("spill_net", prog, T.SCRATCH / "rtl" / ("spill_net_%s" % check))
    assert res["pass"], "\n".join(l for l in res["log"].splitlines() if "MISMATCH" in l or "ERROR" in l)[:2000]
    assert res["cycles"] == prog.stats["est_cycles"]


# ----------------------------------------------------------------------------- VGG16-sq itself
def test_vgg16_sq_is_registered(monkeypatch, tmp_path):
    from compiler import models
    sp = models.spec("vgg16_sq")
    assert sp.input_shape == (3, 32, 32) and sp.prep == "norm" and "vgg16_sq" not in models.REGISTRY
    monkeypatch.setenv(models.VGG_CKPT_ENV, str(tmp_path / "missing.pt"))
    with pytest.raises(FileNotFoundError, match="W284_VGG_CKPT"):
        models.load("vgg16_sq")
    bad = tmp_path / "other.pt"
    bad.write_bytes(b"not the checkpoint")
    with pytest.raises(ValueError, match="not the VGG16-sq checkpoint"):
        models.load("vgg16_sq", bad)


def _vgg_ckpt():
    p = os.environ.get("W284_VGG_CKPT")
    return p if p and Path(p).is_file() else None


@pytest.mark.skipif(_vgg_ckpt() is None or not HAVE_CIFAR, reason="needs $W284_VGG_CKPT and CIFAR-10")
def test_vgg16_sq_compiles():
    """The whole trained network compiles (about a minute): spill where maps do not fit, the
    per-layer marginals sum to the total, and the cycle count is the one docs/vgg16_full.md reports."""
    r = run.compile_model("vgg16_sq", 0, "final")
    st = r["prog"].stats
    spilled = [ls["name"] for ls in st["layers"] if ls["spill_in"] or ls["spill_out"]]
    assert spilled == ["features.0", "features.3", "features.7", "features.10", "features.14", "features.17",
                       "features.20", "features.24", "features.29", "features.33", "features.36", "features.39"]
    assert st["est_head"] + sum(ls["est_marginal"] for ls in st["layers"]) + st["est_end"] + cycles.TAIL == st["est_cycles"]
    assert st["est_cycles"] == 11_282_504
    assert st["xmem_act_high"] <= 0x400 and st["pmem_high"] <= 2048


@rtl
def test_spill_net_pool_fuse_rtl(monkeypatch):
    """PR #30's fused requant + max-pool (default off) on spilled layers: tiles and the host window."""
    monkeypatch.setattr(backend, "SFU_POOL_FUSE", True)
    g, x = spill_net()
    prog = backend.compile_graph(g, x, T.reference(g, x), HwConfig(xmem_act_words=128), check="layer")
    assert prog.stats["rq_pool_windows"] > 0 and prog.stats["layers"][0]["spill_out"]
    res = T.run_rtl("spill_net_fuse", prog, T.SCRATCH / "rtl" / "spill_net_fuse")
    assert res["pass"], "\n".join(l for l in res["log"].splitlines() if "MISMATCH" in l or "ERROR" in l)[:2000]
    assert res["cycles"] == prog.stats["est_cycles"]
