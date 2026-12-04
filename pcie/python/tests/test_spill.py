"""Host spill (docs/vgg16_full.md) through welsi: a small network compiled with the activation
region cut so that its maps do not fit (spill out of the first layer, spill in and out of the
second, a spilled-in third layer), played on the Verilated device job by job: each job's
host-loaded words are filled from the codes the device wrote in the previous jobs (CAP_XD).

    spilled_model(check, variant)   the CompiledModel (variant "ring": a 32-channel layer whose
                                    weights stream through the weight ring and whose input is
                                    loaded one batch of channel groups at a time)
"""
import math

import numpy as np
import pytest

from conftest import hw  # noqa: F401  (welsi on the path)
from welsi._compiler import modules

VARIANTS = {
    # name: (input shape, (output channels, pool) per conv, HwConfig overrides)
    "small": ((3, 12, 12), ((16, True), (16, False), (8, True)), dict(xmem_act_words=128)),
    "ring": ((3, 12, 12), ((16, True), (32, False), (32, True)), dict(xmem_act_words=128, pmem_words=512)),
}


def _calib(acc):
    """Requant constants that spread acc [Co, ...] over the codes (as software/tests does)."""
    ir = modules().ir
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
    return ir.Requant(M=M, B=B, S=np.array(S, dtype=np.int64))


def spill_graph(variant="small", seed=0):
    """(graph, input codes, HwConfig) of a signed-input CNN: convs 3x3 + requant (+ 2x2 pool), FC."""
    md = modules()
    ir, be = md.ir, md.backend
    shape, spec, over = VARIANTS[variant]
    rng = np.random.default_rng(seed)
    x = rng.integers(-8, 8, size=shape).astype(np.int64)
    inp = ir.Tensor("x", shape, True)
    g = ir.Graph("spill_" + variant, inp, [], {"x": inp})
    cur, val = "x", x
    for i, (co, pool) in enumerate(spec):
        w = rng.integers(-8, 8, size=(co, val.shape[0], 3, 3)).astype(np.int64)
        acc = be.conv_acc(val, w, 1, 1)
        rq = _calib(acc)
        op = ir.Conv("conv%d" % i, cur, "t%d" % i, w, 1, 1, rq, ir.MaxPool() if pool else None)
        out = be.requant_codes(acc, rq)
        if pool:
            out = be.maxpool_codes(out, 2, 2)
        g.ops.append(op)
        g.tensors[op.out] = ir.Tensor(op.out, out.shape)
        cur, val = op.out, out
    w = rng.integers(-8, 8, size=(10, val.size)).astype(np.int64)
    op = ir.Linear("fc", cur, "logits", w, scale=np.full(10, 0.01), bias=np.zeros(10))
    g.ops.append(op)
    g.tensors["logits"] = ir.Tensor("logits", (10, 1, 1))
    return g, x, ir.HwConfig(**over)


def spilled_model(check="layer", variant="small"):
    from welsi.runtime import CompiledModel
    g, _x, hwc = spill_graph(variant)
    return CompiledModel(None, g.input.shape, check=check, graph=g, hw_config=hwc)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_compiles_with_spill(variant):
    cm = spilled_model("layer", variant)
    layers = cm.build.stats["layers"]
    assert layers[0]["spill_out"] and layers[1]["spill_in"] and layers[2]["spill_in"]
    assert cm.spilled and len(cm.segments) >= 3          # one job per spilled-in layer at least
    if variant == "ring":       # conv2: 4 input groups loaded one per batch, weights through the ring
        assert layers[2]["mode"] == "ws" and layers[2]["groups_per_load"] == 1 and layers[2]["batches"] == 4
    # every host-loaded word comes after the capture of the codes it carries
    assert all(a < b for a, b in cm.segments)


@pytest.mark.parametrize("check", ["layer", "final", "none"])
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_device_end_to_end(sim, check, variant):
    cm = spilled_model(check, variant)
    g, x, _ = spill_graph(variant)
    ref = modules().reference
    want = ref.logits(g, ref.run(g, x, psum_bw=24))
    out = cm.forward_codes(x)
    st = cm.last_stats
    assert np.array_equal(out.numpy(), want)                      # bit-identical logits
    assert st["mismatches"] == [] and st["per_image"][0]["jobs"] == len(cm.segments)
    assert st["cycles"][0] == len(cm.build.enc.cmds) == cm.build.stats["est_cycles"] - 2
    if check != "none":
        assert st["checked"] == cm.build.enc.n_results


class _Tamper:
    """Passes jobs to the device and flips the top bit of each code of one code capture of the first job."""

    def __init__(self, dev, index):
        self.dev, self.index, self.jobs = dev, index, 0

    def info(self):
        return self.dev.info()

    def run(self, cmds):
        res, st = self.dev.run(cmds)
        if self.jobs == 0:
            res = res.copy()
            res["data"][self.index][:4] ^= 0x88           # the top bit of all 8 codes of a word
        self.jobs += 1
        return res, st


def test_next_layer_loads_what_the_device_wrote(sim):
    """The host loads the next layer's input from the captures, not from the reference: a flipped
    code capture in the first job changes what later jobs compute."""
    cm = spilled_model("final")
    g, x, _ = spill_graph()
    enc = cm.build.enc
    first = cm.segments[0][1]
    xd = [i for i in cm.xd_caps.tolist() if enc.cap_line[i] < first]
    # a code word of conv0's (pooled) output, which conv1 loads
    pick = next(i for i in xd if cm.cap_tags[i][1] > 0 and cm.trace.slot_of(int(cm.cap_tags[i][1])).key == "t0")
    res, st, jobs = cm.run_codes(_Tamper(sim, pick), x)
    _checked, mism = cm.compare(res, x)
    lines = {m["line"] for m in mism if "line" in m}
    assert jobs == len(cm.segments) and any(line >= first for line in lines)
