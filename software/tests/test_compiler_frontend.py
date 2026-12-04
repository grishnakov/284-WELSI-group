"""Compiler frontend + integer reference (software/compiler/frontend.py, reference.py, models.py)."""
import hashlib
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from compiler import frontend, models, reference
from compiler.ir import Conv, HwConfig, Linear, Requant
from qvgg.calibrate import calibrate_model
from qvgg.data import DATA_ROOT, Normalizer
from qvgg.quant import QConv2d, QLinear, set_quant_enabled
from qvgg.requant import IntegerVGG, requant_code
from qvgg.utils import exact_fp64

VGG_CKPT = Path("/home/user/Documents/dev/school/284/final_project/model/final/vgg16_sq_4b.pt")
VGG_SHA_PREFIX = "62c5f52d"
HAVE_CIFAR = (DATA_ROOT / "cifar-10-batches-py").is_dir()


def _cifar_test(n):
    from qvgg.data import load_cifar10
    x, y = load_cifar10(False)
    return torch.from_numpy(x[:n]).permute(0, 3, 1, 2).contiguous(), y[:n]


# ----------------------------------------------------------------------------- requant
def _ref_code(acc, M, B, S):
    rq = Requant(M=np.array([M]), B=np.array([B]), S=np.array([S]))
    return int(reference.requant(np.array([[acc]], dtype=np.int64), rq)[0, 0])


def test_requant_edge_cases_match_requant_code():
    cases = []
    for s in (1, 2, 5, 12, 18, 30):                       # exact ties both ways -> even
        for half_units in (1, 3, 5, 7, 29, 31, -1, -3, -5):
            v = half_units << (s - 1)
            cases += [(v, 1, 0, s), (v - 1, 1, 1, s), (v + 1, 1, 0, s), (v - 1, 1, 0, s)]
    cases += [(-1000, 300, 0, 10), (1000, -300, 0, 10), (-1000, -300, 0, 10),   # signs
              (5, 1, -(3 << 8), 8), (16 << 10, 1, 0, 10), (31, 1, 0, 1),        # clamp
              (7, 1, 0, 0), (-3, -2, 20, 0), (3, 2, 1, 0), (16, 1, 0, 0)]       # shift 0
    a_lo, a_hi, m_lo, m_hi, b_lo, b_hi = -(1 << 23), (1 << 23) - 1, -(1 << 15), (1 << 15) - 1, -(1 << 31), (1 << 31) - 1
    for a in (a_lo, a_hi, -1, 0, 1):                     # extremes, shifts up to 63
        for mm in (m_lo, m_hi):
            for bb in (b_lo, b_hi, 0):
                for s in (0, 1, 24, 40, 62, 63):
                    cases.append((a, mm, bb, s))
    rng = random.Random(0)
    for _ in range(3000):
        s = rng.randint(1, 30)
        cases.append((rng.randint(-60, 60), rng.randint(1, m_hi), rng.randint(-(17 << s), 17 << s), s))
        cases.append((rng.randint(a_lo, a_hi), rng.randint(m_lo, m_hi), rng.randint(b_lo, b_hi), rng.randint(0, 63)))
    acc, M, B, S = (np.array(c, dtype=np.int64) for c in zip(*cases))
    got = reference.round_half_even_shift(acc * M + B, S).clip(0, 15)
    want = np.array([requant_code(*map(int, c)) for c in cases])
    assert np.array_equal(got, want)
    for c in cases[:200]:
        assert _ref_code(*c) == requant_code(*c)


def test_requant_one_shift_per_tile():
    rq = Requant(M=np.full(12, 3), B=np.zeros(12, dtype=np.int64), S=np.array([2, 4]))
    acc = np.full((1, 12, 1, 1), 16, dtype=np.int64)          # 48 >> 2 = 12 ; 48 >> 4 = 3
    out = reference.requant(acc, rq)[0, :, 0, 0]
    assert out.tolist() == [12] * 8 + [3] * 4
    with pytest.raises(ValueError):
        reference.requant(acc, Requant(M=rq.M, B=rq.B, S=np.array([2])))


# ----------------------------------------------------------------------------- primitives
@pytest.mark.parametrize("k,stride,pad,hw", [(3, 1, 1, 7), (3, 1, 0, 6), (1, 1, 0, 5), (3, 2, 1, 9), (5, 1, 2, 6)])
def test_conv_acc_matches_torch(k, stride, pad, hw):
    g = torch.Generator().manual_seed(k * 100 + hw)
    x = torch.randint(-8, 16, (2, 5, hw, hw), generator=g)
    w = torch.randint(-8, 8, (11, 5, k, k), generator=g)
    want = F.conv2d(x.double(), w.double(), stride=stride, padding=pad).long().numpy()
    got = reference.conv_acc(x.numpy(), w.numpy(), stride, pad)
    assert got.dtype == np.int64 and np.array_equal(got, want)


@pytest.mark.parametrize("hw", [4, 5, 7])
def test_maxpool_matches_torch(hw):
    x = torch.randint(0, 16, (2, 3, hw, hw), generator=torch.Generator().manual_seed(hw))
    assert np.array_equal(reference.maxpool2(x.numpy()), F.max_pool2d(x.double(), 2, 2).long().numpy())


def test_psum_overflow_is_reported():
    m = _calibrated("lenet16")
    g = frontend.from_torch(m, (3, 16, 16), "lenet16")
    x = np.full((3, 16, 16), 7, dtype=np.int64)
    with pytest.raises(OverflowError):
        reference.run(g, x, psum_bw=8)
    with pytest.raises(ValueError):
        reference.run(g, x + 1)                                 # 8 is not a signed code


# ----------------------------------------------------------------------------- VGG
@pytest.fixture(scope="module")
def vgg():
    if not VGG_CKPT.is_file():
        pytest.skip(f"{VGG_CKPT} missing")
    h = hashlib.sha256(VGG_CKPT.read_bytes()).hexdigest()
    assert h.startswith(VGG_SHA_PREFIX), h
    from qvgg.models import load_model_from_ckpt
    m, _ = load_model_from_ckpt(str(VGG_CKPT))
    return m.double().eval()


def test_vgg_matches_integer_vgg(vgg):
    iv = IntegerVGG(vgg)                                  # 16/32/6 bits, the HwConfig defaults
    g = frontend.from_torch(vgg, (3, 32, 32), "vgg16_sq")
    convs = [op for op in g.ops if isinstance(op, Conv)]
    assert len(convs) == len(iv.stages) and isinstance(g.ops[-1], Linear) and len(g.ops) == len(convs) + 1
    assert g.input.signed
    for op, st in zip(convs, iv.stages):
        assert op.name == st["name"].replace("[", ".").rstrip("]")
        assert np.array_equal(op.w, st["w"].numpy().astype(np.int64))
        assert np.array_equal(op.requant.M, st["M"].numpy()) and np.array_equal(op.requant.B, st["B"].numpy())
        assert np.array_equal(np.repeat(op.requant.S, 8)[:st["S"].numel()], st["S"].numpy())
        assert (op.pool is not None) == st["pool"] and op.padding == 1 and op.stride == 1
    if HAVE_CIFAR:
        xb, _ = _cifar_test(6)
        x = Normalizer("cpu")(xb, dtype=torch.float64)
    else:
        x = torch.randn(6, 3, 32, 32, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    codes = frontend.input_codes(vgg, x)
    assert np.array_equal(codes, iv.input_codes(x).numpy().astype(np.int64))
    rec = []
    with exact_fp64():
        want_logits = iv.forward(x, record=rec).numpy()
    out = reference.run(g, codes, psum_bw=24)
    for op, r in zip(convs, rec):
        assert np.array_equal(out[op.out], r.numpy().astype(np.int64)), op.name
    got_logits = reference.logits(g, out)
    assert np.array_equal(got_logits, want_logits)                # bit-identical float64 logits
    with exact_fp64():
        torch_pred = vgg(x).argmax(1).numpy()
    assert (got_logits.argmax(1) == torch_pred).mean() >= 5 / 6


# ----------------------------------------------------------------------------- example models
def _calibrated(name, seed=0):
    """Untrained example model with realistic BN statistics and calibrated steps (random data)."""
    torch.manual_seed(seed)
    m = models.build(name, quant=False)
    shape = models.spec(name).input_shape
    g = torch.Generator().manual_seed(seed)
    batches = [torch.randn(32, *shape, generator=g) for _ in range(4)]
    if models.spec(name).prep == "unit_half":
        batches = [b.abs().clamp(0, 1) for b in batches]
    m.train()
    with torch.no_grad():
        for b in batches:
            m(b)
    m.eval()
    calibrate_model(m, batches, n_batches=len(batches), device=torch.device("cpu"), log=lambda *a: None)
    return set_quant_enabled(m, True).eval()


@pytest.mark.parametrize("name", list(models.REGISTRY))
def test_example_lowering_and_stage_codes(name):
    """Each stage, fed the torch model's own input codes (the pre-hook view, float64 model),
    reproduces the torch model's next-layer input codes up to the rare rounding-boundary
    differences of the 16-bit M (isolated per layer, as qvgg.requant measures it); the chained
    integer pipeline predicts like the torch model."""
    m = _calibrated(name).double()
    sp = models.spec(name)
    g = frontend.from_torch(m, sp.input_shape, name)
    assert g.input.signed == (sp.prep != "unit_half")
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(64, *sp.input_shape, generator=gen, dtype=torch.float64)
    if sp.prep == "unit_half":
        x = x.abs().clamp(0, 1)
    seen = []
    qmods = [mod for _, mod in frontend.module_sequence(m) if isinstance(mod, (QConv2d, QLinear))]
    hooks = [mod.register_forward_pre_hook(lambda mod, inp: seen.append(mod.input_int(inp[0])[0]))
             for mod in qmods]
    with torch.no_grad(), exact_fp64():
        torch_logits = m(x).numpy()
    for h in hooks:
        h.remove()
    assert len(seen) == len(g.ops)
    out = reference.run(g, frontend.input_codes(m, x), psum_bw=24)
    assert np.array_equal(out["input"].reshape(seen[0].shape), seen[0].numpy())
    for op, inp, want in zip(g.ops[:-1], seen[:-1], seen[1:]):
        shape_in = (inp.shape[0],) + tuple(g.tensor(op.inp).shape)
        got = reference.run_op(op, inp.numpy().reshape(shape_in), psum_bw=24)["out"]
        want = want.numpy().reshape(got.shape)
        assert (got == want).mean() >= 0.995, (op.name, (got == want).mean())
        assert np.abs(got - want).max() <= 1
    lg = reference.logits(g, out)
    assert lg.shape == torch_logits.shape
    assert (lg.argmax(1) == torch_logits.argmax(1)).mean() >= 0.9


def test_example_graph_structure():
    g = frontend.from_torch(_calibrated("lenet16"), (3, 16, 16), "lenet16")
    assert [type(op).__name__ for op in g.ops] == ["Conv", "Conv", "Conv", "Linear"]
    assert [g.tensor(op.out).shape for op in g.ops] == [(16, 8, 8), (16, 4, 4), (32, 2, 2), (10, 1, 1)]
    assert all(op.pool is not None for op in g.ops[:3])
    for op in g.ops[:3]:
        co = op.w.shape[0]
        assert op.requant.M.shape == (co,) and op.requant.S.shape == (-(-co // 8),)
        assert np.abs(op.requant.M).max() < 2 ** 15 and np.abs(op.requant.B).max() < 2 ** 31
        assert 0 <= op.requant.S.min() and op.requant.S.max() < 64
        assert op.w.dtype == np.int64 and op.w.min() >= -8 and op.w.max() <= 7
    last = g.ops[-1]
    assert last.requant is None and last.scale.shape == (10,) and last.bias.shape == (10,)

    g = frontend.from_torch(_calibrated("mlp"), (3, 16, 16), "mlp")
    assert [type(op).__name__ for op in g.ops] == ["Linear"] * 3 and g.ops[0].inp == "input"
    assert g.ops[0].w.shape == (64, 768) and g.ops[0].requant is not None and g.ops[1].requant is not None

    g = frontend.from_torch(_calibrated("bottleneck"), (3, 16, 16), "bottleneck")
    assert not g.input.signed
    assert [(op.w.shape[2], op.padding) for op in g.ops[:-1]] == [(3, 1), (1, 0), (3, 1), (1, 0), (3, 0)]
    assert g.tensor(g.ops[-2].out).shape == (32, 2, 2)
    rows = frontend.array_passes(g)
    assert rows[0]["passes"] == 4 * 1 * 2 * 9                  # 256 pixels = 4 tiles; ci 3 -> 1, co 16 -> 2


@pytest.mark.parametrize("name", list(models.REGISTRY))
def test_trained_example_round_trip(name):
    """Trained checkpoint: integer pipeline (reference.run + host logits) vs the torch model."""
    if not models.ckpt_path(name).is_file():
        pytest.skip(f"{models.ckpt_path(name)} missing (run compiler.train_examples)")
    if not HAVE_CIFAR:
        pytest.skip("CIFAR-10 missing")
    m = models.load(name)
    sp = models.spec(name)
    info = models.checkpoint_info(name)
    g = frontend.from_torch(m, sp.input_shape, name)
    xb, y = _cifar_test(500)
    x = models.prepare(sp, xb)
    with torch.no_grad():
        torch_pred = m(x).argmax(1).numpy()
    int_pred = reference.logits(g, reference.run(g, frontend.input_codes(m, x), psum_bw=24)).argmax(1)
    assert (int_pred == torch_pred).mean() >= 0.97
    assert info["agree"] >= 97.0
    assert abs(100.0 * (int_pred == y).mean() - info["int_acc"]) < 6.0     # 500-image sample
    assert sum(r["passes"] for r in frontend.array_passes(g)) == info["passes"]


# ----------------------------------------------------------------------------- rejections
def _seq(*layers):
    return nn.Sequential(*layers)


@pytest.mark.parametrize("make,match", [
    (lambda: _seq(QConv2d(3, 8, 3, padding=1, a_signed=True), nn.AvgPool2d(2), nn.Flatten(), QLinear(128, 10)),
     "unsupported module AvgPool2d"),
    (lambda: _seq(nn.Conv2d(3, 8, 3, padding=1), nn.Flatten(), QLinear(512, 10)), "float compute layer"),
    (lambda: _seq(QConv2d(3, 8, 3, padding=1, a_signed=True), nn.MaxPool2d(2), nn.BatchNorm2d(8),
                  nn.Flatten(), QLinear(128, 10)), "batch norm must come right after"),
    (lambda: _seq(nn.Flatten(), QLinear(192, 8, a_signed=True), nn.ReLU(), QConv2d(8, 8, 1)), "QConv2d after Flatten|must end"),
    (lambda: _seq(QConv2d(3, 8, 3, padding=1, a_signed=True), nn.ReLU()), "must end with a QLinear"),
    (lambda: _seq(QConv2d(3, 8, 3, padding=1, a_signed=True), nn.ReLU(), QLinear(512, 10)), "needs nn.Flatten"),
    (lambda: _seq(QConv2d(3, 8, 3, padding=1, a_signed=True), nn.MaxPool2d(3), nn.Flatten(), QLinear(72, 10)),
     "MaxPool2d\\(2, 2\\)"),
    (lambda: _seq(QConv2d(3, 8, 3, padding=1, a_signed=True), nn.Flatten(), QLinear(512, 10), nn.ReLU()),
     "must end with a QLinear"),
], ids=["avgpool", "float_conv", "bn_after_pool", "conv_after_flatten", "no_linear", "no_flatten",
        "pool3", "relu_on_logits"])
def test_rejects_unsupported(make, match):
    m = make()
    for q in m.modules():
        if hasattr(q, "initialized"):
            q.initialized.fill_(True)
    m.eval()
    with pytest.raises(NotImplementedError, match=match):
        frontend.from_torch(m, (3, 8, 8), "bad")


def test_rejects_training_mode_uncalibrated_and_signed_hidden():
    m = models.build("lenet16")
    with pytest.raises(ValueError, match="eval"):
        frontend.from_torch(m.train(), (3, 16, 16), "x")
    with pytest.raises(ValueError, match="not calibrated"):
        frontend.from_torch(m.eval(), (3, 16, 16), "x")
    m = _calibrated("lenet16")
    m[4].input_quant.signed, m[4].input_quant.qn, m[4].input_quant.qp = True, -8, 7
    with pytest.raises(ValueError, match="only the first layer"):
        frontend.from_torch(m, (3, 16, 16), "x")
    m = _calibrated("lenet16")
    with torch.no_grad():
        m[1].bias.fill_(1e12)                                      # B cannot fit 32 bits at any S
    with pytest.raises(ValueError, match="does not fit"):
        frontend.from_torch(m, (3, 16, 16), "x")
    with pytest.raises(ValueError, match="psum_bw"):
        frontend.from_torch(_calibrated("lenet16"), (3, 16, 16), "x", HwConfig(psum_bw=8))
    with pytest.raises(NotImplementedError, match="QVGG"):
        frontend.from_torch(nn.Module().eval(), (3, 16, 16), "x")
