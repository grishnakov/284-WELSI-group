import io
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from qvgg.models import QVGG, build_model, make_model_cfg
from qvgg.quant import (LSQQuantizer, QConv2d, QLinear, assert_all_4bit, quant_modules,
                        set_quant_enabled)
from qvgg.recover_psum import per_kij_psums, psum_check


# ---------------------------------------------------------------- quantizer grid / range
@pytest.mark.parametrize("signed,qn,qp", [(False, 0, 15), (True, -8, 7)])
def test_quantizer_grid_and_range(signed, qn, qp):
    q = LSQQuantizer(4, signed=signed, kind="act")
    assert (q.qn, q.qp) == (qn, qp)
    with torch.no_grad():
        q.step.fill_(0.137)
    x = torch.randn(4, 8, 5, 5) * 2
    y = q(x)
    k = y / 0.137
    assert torch.allclose(k, k.round(), atol=1e-4), "outputs not on the step grid"
    assert k.round().min() >= qn and k.round().max() <= qp
    # values reach both ends of the range and match clamp(round(x/s))
    assert k.round().min() == qn and k.round().max() == qp
    ref = torch.clamp(torch.round(x / 0.137), qn, qp) * 0.137
    assert torch.allclose(y, ref, atol=1e-6)
    xi, s = q.quantize_int(x)
    assert xi.dtype == torch.int32 and s.dim() == 0
    assert torch.equal(xi.float() * s, y)
    assert torch.equal(q(x), x * 0 + y)  # deterministic, input untouched below
    x0 = x.clone()
    q(x)
    assert torch.equal(x, x0), "quantizer modified its input in place"


def test_per_channel_weight_grid():
    q = LSQQuantizer(4, signed=True, kind="weight", per_channel=True, num_channels=6)
    w = torch.randn(6, 4, 3, 3)
    with torch.no_grad():
        q.step.copy_(torch.linspace(0.05, 0.3, 6))
    y = q(w)
    for c in range(6):
        k = y[c] / q.step[c]
        assert torch.allclose(k, k.round(), atol=1e-4)
        assert k.round().min() >= -8 and k.round().max() <= 7
    wi, s = q.quantize_int(w)
    assert s.shape == (6,)
    assert torch.equal(wi.float() * s.view(-1, 1, 1, 1), y)


def test_disabled_quantizer_is_identity():
    q = LSQQuantizer(4)
    q.enabled = False
    x = torch.randn(3, 3)
    assert q(x) is x


# ---------------------------------------------------------------- LSQ gradients
def test_lsq_gradients_flow():
    torch.manual_seed(0)
    conv = QConv2d(4, 6, 3, padding=1, w_per_channel=True)
    with torch.no_grad():
        conv.weight_quant.step.fill_(0.05)
        conv.input_quant.step.fill_(0.1)
    x = torch.relu(torch.randn(2, 4, 8, 8)).requires_grad_(True)
    conv(x).square().sum().backward()
    for name, g in [("weight", conv.weight.grad), ("input", x.grad),
                    ("w_step", conv.weight_quant.step.grad), ("a_step", conv.input_quant.step.grad)]:
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name
    assert conv.weight_quant.step.grad.shape == (6,)


def test_lsq_step_gradient_matches_paper():
    """d v_hat / d s = (-v/s + round(v/s)) inside the range, Qn / Qp outside, times g."""
    q = LSQQuantizer(4, signed=False, kind="act")
    s0 = 0.2
    with torch.no_grad():
        q.step.fill_(s0)
    # spans below 0 and above 15*s; offset keeps points off the exact clip boundaries
    x = (torch.linspace(-1, 4, 101) + 0.0123).view(1, -1)
    x.requires_grad_(True)
    q(x).sum().backward()
    v = x.detach() / s0
    inside = (v >= 0) & (v <= 15)
    dv = torch.where(inside, -v + torch.round(v), torch.where(v < 0, torch.tensor(0.0),
                                                               torch.tensor(15.0)))
    g = 1.0 / math.sqrt(x[0].numel() * 15)
    assert torch.allclose(q.step.grad, dv.sum().view(1) * g, rtol=1e-4, atol=1e-6)
    # STE for the input: 1 inside the clip range, 0 outside
    assert torch.equal(x.grad, inside.float())


# ---------------------------------------------------------------- integer views
def test_integer_view_equivalence_every_layer(student, calib_batches):
    inputs = {}
    hooks = [m.register_forward_pre_hook(lambda m, a, n=n: inputs.__setitem__(n, a[0].detach().clone()))
             for n, m in quant_modules(student)]
    with torch.no_grad():
        student(calib_batches[0])
    for h in hooks:
        h.remove()
    assert len(inputs) == 14
    for name, m in quant_modules(student):
        x = inputs[name]
        with torch.no_grad():
            ref = m(x).double()
            xi, sx = m.input_int(x)
            wi, sw = m.weight_int()
            assert xi.dtype == torch.int32 and wi.dtype == torch.int32
            assert wi.min() >= -8 and wi.max() <= 7
            assert xi.min() >= m.input_quant.qn and xi.max() <= m.input_quant.qp
            if isinstance(m, QConv2d):
                acc = F.conv2d(xi.double(), wi.double(), padding=m.padding)
                scale = (sx.double() * sw.double()).reshape(1, -1, 1, 1) if sw.dim() else sx.double() * sw.double()
                out = acc * scale
            else:
                acc = F.linear(xi.double(), wi.double())
                out = acc * (sx.double() * sw.double()).reshape(1, -1) + m.bias.double()
            # fake-quant (v_hat) formulation must agree too
            vhat = (m._conv_forward(m.input_quant(x), m.weight_quant(m.weight), None)
                    if isinstance(m, QConv2d) else
                    F.linear(m.input_quant(x), m.weight_quant(m.weight), m.bias)).double()
        tol = 1e-5 * ref.abs().max().item() + 1e-6
        assert (out - ref).abs().max().item() < tol, name
        assert (vhat - ref).abs().max().item() < tol, name
        per_ch = m.weight_quant.per_channel
        assert per_ch == (name != "features.27"), name


def test_first_conv_signed_input(student):
    first = student.features[0]
    assert (first.input_quant.qn, first.input_quant.qp) == (-8, 7)
    for name, m in quant_modules(student):
        if m is not first:
            assert (m.input_quant.qn, m.input_quant.qp) == (0, 15), name


# ---------------------------------------------------------------- assert_all_4bit
def test_assert_all_4bit_passes(student):
    assert assert_all_4bit(student) == 14


def test_assert_all_4bit_fails_on_unquantized():
    plain = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), nn.Flatten(), nn.Linear(8, 10))
    with pytest.raises(AssertionError):
        assert_all_4bit(plain)
    m = build_model(make_model_cfg("vgg16_sq"), quant=True)
    m.classifier = nn.Linear(512, 10)  # one unquantized layer
    with pytest.raises(AssertionError):
        assert_all_4bit(m)


def test_assert_all_4bit_fails_when_disabled_or_wrong_bits():
    m = build_model(make_model_cfg("vgg16_sq"), quant=False)
    with pytest.raises(AssertionError):
        assert_all_4bit(m)
    m = build_model(make_model_cfg("vgg16_sq"), quant=True)
    m.features[3].input_quant.enabled = False
    with pytest.raises(AssertionError):
        assert_all_4bit(m)
    m = build_model(make_model_cfg("vgg16_sq"), quant=True)
    m.features[3].weight_quant = LSQQuantizer(8, signed=True, kind="weight")
    with pytest.raises(AssertionError):
        assert_all_4bit(m)


# ---------------------------------------------------------------- architecture
def test_layer_indices():
    m = build_model(make_model_cfg("vgg16_sq"), quant=True)
    f = m.features
    assert isinstance(f[24], QConv2d) and (f[24].in_channels, f[24].out_channels) == (256, 8)
    assert isinstance(f[25], nn.BatchNorm2d) and f[25].num_features == 8
    assert isinstance(f[26], nn.ReLU)
    assert isinstance(f[27], QConv2d) and (f[27].in_channels, f[27].out_channels) == (8, 8)
    assert f[27].kernel_size == (3, 3) and f[27].padding == (1, 1) and f[27].bias is None
    assert f[27].squeezed and not f[27].weight_quant.per_channel
    assert isinstance(f[28], nn.ReLU)
    assert isinstance(f[29], QConv2d) and (f[29].in_channels, f[29].out_channels) == (8, 512)
    assert m.squeezed_indices == [27]
    # no BN directly after the squeezed conv; 13 convs + 1 FC; 4x4 map at features[27]
    assert sum(isinstance(x, QConv2d) for x in f) == 13 and isinstance(m.classifier, QLinear)
    assert all(c.bias is None for c in f if isinstance(c, QConv2d))
    seen = {}
    h = f[27].register_forward_pre_hook(lambda mod, a: seen.__setitem__("s", a[0].shape))
    m.eval()
    with torch.no_grad():
        set_quant_enabled(m, False)
        assert m(torch.randn(2, 3, 32, 32)).shape == (2, 10)
    h.remove()
    assert seen["s"] == (2, 8, 4, 4)


def test_unsqueezed_config_builds():
    m = build_model(make_model_cfg("vgg16"), quant=True)
    assert m.squeezed_indices == []
    assert sum(isinstance(x, QConv2d) for x in m.features) == 13
    assert_all_4bit(m, require_calibrated=False)


# ---------------------------------------------------------------- psum_recovered
def test_psum_recovered(student, calib_batches):
    r = psum_check(student, calib_batches[1])
    assert r["mean_abs_err"] < 1e-5
    assert r["max_abs_err"] < 1e-4
    assert r["x_int"].min() >= 0 and r["x_int"].max() <= 15
    assert r["w_int"].min() >= -8 and r["w_int"].max() <= 7
    assert r["max_abs_psum_int"] < 2 ** 15
    assert r["sq_in_zero_frac"] < 0.95, "squeezed-layer input is (almost) all zero; test is vacuous"
    # hook captured the float input, not the quantized one
    assert r["sq_in_on_grid_frac"] < 1.0


def test_per_kij_psums_accumulate():
    import numpy as np
    rng = np.random.default_rng(0)
    x = rng.integers(0, 16, (8, 4, 4))
    w = rng.integers(-8, 8, (8, 8, 3, 3))
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    kij = per_kij_psums(xp, w)
    assert kij.shape == (9, 8, 6, 6)
    acc = sum(kij[a * 3 + b][:, a:a + 4, b:b + 4] for a in range(3) for b in range(3))
    ref = F.conv2d(torch.tensor(x).double()[None], torch.tensor(w).double(), padding=1)[0]
    assert np.array_equal(acc, ref.numpy().astype(np.int64))


# ---------------------------------------------------------------- state dict
def test_state_dict_round_trip(student, calib_batches):
    buf = io.BytesIO()
    torch.save(student.state_dict(), buf)
    buf.seek(0)
    m2 = build_model(make_model_cfg("vgg16_sq"), quant=True)
    m2.load_state_dict(torch.load(buf))
    m2.eval()
    x = calib_batches[2]
    with torch.no_grad():
        assert torch.equal(student(x), m2(x))
    for (n1, a), (n2, b) in zip(quant_modules(student), quant_modules(m2)):
        assert torch.equal(a.weight_quant.step, b.weight_quant.step)
        assert torch.equal(a.input_quant.step, b.input_quant.step)
        assert bool(b.input_quant.initialized)


def test_fp_to_qat_transfer_is_load_state_dict():
    fp = build_model(make_model_cfg("vgg16_sq"), quant=False)
    q = build_model(make_model_cfg("vgg16_sq"), quant=True)
    q.load_state_dict(fp.state_dict())  # strict
    set_quant_enabled(q, False)
    fp.eval(), q.eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        assert torch.equal(fp(x), q(x))
