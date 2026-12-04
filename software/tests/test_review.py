"""Regression tests from the independent code review (4-bit compliance, exact eval, psum check)."""
import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from qvgg.evaluate import evaluate_exact
from qvgg.models import build_model, make_model_cfg, pick_state
from qvgg.quant import LSQQuantizer, QConv2d, all_initialized, assert_all_4bit, quant_modules
from qvgg.recover_psum import psum_check
from qvgg.train import parse_args
from qvgg.utils import exact_fp64


def _reject(m, match):
    with pytest.raises(AssertionError, match=match):
        assert_all_4bit(m)


# ---------------------------------------------------------------- assert_all_4bit cannot be fooled
def test_fool_signed_input_on_post_relu_layer(student):
    m = copy.deepcopy(student)
    q = LSQQuantizer(4, signed=True, kind="act")
    q.step.data.copy_(m.features[3].input_quant.step.data)
    q.initialized.fill_(True)
    m.features[3].input_quant = q
    _reject(m, "unsigned")


def test_fool_unsigned_input_on_first_layer(student):
    m = copy.deepcopy(student)
    q = LSQQuantizer(4, signed=False, kind="act")
    q.initialized.fill_(True)
    m.features[0].input_quant = q
    _reject(m, "signed")


def test_fool_uncalibrated_model():
    m = build_model(make_model_cfg("vgg16_sq"), quant=True)
    assert not all_initialized(m)
    _reject(m, "not calibrated")
    assert assert_all_4bit(m, require_calibrated=False) == 14


@pytest.mark.parametrize("make", [
    lambda m: m.features.__setitem__(1, nn.Sequential(m.features[1], nn.Conv1d(1, 1, 1))),
    lambda m: setattr(m, "extra", nn.ConvTranspose2d(8, 8, 3)),
    lambda m: setattr(m, "extra", nn.Bilinear(4, 4, 4)),
    lambda m: setattr(m, "extra", nn.Conv3d(1, 1, 1)),
    lambda m: setattr(m, "extra", nn.Linear(4, 4)),
], ids=["Conv1d", "ConvTranspose2d", "Bilinear", "Conv3d", "Linear"])
def test_fool_extra_float_layers(student, make):
    m = copy.deepcopy(student)
    make(m)
    _reject(m, "float compute layer")


def test_fool_squeezed_per_channel(student):
    m = copy.deepcopy(student)
    q = LSQQuantizer(4, signed=True, kind="weight", per_channel=True, num_channels=8)
    q.initialized.fill_(True)
    m.features[27].weight_quant = q
    _reject(m, "per-tensor")


def test_fool_forward_monkey_patched(student):
    m = copy.deepcopy(student)
    c = m.features[0]
    c.forward = lambda x: F.conv2d(x, c.weight, padding=1)
    _reject(m, "overrides")
    m = copy.deepcopy(student)
    q = m.features[3].input_quant
    q.fake_int = lambda x: (x, torch.ones(()))
    _reject(m, "overrides")


def test_fool_subclass(student):
    class Sneaky(QConv2d):
        def forward(self, x):
            return self._conv_forward(x, self.weight, None)

    m = copy.deepcopy(student)
    old = m.features[3]
    new = Sneaky(old.in_channels, old.out_channels, 3, padding=1)
    new.load_state_dict(old.state_dict())
    m.features[3] = new
    _reject(m, "subclass")


def test_fool_disabled_or_wrong_bits(student):
    m = copy.deepcopy(student)
    m.features[3].input_quant.enabled = False
    _reject(m, "disabled")
    m = copy.deepcopy(student)
    q = LSQQuantizer(8, signed=True, kind="weight", per_channel=True, num_channels=64)
    q.initialized.fill_(True)
    m.features[3].weight_quant = q
    _reject(m, "bits")


# ---------------------------------------------------------------- calibration enforcement
def test_psum_check_refuses_uncalibrated():
    m = build_model(make_model_cfg("vgg16_sq"), quant=True).eval()
    with pytest.raises(AssertionError, match="not calibrated"):
        psum_check(m, torch.randn(2, 3, 32, 32))


def test_train_arg_validation():
    with pytest.raises(SystemExit):
        parse_args(["--name", "x", "--calibrate"])                 # --quant off
    with pytest.raises(SystemExit):
        parse_args(["--name", "x", "--quant", "on"])               # nothing to calibrate from
    a = parse_args(["--name", "x", "--quant", "on", "--init", "fp.pt", "--calibrate"])
    assert a.amp == "none" and a.final_eval == 1


def test_pick_state_fallbacks():
    sd = {"w": torch.zeros(1)}
    with pytest.warns(UserWarning, match="no EMA"):
        got, used = pick_state({"model": sd}, "ema")                # best.pt layout
    assert got is sd and used == "model"
    with pytest.warns(UserWarning):
        got, used = pick_state({"model": sd, "ema": None}, "ema")   # EMA disabled
    assert used == "model"
    got, used = pick_state({"model": sd, "ema": None, "ema_state": {"module": {"e": 1}}}, "ema")
    assert used == "ema" and got == {"e": 1}
    with pytest.raises(KeyError):
        pick_state({"ema": sd}, "model")


# ---------------------------------------------------------------- exact (float64) mode
def test_quantizer_keeps_float64():
    q = LSQQuantizer(4)
    q.double()
    x = torch.rand(2, 5, dtype=torch.float64)
    assert q(x).dtype == torch.float64
    xi, s = q.quantize_int(x)
    assert s.dtype == torch.float64


def test_exact_mode_is_bit_exact(student, calib_batches):
    m = copy.deepcopy(student).double()
    inputs, outputs = {}, {}
    hooks = []
    for n, mod in quant_modules(m):
        hooks.append(mod.register_forward_pre_hook(lambda mm, a, n=n: inputs.__setitem__(n, a[0])))
        hooks.append(mod.register_forward_hook(lambda mm, a, o, n=n: outputs.__setitem__(n, o)))
    with torch.no_grad(), exact_fp64():
        m(calib_batches[0].double())
        for h in hooks:
            h.remove()
        for n, mod in quant_modules(m):
            xi, sx = mod.input_int(inputs[n])
            wi, sw = mod.weight_int()
            if isinstance(mod, QConv2d):
                acc = F.conv2d(xi.double(), wi.double(), padding=mod.padding)
                ref = acc * ((sx * sw).reshape(1, -1, 1, 1) if sw.dim() else sx * sw)
            else:
                acc = F.linear(xi.double(), wi.double())
                ref = acc * (sx * sw).reshape(1, -1) + mod.bias
            assert torch.equal(acc, acc.round()), n
            assert torch.equal(outputs[n], ref), n   # bitwise identical
    r = psum_check(student, calib_batches[1], exact=True)
    assert r["mean_abs_err"] == 0.0 and r["max_abs_err"] == 0.0


def test_evaluate_exact_matches_fp32_on_cpu(student):
    g = torch.Generator().manual_seed(1)
    x = torch.randint(0, 256, (64, 3, 32, 32), dtype=torch.uint8, generator=g)
    y = torch.randint(0, 10, (64,), generator=g)
    acc, _ = evaluate_exact(student, x, y, device="cpu")
    from qvgg.data import Normalizer
    with torch.no_grad():
        p32 = student(Normalizer("cpu")(x)).argmax(1)
        p64 = copy.deepcopy(student).double()(Normalizer("cpu")(x, dtype=torch.float64)).argmax(1)
    assert acc == pytest.approx(100.0 * (p64 == y).float().mean().item())
    assert (p32 == p64).float().mean() >= 0.95
