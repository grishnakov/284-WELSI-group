"""LSQ (Learned Step Size Quantization, Esser et al., ICLR 2020) building blocks.

Fake quantization:   q = clamp(round(v / s), Qn, Qp),   v_hat = q * s
 * round uses a straight-through estimator,
 * the step-size gradient is scaled by g = 1 / sqrt(N_per_step * Qp),
 * the effective step is |step| clamped to >= eps (always positive).

Quant modules (QConv2d / QLinear) quantize their *input* and their weight inside
``forward`` (never in place), so a forward-pre-hook on the next layer sees the
float output of the preceding ReLU, and ``input_int``/``weight_int`` give the
integer views the hardware consumes:

    F.conv2d(x_int, w_int) * s_x * s_w  ==  fake-quant conv output  (up to fp rounding)

All quantizer arithmetic runs in FP32 with autocast disabled.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad):
        return grad


class _GradScale(torch.autograd.Function):
    """Identity in forward (bit exact), multiplies the gradient by ``scale``."""

    @staticmethod
    def forward(ctx, x, scale: float):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.scale, None


class LSQQuantizer(nn.Module):
    """LSQ fake quantizer.

    kind='weight': N_per_step = numel / num_steps (per-channel along ``ch_axis`` or per-tensor).
    kind='act'   : per-tensor; N_per_step = features per sample (numel / batch).
    """

    def __init__(self, bits: int = 4, signed: bool = False, kind: str = "act",
                 per_channel: bool = False, num_channels: int = 1, ch_axis: int = 0,
                 eps: float = 1e-8):
        super().__init__()
        assert kind in ("act", "weight")
        assert not (kind == "act" and per_channel), "activations use a per-tensor step"
        self.bits = bits
        self.signed = signed
        self.kind = kind
        self.per_channel = per_channel
        self.ch_axis = ch_axis
        self.eps = eps
        if signed:
            self.qn, self.qp = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        else:
            self.qn, self.qp = 0, 2 ** bits - 1
        n = num_channels if per_channel else 1
        self.step = nn.Parameter(torch.ones(n))
        # Persistent "calibrated" flag: True once the step has been set from data (MSE
        # calibration / LSQ init) and therefore also for every QAT checkpoint. The buffer keeps
        # its original name `initialized` so older checkpoints load unchanged.
        self.register_buffer("initialized", torch.tensor(False))
        self.enabled = True  # runtime switch (not part of state_dict)

    @property
    def calibrated(self) -> bool:
        return bool(self.initialized)

    def extra_repr(self) -> str:
        return (f"bits={self.bits}, range=[{self.qn},{self.qp}], kind={self.kind}, "
                f"per_channel={self.per_channel}, enabled={self.enabled}")

    # -- helpers -----------------------------------------------------------------------
    def _view(self, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if self.per_channel:
            shape = [1] * x.dim()
            shape[self.ch_axis] = -1
            return s.view(shape)
        return s.view(())

    def scale(self, dtype=torch.float32) -> torch.Tensor:
        """Effective (positive) step, detached. Shape (C,) if per-channel else 0-d."""
        s = self.step.detach().to(dtype).abs().clamp_min(self.eps)
        return s if self.per_channel else s.view(())

    @staticmethod
    def _compute_dtype(x: torch.Tensor):
        # FP32 always (bf16/fp16 inputs are upcast); float64 is kept for the exact mode.
        return torch.float64 if x.dtype == torch.float64 else torch.float32

    def n_per_step(self, x: torch.Tensor) -> float:
        if self.kind == "act":
            return x.numel() / max(x.shape[0], 1)
        return x.numel() / self.step.numel()

    # -- forward -----------------------------------------------------------------------
    def fake_int(self, x: torch.Tensor):
        """Differentiable integer view: (q, s) with q = round_ste(clamp(x/s, Qn, Qp)) holding
        exact integers (FP32, or FP64 in exact mode) and s the grad-scaled positive step (broadcastable to x).
        q * s is the LSQ fake-quantized value; autograd through q and s gives exactly the
        LSQ gradients for x (STE inside the clip range) and for the step."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            dt = self._compute_dtype(x)
            x = x.to(dt)
            g = 1.0 / math.sqrt(self.n_per_step(x) * self.qp)
            s = _GradScale.apply(self.step.to(dt), g).abs().clamp_min(self.eps)
            s = self._view(s, x)
            q = _RoundSTE.apply(torch.clamp(x / s, self.qn, self.qp))
            return q, s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        with torch.autocast(device_type=x.device.type, enabled=False):
            q, s = self.fake_int(x)
            return q * s

    @torch.no_grad()
    def quantize_int(self, x: torch.Tensor):
        """Integer view: (int32 tensor in [qn, qp], scale). Same arithmetic as forward."""
        xf = x.detach()
        xf = xf.to(self._compute_dtype(xf))
        s = self.scale(xf.dtype)
        q = torch.round(torch.clamp(xf / self._view(s, xf), self.qn, self.qp))
        return q.to(torch.int32), s


class QuantModuleMixin:
    """Shared API of QConv2d / QLinear."""

    weight_quant: LSQQuantizer
    input_quant: LSQQuantizer

    @property
    def quant_enabled(self) -> bool:
        return self.weight_quant.enabled and self.input_quant.enabled

    def set_quant_enabled(self, flag: bool):
        self.weight_quant.enabled = flag
        self.input_quant.enabled = flag

    def weight_int(self):
        """(int32 weight in [-8, 7], scale): scale is (C_out,) per-channel or a 0-d scalar."""
        return self.weight_quant.quantize_int(self.weight)

    def input_int(self, x: torch.Tensor):
        """(int32 input, 0-d scale) for the given float layer input."""
        return self.input_quant.quantize_int(x)

    def _int_operands(self, x):
        """Integer-valued operands and the output scale (None if nothing is quantized).
        Computing op(q_x, q_w) * (s_x * s_w) instead of op(q_x*s_x, q_w*s_w) is the same
        function with the same LSQ gradients, but keeps the GEMM operands exact small
        integers, so TF32 / bf16 products are exact (only the accumulator output is rounded)
        and it is literally the hardware computation."""
        scale = None
        if self.input_quant.enabled:
            x, sx = self.input_quant.fake_int(x)
            scale = sx
        w = self.weight
        if self.weight_quant.enabled:
            w, sw = self.weight_quant.fake_int(w)
            sw = sw.reshape(1, -1) if sw.dim() > 0 else sw
            scale = sw if scale is None else scale * sw
        return x, w, scale


class QConv2d(QuantModuleMixin, nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 bias=False, w_bits=4, a_bits=4, w_per_channel=True, a_signed=False, **kw):
        super().__init__(in_channels, out_channels, kernel_size, stride=stride,
                         padding=padding, bias=bias, **kw)
        self.weight_quant = LSQQuantizer(w_bits, signed=True, kind="weight",
                                         per_channel=w_per_channel,
                                         num_channels=out_channels, ch_axis=0)
        self.input_quant = LSQQuantizer(a_bits, signed=a_signed, kind="act")

    def forward(self, x):
        xq, wq, scale = self._int_operands(x)
        if scale is None:
            return self._conv_forward(x, self.weight, self.bias)
        y = self._conv_forward(xq, wq, None)
        y = y * (scale.reshape(1, -1, 1, 1) if scale.dim() > 0 else scale)
        if self.bias is not None:
            y = y + self.bias.reshape(1, -1, 1, 1)
        return y


class QLinear(QuantModuleMixin, nn.Linear):
    def __init__(self, in_features, out_features, bias=True, w_bits=4, a_bits=4,
                 w_per_channel=True, a_signed=False, **kw):
        super().__init__(in_features, out_features, bias=bias, **kw)
        self.weight_quant = LSQQuantizer(w_bits, signed=True, kind="weight",
                                         per_channel=w_per_channel,
                                         num_channels=out_features, ch_axis=0)
        self.input_quant = LSQQuantizer(a_bits, signed=a_signed, kind="act")

    def forward(self, x):
        xq, wq, scale = self._int_operands(x)
        if scale is None:
            return F.linear(x, self.weight, self.bias)
        y = F.linear(xq, wq)
        y = y * (scale.reshape(1, -1) if scale.dim() > 0 else scale)
        if self.bias is not None:
            y = y + self.bias
        return y


QUANT_TYPES = (QConv2d, QLinear)


# --------------------------------------------------------------------------------------
# model-level utilities
# --------------------------------------------------------------------------------------
def quant_modules(model: nn.Module):
    for name, m in model.named_modules():
        if isinstance(m, QUANT_TYPES):
            yield name, m


def quantizers(model: nn.Module):
    for name, m in model.named_modules():
        if isinstance(m, LSQQuantizer):
            yield name, m


def set_quant_enabled(model: nn.Module, flag: bool) -> nn.Module:
    for _, m in quant_modules(model):
        m.set_quant_enabled(flag)
    return model


def is_quant_enabled(model: nn.Module) -> bool:
    mods = [m for _, m in quant_modules(model)]
    return bool(mods) and all(m.quant_enabled for m in mods)


def all_initialized(model: nn.Module) -> bool:
    """True iff the model has quantizers and every one of them is calibrated."""
    qs = [q for _, q in quantizers(model)]
    return bool(qs) and all(q.calibrated for q in qs)


is_calibrated = all_initialized

# Any float layer type that would do a real GEMM/conv if left unquantized.
FLOAT_COMPUTE_TYPES = (nn.modules.conv._ConvNd, nn.Linear, nn.Bilinear)
# Methods that must come from the class (instance-level overrides = monkey patching).
_PATCHABLE = ("forward", "_conv_forward", "_int_operands", "fake_int", "quantize_int")
_ORIG_METHODS = {
    QConv2d: {"forward": QConv2d.forward, "_int_operands": QuantModuleMixin._int_operands},
    QLinear: {"forward": QLinear.forward, "_int_operands": QuantModuleMixin._int_operands},
    LSQQuantizer: {"forward": LSQQuantizer.forward, "fake_int": LSQQuantizer.fake_int,
                   "quantize_int": LSQQuantizer.quantize_int},
}


def _assert_unpatched(name, obj):
    cls = type(obj)
    assert cls in _ORIG_METHODS, f"{name}: unexpected type {cls.__name__} (subclasses not allowed)"
    for attr in _PATCHABLE:
        assert attr not in vars(obj), f"{name}: instance attribute '{attr}' overrides the class method"
    for attr, fn in _ORIG_METHODS[cls].items():
        assert getattr(cls, attr) is fn, f"{name}: {cls.__name__}.{attr} has been replaced"


def assert_all_4bit(model: nn.Module, bits: int = 4, require_calibrated: bool = True):
    """Fail unless the model is a sound, fully `bits`-bit model:
    * no float compute layer anywhere (Conv1d/2d/3d, ConvTranspose*, Linear, Bilinear that
      is not a QConv2d/QLinear);
    * every quant module and its quantizers are the original classes with their own
      (not monkey-patched) methods, quantization enabled, `bits` bits;
    * weights signed [-2^(b-1), 2^(b-1)-1]; per-channel steps sized to the output channels;
    * inputs: the first quant layer (the image) signed [-8,7], all others unsigned [0,15],
      per-tensor step;
    * squeezed layers (``squeezed`` attr / ``model.squeezed_indices``) use a per-tensor
      weight step;
    * all steps calibrated (unless require_calibrated=False).
    Returns the number of quant layers."""
    qmods = []
    for name, m in model.named_modules():
        if isinstance(m, FLOAT_COMPUTE_TYPES) and not isinstance(m, QUANT_TYPES):
            raise AssertionError(f"{name}: float compute layer {type(m).__name__} is not quantized")
        if isinstance(m, QUANT_TYPES):
            qmods.append((name, m))
    assert qmods, "model has no quant layers"
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    for i, (name, m) in enumerate(qmods):
        _assert_unpatched(name, m)
        wq, aq = m.weight_quant, m.input_quant
        for qn, q in (("weight_quant", wq), ("input_quant", aq)):
            full = f"{name}.{qn}"
            _assert_unpatched(full, q)
            assert q.enabled, f"{full}: quantization disabled"
            assert q.bits == bits, f"{full}: {q.bits} bits != {bits}"
            if require_calibrated:
                assert q.calibrated, f"{full}: step not calibrated (run --calibrate)"
            assert torch.isfinite(q.step).all() and (q.step.abs() > 0).all(), f"{full}: bad step"
        assert wq.kind == "weight" and aq.kind == "act", f"{name}: quantizer kinds swapped"
        assert wq.signed and (wq.qn, wq.qp) == (lo, hi), f"{name}: weight range [{wq.qn},{wq.qp}]"
        if wq.per_channel:
            assert wq.ch_axis == 0 and wq.step.numel() == m.weight.shape[0], \
                f"{name}: per-channel weight step has {wq.step.numel()} entries"
        else:
            assert wq.step.numel() == 1, f"{name}: per-tensor weight step has {wq.step.numel()} entries"
        assert not aq.per_channel and aq.step.numel() == 1, f"{name}: activation step not per-tensor"
        if i == 0:
            assert aq.signed and (aq.qn, aq.qp) == (lo, hi), \
                f"{name}: first-layer input must be signed [{lo},{hi}], got [{aq.qn},{aq.qp}]"
        else:
            assert not aq.signed and (aq.qn, aq.qp) == (0, 2 ** bits - 1), \
                f"{name}: post-ReLU input must be unsigned [0,{2 ** bits - 1}], got [{aq.qn},{aq.qp}]"
        if getattr(m, "squeezed", False):
            assert not wq.per_channel, f"{name}: squeezed layer must use a per-tensor weight step"
    for idx in getattr(model, "squeezed_indices", []):
        m = model.features[idx]
        assert isinstance(m, QConv2d) and getattr(m, "squeezed", False), \
            f"features[{idx}] is not the squeezed QConv2d"
        assert not m.weight_quant.per_channel, \
            f"features[{idx}]: squeezed layer must use a per-tensor weight step"
    return len(qmods)


@torch.no_grad()
def lsq_init_from_tensor(q: LSQQuantizer, x: torch.Tensor):
    """LSQ paper init: s = 2 * mean|v| / sqrt(Qp) (per channel for per-channel weights)."""
    x = x.detach().float()
    if q.per_channel:
        xc = x.transpose(0, q.ch_axis).reshape(x.shape[q.ch_axis], -1)
        s = 2 * xc.abs().mean(1) / math.sqrt(q.qp)
    else:
        s = (2 * x.abs().mean() / math.sqrt(q.qp)).reshape(1)
    q.step.copy_(s.clamp_min(1e-6))
    q.initialized.fill_(True)


def act_step_stats(model: nn.Module):
    """Mean of the activation (input) step sizes and of weight steps, for logging."""
    a = [m.input_quant.scale().mean().item() for _, m in quant_modules(model)]
    w = [m.weight_quant.scale().mean().item() for _, m in quant_modules(model)]
    return (sum(a) / len(a) if a else float("nan"), sum(w) / len(w) if w else float("nan"))
