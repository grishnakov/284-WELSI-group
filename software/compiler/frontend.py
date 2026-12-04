"""PyTorch model -> ir.Graph. OWNER: frontend (see README.md).

Supported models are sequential: an nn.Sequential (nested Sequentials are flattened), or a
module with `features` and `classifier` (qvgg.models.QVGG: features, then flatten, then
classifier). The layers, in forward order:

    [Flatten]                                   only before the first QLinear
    QConv2d -> [BatchNorm2d] -> [ReLU] -> [MaxPool2d(2, 2)]   (ReLU and pool in either order)
    Flatten
    QLinear -> [BatchNorm1d] -> [ReLU]          hidden fully connected layers
    QLinear                                     the last layer: raw sums, host scale and bias

nn.Identity and nn.Dropout are skipped (eval mode). Anything else raises NotImplementedError.

Each conv / hidden Linear gets the requant constants of qvgg.requant (real_affine for the
float affine map including batch norm, integer_constants for M, B, S at the HwConfig widths),
so BN is folded into M and B, never into the weights. A missing ReLU is fine: the requant
clamp at 0 is the same thing as long as the next layer's input quantizer is unsigned, which
is required. A layer bias (conv or hidden Linear) is folded into B as well.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from qvgg.quant import QConv2d, QLinear, QUANT_TYPES
from qvgg.requant import TILE, integer_constants, real_affine

from .ir import Conv, Graph, HwConfig, Linear, MaxPool, Requant, Tensor

_SKIP = (nn.Identity, nn.Dropout)
_SUPPORTED = (QConv2d, QLinear, nn.BatchNorm2d, nn.BatchNorm1d, nn.ReLU, nn.MaxPool2d, nn.Flatten)


# ----------------------------------------------------------------------------- module walk
def _flat(mod: nn.Module, prefix: str) -> list[tuple[str, nn.Module]]:
    if isinstance(mod, nn.Sequential):
        out = []
        for n, ch in mod.named_children():
            out += _flat(ch, f"{prefix}.{n}" if prefix else n)
        return out
    return [(prefix, mod)]


def module_sequence(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """(name, module) in forward order, with the implicit flatten of QVGG made explicit."""
    if isinstance(model, nn.Sequential):
        return _flat(model, "")
    if isinstance(getattr(model, "features", None), nn.Module) and \
            isinstance(getattr(model, "classifier", None), nn.Module):
        return (_flat(model.features, "features") + [("flatten", nn.Flatten())]
                + _flat(model.classifier, "classifier"))
    raise NotImplementedError(
        f"{type(model).__name__}: only nn.Sequential models or modules with `features` + "
        "`classifier` (QVGG) can be lowered; their forward must be the plain sequence")


def _stages(seq):
    """Group the module list into compute stages: dict(name, q, bn, relu, pool, flatten_before)."""
    stages, cur, flatten_pending = [], None, False
    for name, m in seq:
        if isinstance(m, _SKIP):
            continue
        if not isinstance(m, _SUPPORTED):
            kind = "float compute layer (not quantized)" if isinstance(
                m, (nn.modules.conv._ConvNd, nn.Linear)) and not isinstance(m, QUANT_TYPES) else "module"
            raise NotImplementedError(f"{name}: unsupported {kind} {type(m).__name__}; the frontend "
                                      f"supports {', '.join(t.__name__ for t in _SUPPORTED)}")
        if isinstance(m, QUANT_TYPES):
            cur = dict(name=name, q=m, bn=None, relu=False, pool=None, flatten_before=flatten_pending,
                       after=[])
            stages.append(cur)
            flatten_pending = False
            continue
        if isinstance(m, nn.Flatten):
            if m.start_dim != 1 or m.end_dim != -1:
                raise NotImplementedError(f"{name}: only Flatten(1, -1) is supported")
            flatten_pending = True
            continue
        if cur is None:
            raise NotImplementedError(f"{name}: {type(m).__name__} before the first quantized layer")
        if flatten_pending:
            raise NotImplementedError(f"{name}: {type(m).__name__} between Flatten and a QLinear")
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            want = nn.BatchNorm2d if isinstance(cur["q"], QConv2d) else nn.BatchNorm1d
            if not isinstance(m, want):
                raise NotImplementedError(f"{name}: {type(m).__name__} after {type(cur['q']).__name__}")
            if cur["after"]:
                raise NotImplementedError(f"{name}: batch norm must come right after {cur['name']} "
                                          f"(not after {cur['after'][-1]}): it is folded into the "
                                          "requant constants, and max-pool commutes only with a "
                                          "monotone map")
            if not m.track_running_stats or m.running_mean is None:
                raise NotImplementedError(f"{name}: batch norm without running statistics")
            cur["bn"] = m
        elif isinstance(m, nn.ReLU):
            if cur["relu"]:
                raise NotImplementedError(f"{name}: second ReLU after {cur['name']}")
            cur["relu"] = True
        elif isinstance(m, nn.MaxPool2d):
            if not isinstance(cur["q"], QConv2d):
                raise NotImplementedError(f"{name}: MaxPool2d after a QLinear")
            k, s, p, d = (m.kernel_size, m.stride, m.padding, m.dilation)
            if not (k in (2, (2, 2)) and s in (2, (2, 2)) and p in (0, (0, 0)) and d in (1, (1, 1))
                    and not m.ceil_mode and not m.return_indices):
                raise NotImplementedError(f"{name}: only MaxPool2d(2, 2) without padding is supported")
            if cur["pool"] is not None:
                raise NotImplementedError(f"{name}: second max-pool after {cur['name']}")
            cur["pool"] = MaxPool(2, 2)
        cur["after"].append(type(m).__name__)
    if flatten_pending:
        raise NotImplementedError("model ends with Flatten")
    if not stages:
        raise NotImplementedError("model has no QConv2d / QLinear layer")
    return stages


# ----------------------------------------------------------------------------- checks
def _check_quantizers(st, first: bool, hw: HwConfig):
    q, name = st["q"], st["name"]
    wq, aq = q.weight_quant, q.input_quant
    for qn, qz in (("weight_quant", wq), ("input_quant", aq)):
        if qz.bits != hw.bw:
            raise ValueError(f"{name}.{qn}: {qz.bits} bits, the core takes {hw.bw}")
        if not qz.calibrated:
            raise ValueError(f"{name}.{qn}: step not calibrated")
    lo, hi = -(1 << (hw.bw - 1)), (1 << (hw.bw - 1)) - 1
    if not (wq.signed and (wq.qn, wq.qp) == (lo, hi)):
        raise ValueError(f"{name}: weights must be signed [{lo},{hi}]")
    if aq.per_channel:
        raise ValueError(f"{name}: input quantizer must be per tensor")
    if aq.signed and not first:
        raise ValueError(f"{name}: only the first layer may take signed input codes")
    want = (lo, hi) if aq.signed else (0, (1 << hw.bw) - 1)
    if (aq.qn, aq.qp) != want:
        raise ValueError(f"{name}: input range [{aq.qn},{aq.qp}] != {list(want)}")


def _conv_geometry(conv: QConv2d):
    def one(v, what):
        v = tuple(v) if isinstance(v, (tuple, list)) else (v, v)
        if v[0] != v[1]:
            raise NotImplementedError(f"non-square {what} {v}")
        return int(v[0])
    if conv.groups != 1 or one(conv.dilation, "dilation") != 1:
        raise NotImplementedError("grouped or dilated conv")
    if conv.padding_mode != "zeros" or isinstance(conv.padding, str):
        raise NotImplementedError("only explicit zero padding")
    return one(conv.kernel_size, "kernel"), one(conv.stride, "stride"), one(conv.padding, "padding")


# ----------------------------------------------------------------------------- constants
def _affine(q, bn, s_next: float):
    """(m, b) float64 per output channel via qvgg.requant.real_affine (+ a folded layer bias)."""
    n_out = q.out_channels if isinstance(q, QConv2d) else q.out_features
    src = q if isinstance(q, QConv2d) else SimpleNamespace(
        input_quant=q.input_quant, weight_quant=q.weight_quant, out_channels=n_out)
    m, b = real_affine(src, bn, s_next)
    if q.bias is not None:
        if bn is None:
            a = torch.ones(n_out, dtype=torch.float64)
        else:
            a = bn.weight.detach().double() / torch.sqrt(bn.running_var.detach().double() + bn.eps)
        b = b + a * q.bias.detach().double() / s_next
    return m, b


def _requant(st, s_next: float, hw: HwConfig) -> Requant:
    m, b = _affine(st["q"], st["bn"], s_next)
    consts = integer_constants(m, b, hw.mult_bits, hw.bias_bits, hw.shift_bits)
    if consts is None:
        raise ValueError(f"{st['name']}: a channel does not fit mult_bits={hw.mult_bits} "
                         f"bias_bits={hw.bias_bits}")
    M, B, S = consts
    S_tile = S[::TILE]
    assert torch.equal(S, S_tile.repeat_interleave(TILE)[:S.numel()]), "S not constant per tile"
    return Requant(M=M.numpy().astype(np.int64), B=B.numpy().astype(np.int64),
                   S=S_tile.numpy().astype(np.int64))


def _check_psum(name, w: np.ndarray, signed_in: bool, hw: HwConfig):
    xmax = (1 << (hw.bw - 1)) if signed_in else (1 << hw.bw) - 1
    worst = int(np.abs(w).reshape(w.shape[0], -1).sum(1).max()) * xmax
    if worst > (1 << (hw.psum_bw - 1)) - 1:
        raise ValueError(f"{name}: worst-case |acc| {worst} does not fit psum_bw={hw.psum_bw}")


# ----------------------------------------------------------------------------- API
def from_torch(model: nn.Module, input_shape: tuple[int, int, int], name: str,
               hw: HwConfig = HwConfig()) -> Graph:
    """Lower a quantized model built from qvgg.quant QConv2d/QLinear (+ BatchNorm2d/1d, ReLU,
    MaxPool2d(2, 2), Flatten) into a Graph of integer ops with requantization constants.

    Tensor names: "input", then each op's output is named after its module path
    ("features.0", "classifier" for QVGG; "0", "4", ... for an nn.Sequential); the max-pool
    of a conv is part of that conv's output."""
    if hw.cols != TILE:
        raise NotImplementedError(f"requant tiles are {TILE} channels (qvgg.requant.TILE); hw.cols={hw.cols}")
    if model.training:
        raise ValueError("call model.eval() first (batch norm must use its running statistics)")
    stages = _stages(module_sequence(model))
    last = stages[-1]
    if not isinstance(last["q"], QLinear) or last["bn"] is not None or last["relu"]:
        raise NotImplementedError(f"{last['name']}: the model must end with a QLinear without "
                                  "batch norm or ReLU (raw logits for the host)")
    c, h, w = (int(v) for v in input_shape)
    first_aq = stages[0]["q"].input_quant
    inp = Tensor("input", (c, h, w), signed=bool(first_aq.signed))
    g = Graph(name=name, input=inp, tensors={"input": inp})
    cur, flat = inp, False
    with torch.no_grad():
        for k, st in enumerate(stages):
            q, sname = st["q"], st["name"]
            _check_quantizers(st, k == 0, hw)
            w_int = q.weight_int()[0].to(torch.int64).numpy()
            _check_psum(sname, w_int, cur.signed, hw)
            nxt = stages[k + 1]["q"] if k + 1 < len(stages) else None
            rq = _requant(st, float(nxt.input_quant.scale(torch.float64)), hw) if nxt is not None else None
            C, H, W = cur.shape
            if isinstance(q, QConv2d):
                if flat or st["flatten_before"]:
                    raise NotImplementedError(f"{sname}: QConv2d after Flatten")
                K, stride, pad = _conv_geometry(q)
                if q.in_channels != C:
                    raise ValueError(f"{sname}: expects {q.in_channels} input channels, gets {C}")
                Ho, Wo = (H + 2 * pad - K) // stride + 1, (W + 2 * pad - K) // stride + 1
                if Ho < 1 or Wo < 1:
                    raise ValueError(f"{sname}: empty output for input {cur.shape}")
                if st["pool"] is not None:
                    Ho, Wo = Ho // 2, Wo // 2
                out = Tensor(sname, (q.out_channels, Ho, Wo))
                g.ops.append(Conv(name=sname, inp=cur.name, out=sname, w=w_int, stride=stride,
                                  padding=pad, requant=rq, pool=st["pool"]))
            else:
                flat = flat or st["flatten_before"]
                if not flat and (H, W) != (1, 1):
                    raise NotImplementedError(f"{sname}: QLinear on a {cur.shape} map needs nn.Flatten before it")
                if q.in_features != C * H * W:
                    raise ValueError(f"{sname}: expects {q.in_features} inputs, gets {C}*{H}*{W}")
                flat = True
                scale = bias = None
                if rq is None:
                    s_w = q.weight_int()[1].double()
                    scale = (q.input_quant.scale(torch.float64) * s_w).expand(q.out_features)
                    scale = scale.numpy().astype(np.float64).copy()
                    bias = (q.bias.detach().double().numpy().copy() if q.bias is not None
                            else np.zeros(q.out_features))
                out = Tensor(sname, (q.out_features, 1, 1))
                g.ops.append(Linear(name=sname, inp=cur.name, out=sname, w=w_int, scale=scale,
                                    bias=bias, requant=rq))
            g.tensors[sname] = out
            cur = out
    return g


def _first_quant(model: nn.Module):
    for _, m in module_sequence(model):
        if isinstance(m, QUANT_TYPES):
            return m
    raise NotImplementedError("model has no quantized layer")


def input_codes(model: nn.Module, x_float) -> np.ndarray:
    """Host-side quantization of a float input batch to the graph's input codes (int64,
    same shape as x_float), exactly as qvgg.requant.IntegerVGG.input_codes: the first quant
    layer's input quantizer. x_float is what the torch model's forward receives."""
    x = torch.as_tensor(x_float)
    return _first_quant(model).input_int(x)[0].to(torch.int64).numpy()


def array_passes(graph: Graph, hw: HwConfig = HwConfig()) -> list[dict]:
    """Rough WS cost per op: ceil(Ci/rows) * ceil(Co/cols) * K^2 passes per output tile of
    up to hw.fifo_depth pixels (pre-pool). A Linear counts as a 1x1 conv on one pixel."""
    rows = []
    for op in graph.ops:
        ti = graph.tensor(op.inp)
        if isinstance(op, Conv):
            co, ci, k, _ = op.w.shape
            ho = (ti.shape[1] + 2 * op.padding - k) // op.stride + 1
            wo = (ti.shape[2] + 2 * op.padding - k) // op.stride + 1
            pix = ho * wo
        else:
            co, ci = op.w.shape
            k, pix = 1, 1
        per_tile = math.ceil(ci / hw.rows) * math.ceil(co / hw.cols) * k * k
        tiles = math.ceil(pix / hw.fifo_depth)
        rows.append(dict(op=op.name, kind=type(op).__name__, inp=ti.shape, out=graph.tensor(op.out).shape,
                         k=k, pixels=pix, tiles=tiles, passes_per_tile=per_tile, passes=tiles * per_tile,
                         macs=pix * ci * co * k * k))
    return rows
