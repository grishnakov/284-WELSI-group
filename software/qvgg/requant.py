"""Integer requantization reference: the deployed model as the SFU computes it (TODO T16).

    uv run python -m qvgg.requant --ckpt final/vgg16_sq_4b.pt [--mult-bits 8,10,12,14,16,20]
        [--vectors ../hardware/tb/unit/sfu_requant_vectors.txt] [--json final/requant.json]

Between two layers the float model computes, per output channel c of conv layer l:

    real = s_x * s_w[c] * acc                                   (dequantize the int sum)
    real = gamma_c * (real - mean_c) / sqrt(var_c + eps) + beta_c   (batch norm, if present)
    code = clamp(round(max(real, 0) / s_next), 0, 15)           (ReLU, next input quantizer)

which is affine in acc followed by round and clamp:  code = clamp(round(m_c*acc + b_c), 0, 15)
with m_c = a_c*s_x*s_w[c]/s_next, b_c = (beta_c - a_c*mean_c)/s_next, a_c = gamma_c/sigma_c
(a_c = 1, b_c = 0 without batch norm). The SFU's integer form (hardware/rtl/sfu/sfu_requant.v):

    code = clamp(round_half_even((M_c*acc + B_c) >> S), 0, 15)
    M_c = round(m_c * 2^S)  (signed, mult_bits),  B_c = round(b_c * 2^S)  (signed, bias_bits)

with one shift S per 8-channel output tile (sfu_params.v holds one shared S), chosen as the
largest S <= 2^shift_bits - 1 for which every M_c and B_c of the tile fits its width.
Max-pool runs on the 4-bit codes: the code is non-decreasing in `real`, so max-pooling the
codes equals quantizing the max-pooled reals. The classifier stays on the host:
logits = s_x*s_w*acc + bias, then argmax.

This file is the bit-exact reference the RTL must match. `requant_code` is the formula;
`IntegerVGG` runs the whole network on integer codes; the CLI measures test accuracy and
per-layer code agreement against the float model for several M_c widths, and writes
test vectors for tb/unit/sfu_requant_tb.v.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import Normalizer, load_test_to_device
from .models import load_model_from_ckpt
from .quant import QConv2d, QLinear, assert_all_4bit
from .utils import available_cpu_count, exact_fp64

TILE = 8            # output channels per SFU tile (array columns)
CODE_MAX = 15


# ----------------------------------------------------------------------------- the formula
def round_half_even_shift(v: int, s: int) -> int:
    """round_half_even(v / 2^s) for a Python int v (any sign), s >= 0."""
    if s == 0:
        return v
    q = v >> s                       # floor
    rem = v - (q << s)               # 0 <= rem < 2^s
    half = 1 << (s - 1)
    if rem > half or (rem == half and (q & 1)):
        q += 1
    return q


def requant_code(acc: int, mult: int, bias: int, shift: int, code_max: int = CODE_MAX) -> int:
    """The SFU REQUANT lane, bit exact: clamp(round_half_even((mult*acc + bias) >> shift), 0, code_max)."""
    return min(max(round_half_even_shift(mult * acc + bias, shift), 0), code_max)


def requant_tensor(acc: torch.Tensor, mult: torch.Tensor, bias: torch.Tensor, shift: torch.Tensor,
                   code_max: int = CODE_MAX) -> torch.Tensor:
    """Vectorised requant_code. acc (N, C, ...) int64; mult/bias/shift (C,) int64."""
    view = (1, -1) + (1,) * (acc.dim() - 2)
    m, b, s = mult.view(view), bias.view(view), shift.view(view)
    v = acc * m + b                                  # fits int64: < 2^(24+20+1)
    q = torch.div(v, 2 ** s, rounding_mode="floor")
    rem = v - q * 2 ** s
    half = torch.where(s > 0, 2 ** (s - 1), torch.zeros_like(s))
    up = (s > 0) & ((rem > half) | ((rem == half) & (q % 2 == 1)))
    q = q + up.to(q.dtype)
    return q.clamp(0, code_max)


# ----------------------------------------------------------------------------- constants
def real_affine(conv: QConv2d, bn: nn.BatchNorm2d | None, s_next: float):
    """(m, b) float64 per output channel: code = clamp(round(m*acc + b), 0, 15)."""
    s_x = conv.input_quant.scale(torch.float64)
    s_w = conv.weight_quant.scale(torch.float64)
    c = conv.out_channels
    s_w = s_w.expand(c) if s_w.dim() == 0 else s_w
    if bn is None:
        a = torch.ones(c, dtype=torch.float64)
        b = torch.zeros(c, dtype=torch.float64)
    else:
        a = bn.weight.detach().double() / torch.sqrt(bn.running_var.detach().double() + bn.eps)
        b = bn.bias.detach().double() - a * bn.running_mean.detach().double()
    return a * s_x * s_w / s_next, b / s_next


def cap_saturating(m: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Shrink |m| of channels that act as a step function, without changing any code.

    acc is an integer, so if |m'| >= max(15.5 - b, b + 0.5) then every acc != 0 lands on
    0 or 15 exactly as it does with m (the code is monotone in acc), and acc = 0 gives
    round(b) either way. One extra unit of margin absorbs the rounding of M. Such channels
    (e.g. a first-layer channel with m ~ 133) would otherwise force a small tile shift."""
    bound = torch.maximum(15.5 - b, b + 0.5) + 1.0
    return torch.where(m.abs() > bound, torch.sign(m) * bound, m)


def integer_constants(m: torch.Tensor, b: torch.Tensor, mult_bits: int, bias_bits: int, shift_bits: int,
                      per_channel_shift: bool = False):
    """(M, B, S) int64 per channel. S is shared by each tile of TILE channels (the sfu_params
    contract) unless per_channel_shift. Returns None if some channel cannot fit."""
    c = m.numel()
    m = cap_saturating(m, b)
    M = torch.zeros(c, dtype=torch.int64)
    B = torch.zeros(c, dtype=torch.int64)
    S = torch.zeros(c, dtype=torch.int64)
    m_lim, b_lim, s_max = 2 ** (mult_bits - 1) - 1, 2 ** (bias_bits - 1) - 1, 2 ** shift_bits - 1
    group = 1 if per_channel_shift else TILE
    for t in range(0, c, group):
        sl = slice(t, min(t + group, c))
        mt, bt = m[sl], b[sl]
        best = None
        for s in range(s_max, -1, -1):
            Mf, Bf = torch.round(mt * 2.0 ** s), torch.round(bt * 2.0 ** s)
            if Mf.abs().max() <= m_lim and Bf.abs().max() <= b_lim:    # compare before the int cast
                best = (Mf.to(torch.int64), Bf.to(torch.int64), s)
                break
        if best is None:
            return None
        M[sl], B[sl], S[sl] = best[0], best[1], best[2]
    return M, B, S


# ----------------------------------------------------------------------------- the network
class IntegerVGG:
    """The QVGG of models.py evaluated on integer codes with the SFU requantization.

    mode 'float': the requant step uses the float (m, b) and torch.round, i.e. the float
                  model's own arithmetic in float64 (the baseline the widths are judged by).
    mode 'int'  : the integer (M, B, S) formula at the given widths (the hardware)."""

    def __init__(self, model: nn.Module, mult_bits=16, bias_bits=32, shift_bits=6, mode="int",
                 per_channel_shift=False):
        self.mode = mode
        feats = list(model.features)
        self.stages = []          # (conv, w_int, m, b, M, B, S, pool_after)
        convs = [i for i, f in enumerate(feats) if isinstance(f, QConv2d)]
        for k, i in enumerate(convs):
            conv = feats[i]
            bn = feats[i + 1] if isinstance(feats[i + 1], nn.BatchNorm2d) else None
            nxt = feats[convs[k + 1]] if k + 1 < len(convs) else model.classifier
            s_next = float(nxt.input_quant.scale(torch.float64))
            j = i + (3 if bn is not None else 2)
            pool = j < len(feats) and isinstance(feats[j], nn.MaxPool2d)
            m, b = real_affine(conv, bn, s_next)
            consts = integer_constants(m, b, mult_bits, bias_bits, shift_bits, per_channel_shift)
            if consts is None:
                raise ValueError("%s: a channel does not fit mult_bits=%d bias_bits=%d"
                                 % ("features[%d]" % i, mult_bits, bias_bits))
            M, B, S = consts
            w_int, _ = conv.weight_int()
            self.stages.append(dict(name="features[%d]" % i, w=w_int.double(), m=m, b=b, M=M, B=B, S=S,
                                    pool=pool, squeezed=getattr(conv, "squeezed", False)))
        self.first = feats[convs[0]]
        fc: QLinear = model.classifier
        w_fc, s_wfc = fc.weight_int()
        self.fc_w = w_fc.double()
        self.fc_scale = (fc.input_quant.scale(torch.float64) * s_wfc.double()).view(1, -1)
        self.fc_bias = fc.bias.detach().double().view(1, -1)

    def input_codes(self, x_norm: torch.Tensor) -> torch.Tensor:
        """First-layer input codes (signed [-8, 7]); the host quantizes the image."""
        return self.first.input_int(x_norm)[0].double()

    @torch.no_grad()
    def stage(self, k: int, x: torch.Tensor) -> torch.Tensor:
        """Conv k on input codes x, then requantize (and max-pool): the next layer's input codes."""
        st = self.stages[k]
        acc = F.conv2d(x, st["w"], padding=1)         # exact: small integers in float64
        if self.mode == "float":
            y = acc * st["m"].view(1, -1, 1, 1) + st["b"].view(1, -1, 1, 1)
            code = torch.round(y.clamp(0, CODE_MAX))
        else:
            code = requant_tensor(acc.to(torch.int64), st["M"], st["B"], st["S"]).double()
        return F.max_pool2d(code, 2, 2) if st["pool"] else code

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """Host classifier on the last codes: s_x*s_w*acc + bias."""
        acc = x.flatten(1) @ self.fc_w.t()
        return acc * self.fc_scale + self.fc_bias

    @torch.no_grad()
    def forward(self, x_norm: torch.Tensor, record=None):
        """x_norm: normalised float64 images. Returns float64 logits. record: optional list
        that receives the code tensor after each stage."""
        x = self.input_codes(x_norm)
        for k in range(len(self.stages)):
            x = self.stage(k, x)
            if record is not None:
                record.append(x)
        return self.logits(x)


@torch.no_grad()
def float_codes(model, x_norm):
    """Integer codes the float model feeds into each next layer (pre-hook view), for comparison."""
    codes = []
    hooks = []
    qmods = [m for m in model.modules() if isinstance(m, (QConv2d, QLinear))]
    for m in qmods[1:]:
        hooks.append(m.register_forward_pre_hook(lambda mod, inp: codes.append(mod.input_int(inp[0])[0])))
    out = model(x_norm)
    for h in hooks:
        h.remove()
    return out, codes


# ----------------------------------------------------------------------------- vectors
def write_vectors(path, model_int: IntegerVGG, acc_bits=24, mult_bits=16, bias_bits=32, shift_bits=6, seed=284,
                  narrow_acc_bits=(16,)):
    """acc mult bias shift expected, one case per line, decimal. Covers every case the
    sfu_requant_tb TODO lists plus samples with the real layer constants.

    The vectors are sized for acc_bits. narrow_acc_bits adds the extreme cases again at
    each narrower accumulator width (the course core's psum_bw = 16), so a DUT built at
    that width is still tested at its own limits. sfu_requant_tb skips every vector whose
    operands do not fit the DUT it is built with."""
    rng = random.Random(seed)
    a_lo, a_hi = -(1 << (acc_bits - 1)), (1 << (acc_bits - 1)) - 1
    m_lo, m_hi = -(1 << (mult_bits - 1)), (1 << (mult_bits - 1)) - 1
    b_lo, b_hi = -(1 << (bias_bits - 1)), (1 << (bias_bits - 1)) - 1
    s_hi = (1 << shift_bits) - 1
    cases = []   # (acc, mult, bias, shift, tag)
    # 1. exact ties both ways: (2k+1)/2 * 2^s -> even
    for s in (1, 2, 5, 12, 18):
        for half_units in (1, 3, 5, 7, 29, 31):            # 0.5 1.5 2.5 3.5 14.5 15.5
            v = half_units << (s - 1)
            if v <= a_hi:
                cases.append((v, 1, 0, s, "tie"))
                cases.append((v - 1, 1, 1, s, "tie_via_bias"))
            if v <= m_hi:
                cases.append((1, v, 0, s, "tie_via_mult"))
            if (1 << (s - 1)) <= m_hi:
                cases.append((half_units, 1 << (s - 1), 0, s, "tie_split"))
    # just above / below a tie
    for s in (3, 10):
        for half_units in (5, 7):
            v = half_units << (s - 1)
            cases += [(v + 1, 1, 0, s, "above_tie"), (v - 1, 1, 0, s, "below_tie")]
    # 2. negative products and negative bias clamp to 0; negative mult with negative acc is positive
    cases += [(-1000, 300, 0, 10, "neg"), (1000, -300, 0, 10, "neg_mult"), (-1000, -300, 0, 10, "neg_neg"),
              (5, 1, -(3 << 8), 8, "neg_bias"), (-(1 << 9), 1, 0, 10, "minus_half_tie"),
              (-(3 << 9), 1, 0, 10, "minus_1p5_tie")]
    # 3. above 15 clamps to 15
    cases += [(16 << 10, 1, 0, 10, "clamp_hi"), (1 << 20, 1 << 10, 0, 6, "clamp_hi"), (31, 1, 0, 1, "clamp_hi_tie")]
    # 4. extremes: no overflow of the internal width
    for a in (a_lo, a_hi):
        for mm in (m_lo, m_hi):
            for bb in (b_lo, b_hi, 0):
                for s in (0, s_hi, 40):
                    cases.append((a, mm, bb, s, "extreme"))
    for nb in narrow_acc_bits:
        for a in (-(1 << (nb - 1)), (1 << (nb - 1)) - 1):
            for mm in (m_lo, m_hi):
                for bb in (b_lo, b_hi, 0):
                    for s in (0, nb, s_hi):
                        cases.append((a, mm, bb, s, "extreme_acc%d" % nb))
    # 5. shift 0 and the largest shift the model uses
    used = sorted({int(s) for st in model_int.stages for s in st["S"].tolist()})
    cases += [(7, 1, 0, 0, "shift0"), (-3, -2, 20, 0, "shift0"), (3, 2, 1, 0, "shift0")]
    # real constants with accumulators spread over the code range
    for st in model_int.stages:
        for c in rng.sample(range(st["M"].numel()), min(4, st["M"].numel())):
            M, B, S = int(st["M"][c]), int(st["B"][c]), int(st["S"][c])
            for _ in range(6):
                # pick acc near a code boundary: solve (M*acc+B)/2^S ~ k + 0.5
                k = rng.randint(-2, 17)
                acc = int(round(((k + 0.5) * 2 ** S - B) / M)) if M != 0 else rng.randint(a_lo, a_hi)
                acc = max(min(acc + rng.randint(-2, 2), a_hi), a_lo)
                cases.append((acc, M, B, S, st["name"].replace("features", "layer")))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="\n") as f:
        f.write("# sfu_requant_tb vectors from software/qvgg/requant.py (do not edit)\n")
        f.write("# acc_bits=%d mult_bits=%d bias_bits=%d shift_bits=%d; shifts used by the model: %s\n"
                % (acc_bits, mult_bits, bias_bits, shift_bits, ",".join(map(str, used))))
        f.write("# extremes repeated at acc_bits=%s; the testbench skips vectors wider than its DUT\n"
                % ",".join(map(str, narrow_acc_bits)))
        f.write("# acc mult bias shift expected_code   (decimal, signed)\n")
        for acc, mm, bb, s, tag in cases:
            assert a_lo <= acc <= a_hi and m_lo <= mm <= m_hi and b_lo <= bb <= b_hi and 0 <= s <= s_hi, (tag, acc, mm, bb, s)
            f.write("%d %d %d %d %d\n" % (acc, mm, bb, s, requant_code(acc, mm, bb, s)))
    return len(cases), used


# ----------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="final/vgg16_sq_4b.pt")
    ap.add_argument("--key", default="model")
    ap.add_argument("--mult-bits", default="6,8,10,12,14,16,20")
    ap.add_argument("--bias-bits", type=int, default=32)
    ap.add_argument("--shift-bits", type=int, default=6)
    ap.add_argument("--n", type=int, default=10000, help="test images")
    ap.add_argument("--bs", type=int, default=500)
    ap.add_argument("--vectors", help="write sfu_requant_tb vectors here (at the first --freeze width)")
    ap.add_argument("--freeze", type=int, default=16, help="mult_bits for the vectors and the constants dump")
    ap.add_argument("--json", help="write the results and the frozen constants here")
    ap.add_argument("--per-channel-shift", default="0,1", help="variants to run: 0 = one S per tile, 1 = per channel")
    args = ap.parse_args()

    torch.set_num_threads(available_cpu_count())
    model, ckpt = load_model_from_ckpt(args.ckpt, key=args.key, device="cpu")
    assert_all_4bit(model)
    model = model.double().eval()
    x, y = load_test_to_device("cpu")
    x, y = x[:args.n], y[:args.n]
    norm = Normalizer("cpu")

    widths = [int(w) for w in args.mult_bits.split(",")]
    nets = {"float": IntegerVGG(model, mode="float")}
    for pcs in [int(v) for v in args.per_channel_shift.split(",")]:
        for w in widths:
            key = "M%d%s" % (w, "/ch" if pcs else "")
            try:
                nets[key] = IntegerVGG(model, mult_bits=w, bias_bits=args.bias_bits,
                                       shift_bits=args.shift_bits, per_channel_shift=bool(pcs))
            except ValueError as e:
                print("skip %s: %s" % (key, e))
    names = list(nets)
    n_layers = len(nets["float"].stages)
    correct = {k: 0 for k in ["model"] + names}
    agree = {k: 0 for k in names}                    # same argmax as the float model
    code_diff = {k: [0] * n_layers for k in names}   # per layer, isolated: codes != the float model's
    code_tot = [0] * n_layers
    t0 = time.time()
    with exact_fp64():
        for i in range(0, x.shape[0], args.bs):
            xb = norm(x[i:i + args.bs], dtype=torch.float64)
            yb = y[i:i + args.bs]
            out, ref_codes = float_codes(model, xb)
            ref_shapes = [tuple(r.shape[1:]) if r.dim() == 4 else (r.shape[1], 1, 1) for r in ref_codes]
            pred = out.argmax(1)
            correct["model"] += int((pred == yb).sum())
            x0 = nets["float"].input_codes(xb)
            for k in names:
                p = nets[k].forward(xb).argmax(1)
                correct[k] += int((p == yb).sum())
                agree[k] += int((p == pred).sum())
                # isolated per-layer error: the layer gets the float model's own input codes
                for l in range(n_layers):
                    inp = x0 if l == 0 else ref_codes[l - 1].double().view(-1, *ref_shapes[l - 1])
                    c = nets[k].stage(l, inp)
                    code_diff[k][l] += int((c != ref_codes[l].double().view_as(c)).sum())
                    if k == names[0]:
                        code_tot[l] += c.numel()
    n = x.shape[0]
    print("checkpoint %s [%s], %d test images, %.0fs" % (args.ckpt, args.key, n, time.time() - t0))
    print("%-9s %8s %10s %14s %14s" % ("variant", "acc %", "same pred", "codes != float", "worst layer (isolated)"))
    print("%-9s %8.2f" % ("model", 100.0 * correct["model"] / n))
    rows = {}
    for k in names:
        tot_diff = sum(code_diff[k])
        worst = max(range(n_layers), key=lambda l: code_diff[k][l] / max(code_tot[l], 1))
        rows[k] = dict(acc=100.0 * correct[k] / n, same_pred=100.0 * agree[k] / n,
                       code_mismatch=100.0 * tot_diff / sum(code_tot),
                       per_layer_mismatch=[100.0 * code_diff[k][l] / code_tot[l] for l in range(n_layers)])
        print("%-9s %8.2f %9.2f%% %13.4f%% %8s %.4f%%" % (
            k, rows[k]["acc"], rows[k]["same_pred"], rows[k]["code_mismatch"],
            nets[k].stages[worst]["name"], rows[k]["per_layer_mismatch"][worst]))

    frozen = IntegerVGG(model, mult_bits=args.freeze, bias_bits=args.bias_bits, shift_bits=args.shift_bits)
    consts = []
    for st in frozen.stages:
        consts.append(dict(layer=st["name"], squeezed=st["squeezed"], pool_after=st["pool"],
                           shift=st["S"].tolist(), mult=st["M"].tolist(), bias=st["B"].tolist(),
                           max_abs_bias=int(st["B"].abs().max()), min_shift=int(st["S"].min()),
                           max_shift=int(st["S"].max())))
    print("frozen M%d: shifts per layer (min..max) %s; max |B| %d (needs %d bits)" % (
        args.freeze, " ".join("%d..%d" % (c["min_shift"], c["max_shift"]) for c in consts),
        max(c["max_abs_bias"] for c in consts), max(c["max_abs_bias"] for c in consts).bit_length() + 1))
    if args.vectors:
        nv, used = write_vectors(args.vectors, frozen, mult_bits=args.freeze, bias_bits=args.bias_bits,
                                 shift_bits=args.shift_bits)
        print("wrote %d vectors to %s (shifts used: %s)" % (nv, args.vectors, used))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(checkpoint=os.path.basename(args.ckpt), key=args.key, images=n,
                           model_acc=100.0 * correct["model"] / n, variants=rows,
                           layers=[s["name"] for s in frozen.stages],
                           frozen=dict(mult_bits=args.freeze, bias_bits=args.bias_bits,
                                       shift_bits=args.shift_bits, tile=TILE, constants=consts)),
                      f, indent=1)
        print("wrote", args.json)


if __name__ == "__main__":
    main()
