"""Hardware verification of the squeezed layer: psum_recovered vs the next layer's input.

Run in eval/no_grad, both in exact float64 (cuDNN off; used for the export) and in strict
FP32 (TF32 off) on a test batch:
  * pre-hooks on features[27] (squeezed conv, input `sq_in`) and features[29] (`next_in`,
    i.e. the float output of ReLU features[28])
  * x_int, s_x = sq.input_int(sq_in)  (ints in [0,15]);  w_int, s_w = sq.weight_int()
    (ints in [-8,7], scalar s_w)
  * psum_int = conv2d(x_int, w_int, padding=1) in float64 (exact integers)
  * psum_recovered = relu(psum_int) * s_x * s_w, compared with next_in
Asserts mean |err| < 1e-5, integrality, int ranges and max|psum_int| < 2^15, then exports
one image's tensors to ../hardware/model_export/ (see README.md for the file list).
The layout strings in scales.json follow the layer's shapes (8 or 16 channels).

--with-requant also writes the integer requantization of the exported image (the SFU's view
of the next layer's input codes, qvgg/requant.py):
  * next_codes_torch.npy  features[next].input_int(next_in): the codes the float model feeds
                          into the next layer, int32 [c_out][h][w]
  * next_codes_int.npy    clamp(round_half_even((M*psum_int + B) >> S), 0, 15), int32 [c_out][h][w]
  * requant.json          M, B (per output channel), S (one per 8-channel tile), s_next, the widths
                          and the int-vs-torch mismatch count

    uv run python -m qvgg.recover_psum --ckpt runs/<qat>/best.pt --image-index 0
    uv run python -m qvgg.recover_psum --ckpt final/vgg16_sq_c16_4b.pt --out ../hardware/model_export_c16 \
        --with-requant
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .quant import QConv2d, assert_all_4bit
from .utils import exact_fp64, sha256_file, strict_fp32

MEAN_ERR_LIMIT = 1e-5


@torch.no_grad()
def psum_check(model, x, sq_idx: int = 27, next_idx: int = 29, exact: bool = False):
    """Run `model` on normalised batch x and recover the squeezed layer's output from
    integers. Returns a dict of tensors and error statistics (asserts all invariants).
    exact=True runs a float64 copy of the model (on x's device) with cuDNN disabled;
    otherwise the model runs as is in strict FP32."""
    if exact:
        model = copy.deepcopy(model).to(device=x.device, dtype=torch.float64)
        x = x.to(torch.float64)
    feats = model.features
    sq, relu, nxt = feats[sq_idx], feats[sq_idx + 1], feats[next_idx]
    assert isinstance(sq, QConv2d) and getattr(sq, "squeezed", False), f"features[{sq_idx}] is not the squeezed QConv2d"
    assert isinstance(relu, nn.ReLU) and next_idx == sq_idx + 2, "expected conv -> ReLU -> next (no BN)"
    assert sq.quant_enabled, "quantization disabled on the squeezed layer"
    assert sq.input_quant.calibrated and sq.weight_quant.calibrated, \
        "squeezed layer steps are not calibrated (FP or never-calibrated checkpoint)"
    store = {}
    h1 = sq.register_forward_pre_hook(lambda m, a: store.__setitem__("sq_in", a[0].detach().clone()))
    h2 = nxt.register_forward_pre_hook(lambda m, a: store.__setitem__("next_in", a[0].detach().clone()))
    was_training = model.training
    model.eval()
    try:
        with (exact_fp64() if exact else strict_fp32()):
            logits = model(x)
    finally:
        h1.remove()
        h2.remove()
        model.train(was_training)

    sq_in, next_in = store["sq_in"], store["next_in"]
    x_int, s_x = sq.input_int(sq_in)
    w_int, s_w = sq.weight_int()
    assert s_x.dim() == 0 and s_w.dim() == 0, "squeezed layer must use per-tensor scales"
    assert int(x_int.min()) >= 0 and int(x_int.max()) <= 15, "x_int outside [0,15]"
    assert int(w_int.min()) >= -8 and int(w_int.max()) <= 7, "w_int outside [-8,7]"
    psum_int = F.conv2d(x_int.double(), w_int.double(), padding=sq.padding, stride=sq.stride)
    assert torch.equal(psum_int, psum_int.round()), "psum_int not integral"
    max_psum = int(psum_int.abs().max())
    assert max_psum < 2 ** 15, f"max|psum_int| = {max_psum} >= 2^15"
    psum_rec = F.relu(psum_int) * s_x.double() * s_w.double()
    ref = next_in.double()
    err = (psum_rec - ref).abs()
    nz = ref.abs() > 1e-6
    rel = (err[nz] / ref[nz].abs()).max().item() if nz.any() else 0.0
    res = {
        "exact": exact, "logits": logits, "sq_in": sq_in, "next_in": next_in, "x_int": x_int, "w_int": w_int,
        "s_x": float(s_x), "s_w": float(s_w), "psum_int": psum_int, "psum_recovered": psum_rec,
        "mean_abs_err": err.mean().item(), "max_abs_err": err.max().item(), "max_rel_err": rel,
        "max_abs_psum_int": max_psum, "next_in_zero_frac": (ref == 0).double().mean().item(),
        "sq_in_zero_frac": (sq_in == 0).double().mean().item(),
        # sanity: the hook saw the *unquantized* input (fraction already on the 4-bit grid)
        "sq_in_on_grid_frac": (x_int.double() * float(s_x) == sq_in.double()).double().mean().item(),
    }
    assert res["mean_abs_err"] < MEAN_ERR_LIMIT, f"mean abs error {res['mean_abs_err']:.3e} >= {MEAN_ERR_LIMIT}"
    return res


def per_kij_psums(x_pad: np.ndarray, w: np.ndarray) -> np.ndarray:
    """x_pad (C, H+2, W+2), w (O, C, 3, 3) -> (9, O, H+2, W+2) with
    out[kij, o, i, j] = sum_c w[o, c, ki, kj] * x_pad[c, i, j],  kij = ki*3 + kj."""
    kk = w.shape[2] * w.shape[3]
    wk = w.reshape(w.shape[0], w.shape[1], kk).transpose(2, 0, 1)        # (9, O, C)
    return np.einsum("koc,cij->koij", wk.astype(np.int64), x_pad.astype(np.int64))


def layouts(c_in: int, c_out: int, h: int, w: int, kh: int, kw: int, pad: int) -> dict:
    """scales.json layout strings for the given layer shapes."""
    hp, wp = h + 2 * pad, w + 2 * pad
    return {
        "x_int": f"[c_in={c_in}][h={h}][w={w}]",
        "x_int_padded": f"[c_in={c_in}][{hp}][{wp}] zero padded (padding={pad})",
        "w_int": f"[c_out={c_out}][c_in={c_in}][kh={kh}][kw={kw}]",
        "psum_int": f"[c_out={c_out}][{h}][{w}] pre-ReLU integer accumulator",
        "psum_relu_int": f"[c_out={c_out}][{h}][{w}] after ReLU",
        "psum_kij": f"[kij=kh*{kw}+kw][c_out={c_out}][{hp}][{wp}]: psum_kij[k,o,i,j] = sum_c w[o,c,kh,kw]*x_pad[c,i,j];"
                    " psum_int[o,y,x] = sum_k psum_kij[k,o,y+kh,x+kw]",
        "psum_recovered": "relu(psum_int) * s_x * s_w (float64)",
        "next_in_float": "pre-hooked input of the next layer (float32)",
    }


def requant_export(model, sq_idx: int, next_idx: int, psum_int: torch.Tensor, next_in: torch.Tensor,
                   mult_bits: int = 16, bias_bits: int = 32, shift_bits: int = 6) -> dict:
    """Integer requantization of the squeezed layer's accumulators (N, C, H, W) into the next
    layer's input codes, next to the codes the float model computes from next_in."""
    from .requant import TILE, integer_constants, real_affine, requant_tensor
    sq, nxt = model.features[sq_idx], model.features[next_idx]
    s_next = float(nxt.input_quant.scale(torch.float64))
    m, b = real_affine(sq, None, s_next)
    consts = integer_constants(m, b, mult_bits, bias_bits, shift_bits)
    if consts is None:
        raise SystemExit(f"requant constants do not fit mult_bits={mult_bits} bias_bits={bias_bits}")
    M, B, S = consts
    acc = psum_int.cpu().round().to(torch.int64)
    codes_int = requant_tensor(acc, M, B, S).to(torch.int32)
    codes_torch, _ = nxt.input_int(next_in.cpu())
    mism = int((codes_int != codes_torch).sum())
    return {"M": M.tolist(), "B": B.tolist(), "S": S[::TILE].tolist(), "s_next": s_next,
            "mult_bits": mult_bits, "bias_bits": bias_bits, "shift_bits": shift_bits,
            "mismatches_int_vs_torch": mism, "codes_int": codes_int, "codes_torch": codes_torch,
            "m_float": m.tolist(), "b_float": b.tolist(), "tile": TILE, "n_codes": codes_int.numel()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--key", default="model")
    ap.add_argument("--image-index", type=int, default=0, help="test image to export")
    ap.add_argument("--batch", type=int, default=500, help="test images used for error stats")
    ap.add_argument("--out", default=None, help="default: <repo>/hardware/model_export")
    ap.add_argument("--sq-index", type=int, default=None, help="default: model's first squeezed layer")
    ap.add_argument("--with-requant", action="store_true",
                    help="also write next_codes_torch.npy, next_codes_int.npy and requant.json")
    args = ap.parse_args()

    from .data import PROJECT_ROOT, Normalizer, load_test_to_device
    from .models import load_model_from_ckpt

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model_from_ckpt(args.ckpt, key=args.key, device=dev, quant=True)
    try:
        n_q = assert_all_4bit(model)  # also requires calibrated steps
    except AssertionError as e:
        raise SystemExit(f"refusing {args.ckpt} [{args.key}]: {e}")
    sq_idx = args.sq_index if args.sq_index is not None else model.squeezed_indices[0]
    next_idx = sq_idx + 2
    xt, yt = load_test_to_device(dev)
    norm = Normalizer(dev)

    # 1) error statistics over a test batch: strict FP32 on the GPU, then exact float64
    #    (CPU) -- the exact run is the one exported.
    cpu = torch.device("cpu")
    r32 = psum_check(model, norm(xt[:args.batch]), sq_idx, next_idx)
    model = model.to(cpu)
    xt, yt = xt.to(cpu), yt.to(cpu)
    r = psum_check(model, norm(xt[:args.batch], dtype=torch.float64), sq_idx, next_idx,
                   exact=True)
    acc = (r["logits"].argmax(1) == yt[:args.batch]).double().mean().item() * 100
    print(f"checkpoint {args.ckpt} [{args.key}]  ({n_q} 4-bit layers, assert_all_4bit OK)")
    print(f"squeezed layer features[{sq_idx}] -> ReLU features[{sq_idx + 1}] -> features[{next_idx}]")
    print(f"batch of {args.batch} test images (batch acc {acc:.2f}%), shapes in {tuple(r['x_int'].shape)}")
    print(f"  s_x = {r['s_x']:.8g}   s_w = {r['s_w']:.8g}")
    print(f"  x_int range [{int(r['x_int'].min())}, {int(r['x_int'].max())}]   "
          f"w_int range [{int(r['w_int'].min())}, {int(r['w_int'].max())}]   "
          f"max|psum_int| = {r['max_abs_psum_int']} (< 2^15)")
    print(f"  input zero frac {r['sq_in_zero_frac']:.3f}, next_in zero frac {r['next_in_zero_frac']:.3f}, "
          f"sq_in already on 4-bit grid: {r['sq_in_on_grid_frac']:.3f}")
    for tag, rr in (("strict FP32", r32), ("exact FP64 ", r)):
        print(f"  [{tag}] psum_recovered vs features[{next_idx}] input: mean abs err "
              f"{rr['mean_abs_err']:.3e}, max abs err {rr['max_abs_err']:.3e}, max rel err "
              f"{rr['max_rel_err']:.3e}  [PASS: mean < {MEAN_ERR_LIMIT:g}]")
    codes_differ = (r32["x_int"].cpu() != r["x_int"]).double().mean().item()
    print(f"  squeezed-layer input codes differing between FP32 and FP64 forwards: {100 * codes_differ:.4f}%")

    # 2) export one image
    i = args.image_index
    ri = psum_check(model, norm(xt[i:i + 1], dtype=torch.float64), sq_idx, next_idx, exact=True)
    x_int = ri["x_int"][0].cpu().numpy().astype(np.int32)                    # (C_in,4,4)
    w_int = ri["w_int"].cpu().numpy().astype(np.int32)                       # (C_out,C_in,3,3)
    if not np.array_equal(w_int, r32["w_int"].cpu().numpy()):
        print("  NOTE: some weight codes differ between FP32 and FP64 rounding; exporting FP64")
    pad = model.features[sq_idx].padding[0]
    x_pad = np.pad(x_int, ((0, 0), (pad, pad), (pad, pad)))                 # (C_in,6,6)
    psum = ri["psum_int"][0].cpu().numpy().round().astype(np.int64)          # (C_out,4,4)
    psum_relu = np.maximum(psum, 0)
    kij = per_kij_psums(x_pad, w_int)                                        # (9,C_out,6,6)
    H, W = psum.shape[1:]
    acc_kij = sum(kij[ki * 3 + kj][:, ki:ki + H, kj:kj + W] for ki in range(3) for kj in range(3))
    assert np.array_equal(acc_kij, psum), "per-kij partial sums do not accumulate to psum_int"

    out = Path(args.out) if args.out else PROJECT_ROOT.parent / "hardware" / "model_export"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "x_int.npy", x_int)
    np.save(out / "x_int_padded.npy", x_pad.astype(np.int32))
    np.save(out / "w_int.npy", w_int)
    np.save(out / "psum_int.npy", psum.astype(np.int32))
    np.save(out / "psum_relu_int.npy", psum_relu.astype(np.int32))
    np.save(out / "psum_kij.npy", kij.astype(np.int32))
    np.save(out / "next_in_float.npy", ri["next_in"][0].cpu().numpy().astype(np.float32))
    np.save(out / "psum_recovered.npy", ri["psum_recovered"][0].cpu().numpy())
    pred = int(ri["logits"].argmax(1)[0])
    meta = {
        "checkpoint": str(Path(args.ckpt).resolve()), "checkpoint_key": args.key,
        "forward_precision": "float64 (cuDNN off; integer products/sums exact)",
        "checkpoint_sha256": sha256_file(args.ckpt),
        "image_index": i, "label": int(yt[i]), "prediction": pred,
        "layer": f"features[{sq_idx}]", "next_layer": f"features[{next_idx}]",
        "s_x": ri["s_x"], "s_w": ri["s_w"], "s_x_times_s_w": ri["s_x"] * ri["s_w"],
        "x_range": [0, 15], "w_range": [-8, 7],
        "image_mean_abs_err": ri["mean_abs_err"], "image_max_abs_err": ri["max_abs_err"],
        "batch_size_for_stats": args.batch, "batch_mean_abs_err": r["mean_abs_err"],
        "batch_max_abs_err": r["max_abs_err"], "batch_max_rel_err": r["max_rel_err"],
        "batch_max_abs_psum_int": r["max_abs_psum_int"],
        "batch_strict_fp32_mean_abs_err": r32["mean_abs_err"],
        "batch_strict_fp32_max_abs_err": r32["max_abs_err"],
        "batch_input_codes_differ_fp32_vs_fp64": codes_differ,
        "layouts": layouts(x_int.shape[0], w_int.shape[0], H, W, w_int.shape[2], w_int.shape[3], pad),
    }
    with open(out / "scales.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"exported image {i} (label {meta['label']}, pred {pred}) to {out}: image mean abs err "
          f"{ri['mean_abs_err']:.3e}, max {ri['max_abs_err']:.3e}")

    if args.with_requant:
        rq = requant_export(model, sq_idx, next_idx, ri["psum_int"], ri["next_in"])
        rb = requant_export(model, sq_idx, next_idx, r["psum_int"], r["next_in"])
        np.save(out / "next_codes_torch.npy", rq["codes_torch"][0].numpy().astype(np.int32))
        np.save(out / "next_codes_int.npy", rq["codes_int"][0].numpy().astype(np.int32))
        keys = ("M", "B", "S", "s_next", "mult_bits", "bias_bits", "shift_bits", "mismatches_int_vs_torch")
        rj = {k: rq[k] for k in keys}
        rj.update({
            "tile": rq["tile"], "image_index": i, "n_codes": rq["n_codes"],
            "batch_size_for_stats": args.batch, "batch_mismatches_int_vs_torch": rb["mismatches_int_vs_torch"],
            "batch_n_codes": rb["n_codes"], "m_float": rq["m_float"], "b_float": rq["b_float"],
            "layer": f"features[{sq_idx}]", "next_layer": f"features[{next_idx}]",
            "checkpoint_sha256": meta["checkpoint_sha256"],
            "formula": "code = clamp(round_half_even((M[c]*psum_int + B[c]) >> S[c // tile]), 0, 15)",
            "layouts": {"next_codes_torch": f"[c_out={w_int.shape[0]}][{H}][{W}] features[{next_idx}]"
                                            ".input_int(next_in), int32 0..15",
                        "next_codes_int": f"[c_out={w_int.shape[0]}][{H}][{W}] integer requant of psum_int,"
                                          " int32 0..15"},
        })
        with open(out / "requant.json", "w") as f:
            json.dump(rj, f, indent=2)
        print(f"requant (M{rj['mult_bits']}, B{rj['bias_bits']}, S{rj['shift_bits']}): S per tile {rj['S']}, "
              f"s_next = {rj['s_next']:.8g}; int vs torch codes: image {rj['mismatches_int_vs_torch']}/"
              f"{rj['n_codes']} mismatches, batch {rj['batch_mismatches_int_vs_torch']}/{rj['batch_n_codes']}")


if __name__ == "__main__":
    main()
