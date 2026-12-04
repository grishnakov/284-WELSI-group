"""MSE-optimal LSQ step calibration from a full-precision model.

Weights: per output channel (or per tensor for the squeezed layer), grid search over the
clip value c = f * max|w|, s = c / Qp, minimising sum (Q(w) - w)^2.
Activations (layer inputs): per tensor. Inputs are collected with quantization disabled
over `n_batches` training batches (eval-mode BN). The max is tracked exactly; a random
subsample (up to `max_samples` values per layer) is used for the MSE grid search.
Both searches use a coarse grid followed by a fine grid around the coarse optimum.

CLI (calibrate a checkpoint, report post-calibration strict-FP32 accuracy, save):
    uv run python -m qvgg.calibrate --ckpt runs/<fp>/best.pt --out runs/smoke_calib/calibrated.pt
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from .quant import LSQQuantizer, quant_modules, set_quant_enabled

DEAD_FRAC = 1e-3       # a channel is "dead" if non-zero at < 0.1% of its positions
MOSTLY_ZERO = 0.90     # flag inputs that are >= 90% exact zeros


@torch.no_grad()
def _quant_err(x, s, qn, qp):
    """Per-row squared error of quantizing rows of x (R, N) with steps s (R,)."""
    q = torch.round(torch.clamp(x / s[:, None], qn, qp))
    return ((q * s[:, None] - x) ** 2).sum(1)


@torch.no_grad()
def mse_search(x: torch.Tensor, qn: int, qp: int, n_grid: int = 100, max_abs=None):
    """x: (R, N) rows quantized independently. Returns (best steps (R,), rel-MSE (R,))."""
    x = x.float()
    m = x.abs().amax(1) if max_abs is None else max_abs.float()
    m = m.clamp_min(1e-12)
    R = x.shape[0]
    best_err = torch.full((R,), float("inf"), device=x.device)
    best_f = torch.ones(R, device=x.device)
    lo, hi = torch.full((R,), 0.01, device=x.device), torch.ones(R, device=x.device)
    for _stage in range(2):
        fr = torch.linspace(0, 1, n_grid, device=x.device)
        for k in range(n_grid):
            f = lo + (hi - lo) * fr[k]
            err = _quant_err(x, m * f / qp, qn, qp)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_f = torch.where(better, f, best_f)
        width = (hi - lo) / (n_grid - 1)
        lo, hi = (best_f - width).clamp_min(1e-3), (best_f + width).clamp_max(1.0)
    power = (x ** 2).sum(1).clamp_min(1e-30)
    return m * best_f / qp, best_err / power


@torch.no_grad()
def calibrate_weight(q: LSQQuantizer, w: torch.Tensor, n_grid=100):
    W = w.detach().float()
    rows = W.reshape(W.shape[0], -1) if q.per_channel else W.reshape(1, -1)
    s, rel = mse_search(rows, q.qn, q.qp, n_grid)
    q.step.copy_(s.to(q.step.device))
    q.initialized.fill_(True)
    return s, rel


def _batches(data, normalizer, n_batches, device):
    for i, b in enumerate(data):
        if i >= n_batches:
            break
        x = b[0] if isinstance(b, (list, tuple)) else b
        x = x.to(device, non_blocking=True)
        if normalizer is not None and x.dtype == torch.uint8:
            x = normalizer(x)
        yield x


def _layer_label(model, name):
    if name.startswith("features."):
        return f"features[{name.split('.')[1]}]"
    return name


@torch.no_grad()
def calibrate_model(model, data, normalizer=None, n_batches: int = 16, device=None,
                    max_samples: int = 1 << 21, n_grid: int = 100, log=print):
    """Calibrate every LSQ step of `model` (in place). Returns a list of per-layer dicts."""
    device = device or next(model.parameters()).device
    mods = list(quant_modules(model))
    was_training = model.training
    enabled = {n: (m.input_quant.enabled, m.weight_quant.enabled) for n, m in mods}
    set_quant_enabled(model, False)
    model.eval()

    stats = {n: {"max": torch.zeros((), device=device), "zeros": 0, "numel": 0,
                 "ch_nz": None, "samples": [], "shape": None} for n, _ in mods}
    n_seen_batches = [0]

    def hook(name):
        def fn(mod, args):
            x = args[0].detach().float()
            st = stats[name]
            st["shape"] = tuple(x.shape[1:])
            st["max"] = torch.maximum(st["max"], x.abs().max())
            st["zeros"] += int((x == 0).sum())
            st["numel"] += x.numel()
            nz = (x != 0).float()
            nz = nz.transpose(0, 1).reshape(x.shape[1], -1).sum(1) if x.dim() >= 2 else nz.sum(0)
            st["ch_nz"] = nz if st["ch_nz"] is None else st["ch_nz"] + nz
            per_batch = max(1, max_samples // n_batches)
            flat = x.reshape(-1)
            if flat.numel() > per_batch:
                flat = flat[torch.randint(flat.numel(), (per_batch,), device=flat.device)]
            st["samples"].append(flat)
        return fn

    handles = [m.register_forward_pre_hook(hook(n)) for n, m in mods]
    try:
        for x in _batches(data, normalizer, n_batches, device):
            model(x)
            n_seen_batches[0] += 1
    finally:
        for h in handles:
            h.remove()

    results = []
    header = (f"{'layer':<14}{'in shape':<14}{'zero%':>7}{'dead ch':>9}{'s_a':>10}{'clip':>9}"
              f"{'max':>9}{'aMSE%':>7}  {'w':<4}{'s_w mean':>10}{'s_w min':>10}{'s_w max':>10}{'wMSE%':>7}")
    log(f"calibration over {n_seen_batches[0]} batches (MSE grid search)")
    log(header)
    for name, m in mods:
        st = stats[name]
        samples = torch.cat(st["samples"]).reshape(1, -1)
        aq = m.input_quant
        s_a, rel_a = mse_search(samples, aq.qn, aq.qp, n_grid, max_abs=st["max"].reshape(1))
        aq.step.copy_(s_a.to(aq.step.device))
        aq.initialized.fill_(True)
        s_w, rel_w = calibrate_weight(m.weight_quant, m.weight, n_grid)

        positions = st["numel"] / st["ch_nz"].numel()
        ch_frac = st["ch_nz"] / positions
        dead = int((ch_frac < DEAD_FRAC).sum())
        zero_frac = st["zeros"] / max(st["numel"], 1)
        r = {"layer": _layer_label(model, name), "name": name, "in_shape": st["shape"],
             "zero_frac": zero_frac, "dead_channels": dead, "channels": int(ch_frac.numel()),
             "s_a": float(s_a), "clip": float(s_a) * aq.qp, "max": float(st["max"]),
             "act_rel_mse": float(rel_a), "w_per_channel": m.weight_quant.per_channel,
             "s_w_mean": float(s_w.mean()), "s_w_min": float(s_w.min()),
             "s_w_max": float(s_w.max()), "w_rel_mse": float(rel_w.mean()),
             "act_signed": aq.signed}
        results.append(r)
        flag = ""
        if zero_frac >= MOSTLY_ZERO:
            flag += "  <-- MOSTLY ZERO INPUT"
        if dead:
            flag += f"  <-- {dead}/{r['channels']} DEAD INPUT CHANNELS"
        log(f"{r['layer']:<14}{'x'.join(map(str, st['shape'])):<14}{100 * zero_frac:7.1f}"
            f"{dead:>5d}/{r['channels']:<3d}{r['s_a']:10.5f}{r['clip']:9.4f}{r['max']:9.3f}"
            f"{100 * r['act_rel_mse']:7.2f}  {'pc' if r['w_per_channel'] else 'pt':<4}"
            f"{r['s_w_mean']:10.6f}{r['s_w_min']:10.6f}{r['s_w_max']:10.6f}"
            f"{100 * r['w_rel_mse']:7.2f}{flag}")

    for n, m in mods:
        m.input_quant.enabled, m.weight_quant.enabled = enabled[n]
    model.train(was_training)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--key", default="model")
    ap.add_argument("--out", default=None, help="save calibrated checkpoint (quant=True) here")
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from .data import Normalizer, load_test_to_device, make_train_loader
    from .evaluate import evaluate
    from .models import load_model_from_ckpt

    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model_from_ckpt(args.ckpt, key=args.key, device=dev, quant=False)
    norm = Normalizer(dev)
    x, y = load_test_to_device(dev)
    fp_acc, _ = evaluate(model, x, y, norm, strict=True)
    loader = make_train_loader(args.batch_size, 4, False, persistent=False, seed=args.seed)
    res = calibrate_model(model, loader, norm, args.batches, dev)
    set_quant_enabled(model, True)
    q_acc, _ = evaluate(model, x, y, norm, strict=True)
    print(f"strict FP32 test acc: FP {fp_acc:.2f}%  ->  4-bit after calibration {q_acc:.2f}%")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "model_cfg": ck["model_cfg"], "quant": True,
                    "source": f"calibrated:{args.ckpt}", "epoch": 0, "acc": q_acc}, out)
        with open(out.with_suffix(".calib.json"), "w") as f:
            json.dump(res, f, indent=2)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
