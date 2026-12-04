"""Test-set evaluation.

    uv run python -m qvgg.evaluate --ckpt runs/<name>/last.pt [--key model|ema|all] [--tta] [--exact]

Strict FP32 by default: TF32 off, no autocast, model.eval(). For quantized students
`assert_all_4bit` (which also requires calibrated steps) is checked before evaluating.

--exact additionally runs the model in float64 with cuDNN/oneDNN disabled: every quantized
conv/FC then multiplies and accumulates small integers exactly, so the reported accuracy
does not depend on which (possibly Winograd/FFT) conv algorithm the GPU picks. Report the
exact number as the model's accuracy.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import time

import torch
import torch.nn.functional as F

from .data import Normalizer, load_test_to_device
from .models import load_model_from_ckpt
from .quant import assert_all_4bit, is_quant_enabled
from .utils import autocast_ctx, available_cpu_count, exact_fp64, strict_fp32, unwrap


@torch.no_grad()
def evaluate(model, x_test, y_test, normalizer, amp="none", tta=False, bs=1000,
             channels_last=False, strict=False):
    """Returns (top1 %, top1 with h-flip TTA % or None)."""
    was_training = model.training
    model.eval()
    correct = torch.zeros((), device=x_test.device)
    correct_tta = torch.zeros((), device=x_test.device)
    ctx = strict_fp32() if strict else contextlib.nullcontext()
    with ctx:
        for i in range(0, x_test.shape[0], bs):
            xb = normalizer(x_test[i:i + bs])
            if channels_last:
                xb = xb.contiguous(memory_format=torch.channels_last)
            yb = y_test[i:i + bs]
            with autocast_ctx(amp if not strict else "none"):
                out = model(xb).float()
                correct += (out.argmax(1) == yb).sum()
                if tta:
                    out2 = model(xb.flip(3)).float()
                    p = F.softmax(out, 1) + F.softmax(out2, 1)
                    correct_tta += (p.argmax(1) == yb).sum()
    model.train(was_training)
    n = x_test.shape[0]
    acc = 100.0 * correct.item() / n
    return acc, (100.0 * correct_tta.item() / n if tta else None)


@contextlib.contextmanager
def _restore_threads(n):
    try:
        yield
    finally:
        torch.set_num_threads(n)


def exact_device(pref: str = "auto") -> torch.device:
    # FP64 on the GB10 GPU (cuDNN off) measured ~2x slower than the 20-core CPU, so 'auto'
    # means CPU (which also leaves the GPU to training jobs).
    return torch.device("cpu" if pref == "auto" else pref)


@torch.no_grad()
def evaluate_exact(model, x_test, y_test, tta=False, bs=500, device="auto"):
    """Float64 evaluation of a copy of `model` (the input is normalised in float64 too).
    Returns (top1 %, TTA top1 % or None)."""
    dev = exact_device(device) if isinstance(device, str) else device
    m = copy.deepcopy(unwrap(model)).to(device=dev, dtype=torch.float64).eval()
    norm = Normalizer(dev)
    correct = correct_tta = 0
    # Inside train.py the DataLoader's pin-memory thread calls torch.set_num_threads(1),
    # which can leave the main process single-threaded (measured 10x slower): set it explicitly.
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(available_cpu_count())
    with exact_fp64(), _restore_threads(prev_threads):
        for i in range(0, x_test.shape[0], bs):
            xb = norm(x_test[i:i + bs].to(dev), dtype=torch.float64)
            yb = y_test[i:i + bs].to(dev)
            out = m(xb)
            correct += int((out.argmax(1) == yb).sum())
            if tta:
                p = F.softmax(out, 1) + F.softmax(m(xb.flip(3)), 1)
                correct_tta += int((p.argmax(1) == yb).sum())
    n = x_test.shape[0]
    return 100.0 * correct / n, (100.0 * correct_tta / n if tta else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--key", default="all", help="model | ema | all (every state present)")
    ap.add_argument("--tta", action="store_true", help="also report h-flip TTA accuracy")
    ap.add_argument("--exact", action="store_true", help="also evaluate in exact float64 mode")
    ap.add_argument("--exact-device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--quant", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--bs", type=int, default=500)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    keys = [k for k in ("model", "ema") if ckpt.get(k) is not None] if args.key == "all" else [args.key]
    quant = None if args.quant == "auto" else args.quant == "on"
    x, y = load_test_to_device(dev)
    norm = Normalizer(dev)
    print(f"checkpoint {args.ckpt}  epoch={ckpt.get('epoch')}  quant={ckpt.get('quant', False)}"
          f"  source={ckpt.get('source', '-')}")
    for k in keys:
        model, _ = load_model_from_ckpt(args.ckpt, key=k, device=dev, quant=quant)
        if is_quant_enabled(model):
            try:
                n = assert_all_4bit(model)
            except AssertionError as e:
                raise SystemExit(f"[{k}] refusing to evaluate: {e}")
            print(f"[{k}] assert_all_4bit OK ({n} quantized layers, calibrated)")
        acc, acc_tta = evaluate(model, x, y, norm, tta=args.tta, bs=args.bs, strict=True)
        msg = f"[{k}] strict FP32 test acc: {acc:.2f}%"
        if acc_tta is not None:
            msg += f"   (h-flip TTA: {acc_tta:.2f}%)"
        print(msg, flush=True)
        if args.exact:
            t0 = time.time()
            e_acc, e_tta = evaluate_exact(model, x, y, tta=args.tta, bs=args.bs,
                                          device=args.exact_device)
            msg = f"[{k}] EXACT float64 test acc: {e_acc:.2f}%"
            if e_tta is not None:
                msg += f"   (h-flip TTA: {e_tta:.2f}%)"
            print(msg + f"   [{time.time() - t0:.1f}s on {exact_device(args.exact_device)}]", flush=True)


if __name__ == "__main__":
    main()
