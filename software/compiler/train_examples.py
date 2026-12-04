"""QAT training of the example models (compiler/models.py) on CIFAR-10.

    PYTHONPATH=. .venv/bin/python -m compiler.train_examples [--models lenet16,mlp] [--fp-epochs 150]
        [--qat-epochs 50] [--device cuda] [--data DIR] [--val 5000]

The committed checkpoints use the defaults (150 + 50 epochs, about 4 to 7 minutes per model on
the GPU, one process per model). --val N trains on the first 50000-N training images and reports
on the last N instead of the test set (for choosing settings; nothing is saved). The reported
accuracies are those of the last epoch.

Per model: float training (quantization off) -> MSE step calibration (qvgg.calibrate) ->
LSQ QAT (quantization on). The whole training set lives on the device as uint8; random crop
(pad 4, reflect) and horizontal flip run batched there, then models.prepare. Saves
compiler/checkpoints/<name>.pt with the state dict and the accuracies:
  fp_acc   float model before QAT (strict FP32)
  calib_acc  the 4-bit model right after calibration, before QAT
  qat_acc  the 4-bit fake-quant torch model (strict FP32)
  int_acc  the integer pipeline: frontend.from_torch + reference.run + host logits
  agree    % of test images where the integer pipeline and the torch model predict the same class
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from qvgg.calibrate import calibrate_model
from qvgg.data import load_cifar10
from qvgg.quant import set_quant_enabled
from qvgg.train import param_groups
from qvgg.utils import set_tf32, strict_fp32

from . import frontend, models, reference
from .run import data_root as run_data_root


def augment(xb: torch.Tensor) -> torch.Tensor:
    """uint8 [N, 3, 32, 32]: random crop with 4-pixel reflect padding, random h-flip."""
    n = xb.shape[0]
    xp = F.pad(xb.float(), (4, 4, 4, 4), mode="reflect")
    oy = torch.randint(0, 9, (n,), device=xb.device)
    ox = torch.randint(0, 9, (n,), device=xb.device)
    ar = torch.arange(32, device=xb.device)
    rows = (oy[:, None] + ar)[:, None, :, None]
    cols = (ox[:, None] + ar)
    flip = torch.rand(n, device=xb.device) < 0.5
    cols = torch.where(flip[:, None], cols.flip(1), cols)[:, None, None, :]
    out = xp[torch.arange(n, device=xb.device)[:, None, None, None],
             torch.arange(3, device=xb.device)[None, :, None, None], rows, cols]
    return out.round().to(torch.uint8)


@torch.no_grad()
def accuracy(model, sp, x, y, bs=1000) -> float:
    model.eval()
    correct = 0
    with strict_fp32():
        for i in range(0, x.shape[0], bs):
            correct += int((model(models.prepare(sp, x[i:i + bs])).argmax(1) == y[i:i + bs]).sum())
    return 100.0 * correct / x.shape[0]


@torch.no_grad()
def torch_predictions(model, sp, x, bs=1000) -> np.ndarray:
    model.eval()
    out = []
    with strict_fp32():
        for i in range(0, x.shape[0], bs):
            out.append(model(models.prepare(sp, x[i:i + bs])).argmax(1).cpu())
    return torch.cat(out).numpy()


def integer_predictions(model_cpu, sp, x_cpu, bs=500) -> np.ndarray:
    g = frontend.from_torch(model_cpu, sp.input_shape, sp.name)
    preds = []
    for i in range(0, x_cpu.shape[0], bs):
        codes = frontend.input_codes(model_cpu, models.prepare(sp, x_cpu[i:i + bs]))
        preds.append(reference.logits(g, reference.run(g, codes, psum_bw=24)).argmax(1))
    return np.concatenate(preds)


def train_phase(model, sp, xtr, ytr, epochs, lr, wd, bs, log, tag, label_smoothing=0.0):
    groups = param_groups(model, wd, no_bn_wd=True)
    opt = torch.optim.SGD(groups, lr=lr, momentum=0.9, nesterov=True)
    steps_per_epoch = xtr.shape[0] // bs
    total, warm = epochs * steps_per_epoch, steps_per_epoch
    step = 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(xtr.shape[0], device=xtr.device)
        tot_loss = 0.0
        for k in range(steps_per_epoch):
            idx = perm[k * bs:(k + 1) * bs]
            cur = lr * (step + 1) / warm if step < warm else \
                0.5 * lr * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for gr in opt.param_groups:
                gr["lr"] = cur
            xb = models.prepare(sp, augment(xtr[idx]))
            loss = F.cross_entropy(model(xb), ytr[idx], label_smoothing=label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_loss += loss.item()
            step += 1
        if (ep + 1) % 5 == 0 or ep + 1 == epochs:
            log(f"  {tag} epoch {ep + 1}/{epochs} loss {tot_loss / steps_per_epoch:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(models.REGISTRY))
    ap.add_argument("--fp-epochs", type=int, default=150)
    ap.add_argument("--qat-epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--qat-lr", type=float, default=0.01)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--data", default=None,
                    help="directory holding cifar-10-batches-py (default $W284_CIFAR_ROOT, else software/data)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--val", type=int, default=0,
                    help="hold out the last N training images and evaluate on them instead of the test set "
                         "(for choosing settings without looking at the test set; implies --no-save)")
    args = ap.parse_args()
    dev = torch.device(args.device)
    set_tf32(False)

    root = run_data_root(args.data)
    xtr, ytr = load_cifar10(True, root)
    xte, yte = load_cifar10(False, root)
    if args.val > 0:
        xte, yte = xtr[-args.val:], ytr[-args.val:]
        xtr, ytr = xtr[:-args.val], ytr[:-args.val]
        args.no_save = True
        print(f"validation split: {xtr.shape[0]} train / {xte.shape[0]} held-out training images (not the test set)")
    xtr = torch.from_numpy(xtr).permute(0, 3, 1, 2).contiguous().to(dev)
    ytr = torch.from_numpy(ytr).to(dev)
    xte_cpu = torch.from_numpy(xte).permute(0, 3, 1, 2).contiguous()
    yte_cpu = torch.from_numpy(yte)
    xte, yte = xte_cpu.to(dev), yte_cpu.to(dev)
    models.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.models.split(","):
        sp = models.spec(name)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        t0 = time.time()
        model = models.build(name, quant=False).to(dev)
        print(f"== {name}: {sum(p.numel() for p in model.parameters())} parameters, device {dev}")
        train_phase(model, sp, xtr, ytr, args.fp_epochs, args.lr, args.wd, args.bs, print, "fp",
                    args.label_smoothing)
        fp_acc = accuracy(model, sp, xte, yte)
        calib = [models.prepare(sp, xtr[i * args.bs:(i + 1) * args.bs]) for i in range(16)]
        calibrate_model(model, calib, n_batches=len(calib), device=dev, log=lambda *a: None)
        set_quant_enabled(model, True)
        cal_acc = accuracy(model, sp, xte, yte)
        print(f"  fp {fp_acc:.2f}%  calibrated 4-bit {cal_acc:.2f}%")
        train_phase(model, sp, xtr, ytr, args.qat_epochs, args.qat_lr, args.wd, args.bs, print, "qat",
                    args.label_smoothing)
        qat_acc = accuracy(model, sp, xte, yte)
        train_s = time.time() - t0
        model_cpu = model.cpu().eval()
        p_torch = torch_predictions(model_cpu, sp, xte_cpu)
        p_int = integer_predictions(model_cpu, sp, xte_cpu)
        int_acc = 100.0 * float((p_int == yte_cpu.numpy()).mean())
        agree = 100.0 * float((p_int == p_torch).mean())
        g = frontend.from_torch(model_cpu, sp.input_shape, name)
        passes = sum(r["passes"] for r in frontend.array_passes(g))
        row = dict(name=name, fp_acc=fp_acc, calib_acc=cal_acc, qat_acc=qat_acc, int_acc=int_acc,
                   agree=agree, passes=passes, train_seconds=round(train_s, 1), device=str(dev),
                   fp_epochs=args.fp_epochs, qat_epochs=args.qat_epochs, seed=args.seed,
                   bs=args.bs, lr=args.lr, qat_lr=args.qat_lr, wd=args.wd, label_smoothing=args.label_smoothing,
                   params=sum(p.numel() for p in model_cpu.parameters()))
        rows.append(row)
        print(f"  qat {qat_acc:.2f}%  integer {int_acc:.2f}%  same prediction {agree:.2f}%  "
              f"passes {passes}  {train_s:.0f}s")
        if not args.no_save:
            torch.save({"name": name, "model": model_cpu.state_dict(), "input_shape": sp.input_shape,
                        "prep": sp.prep, **{k: v for k, v in row.items() if k != "name"}},
                       models.ckpt_path(name))
    print("\n| model | params | fp % | 4-bit torch % | integer % | same pred % | passes | train s |")
    for r in rows:
        print(f"| {r['name']} | {r['params']} | {r['fp_acc']:.2f} | {r['qat_acc']:.2f} | {r['int_acc']:.2f} "
              f"| {r['agree']:.2f} | {r['passes']} | {r['train_seconds']} |")


if __name__ == "__main__":
    main()
