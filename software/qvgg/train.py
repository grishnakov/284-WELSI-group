"""One trainer for the WRN teacher, the FP VGG student and the 4-bit QAT student.

    uv run python -m qvgg.train --name <run> --model {wrn28_10,vgg16_sq,vgg16} [options]

Outputs go to runs/<name>/: args.json, log.csv, last.pt (every epoch, full state for
--resume), best.pt (best test accuracy; holds whichever of raw/EMA weights scored it).
"""
from __future__ import annotations

import argparse
import contextlib
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import (PROJECT_ROOT, Normalizer, cutout_, load_test_to_device, make_train_loader,
                   mix_batch)
from .evaluate import evaluate
from .models import build_model, load_model_from_ckpt, make_model_cfg, pick_state
from .quant import (LSQQuantizer, act_step_stats, all_initialized, assert_all_4bit,
                    is_quant_enabled, set_quant_enabled)
from .utils import (CSVLogger, ModelEMA, atomic_save, autocast_ctx, save_json, set_tf32,
                    unwrap)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = p.add_argument
    # run / model
    a("--name", required=True)
    a("--out-dir", default=str(PROJECT_ROOT / "runs"))
    a("--model", default="vgg16_sq", help="wrn28_10 | vgg16_sq | vgg16")
    a("--vgg-cfg", default=None, help="override, e.g. '64,64,M,...,8,S8,512,M,...' or a name")
    a("--w-per-channel", type=int, default=1, help="per-channel weight steps (squeezed layer is always per-tensor)")
    a("--dropout", type=float, default=0.0, help="WRN dropout")
    a("--quant", choices=["off", "on"], default="off")
    a("--init", default=None, help="checkpoint to initialise weights from (e.g. FP student -> QAT)")
    a("--init-key", default="model", help="state in --init checkpoint: model | ema")
    a("--calibrate", action="store_true", help="MSE step calibration after --init, before training")
    a("--calib-batches", type=int, default=16)
    a("--resume", action="store_true", help="resume from runs/<name>/last.pt if it exists")
    a("--overwrite", action="store_true",
      help="start fresh even if runs/<name>/last.pt exists (old log.csv is renamed)")
    a("--seed", type=int, default=0)
    # optimisation
    a("--epochs", type=int, default=200)
    a("--batch-size", type=int, default=128)
    a("--lr", type=float, default=0.1)
    a("--min-lr", type=float, default=0.0)
    a("--wd", type=float, default=5e-4)
    a("--no-bn-wd", action="store_true", help="exclude BN params and biases from weight decay")
    a("--momentum", type=float, default=0.9)
    a("--warmup-epochs", type=float, default=1.0)
    a("--label-smoothing", type=float, default=0.0)
    a("--grad-clip", type=float, default=0.0, help="clip grad norm (0 = off)")
    a("--sam-rho", type=float, default=0.0, help="SAM radius (0 = off); doubles step cost")
    a("--ema-decay", type=float, default=0.0, help="e.g. 0.999 (0 = off)")
    # augmentation
    a("--autoaugment", action="store_true")
    a("--cutout", type=int, default=0, help="Cutout square size (16 typical, 0 = off)")
    a("--pad-mode", default="reflect", choices=["reflect", "constant"])
    a("--mixup", type=float, default=0.0, help="Mixup alpha (0 = off)")
    a("--cutmix", type=float, default=0.0, help="CutMix alpha (0 = off)")
    a("--mix-prob", type=float, default=1.0, help="probability a batch is mixed")
    a("--mix-off-epochs", type=int, default=0, help="disable mixup/cutmix for the last N epochs")
    # distillation
    a("--teacher", default=None, help="teacher checkpoint (best.pt of a teacher run)")
    a("--teacher-key", default="model")
    a("--kd-T", type=float, default=4.0)
    a("--kd-alpha", type=float, default=0.7)
    # precision / speed
    a("--amp", choices=["none", "bf16"], default=None, help="default: bf16 if --quant off else none")
    a("--tf32", type=int, default=1)
    a("--channels-last", type=int, default=1)
    a("--compile", type=int, default=0, help="torch.compile the student (and teacher)")
    a("--workers", type=int, default=8)
    a("--limit-batches", type=int, default=0, help="smoke tests: batches per epoch")
    a("--eval-every", type=int, default=1)
    a("--stop-at-epoch", type=int, default=0,
      help="exit cleanly after this epoch (last.pt saved; schedule still follows --epochs), e.g. to "
           "relaunch with --resume --amp none for the last epochs (0 = off)")
    a("--final-eval", type=int, default=1,
      help="after the last epoch evaluate the final raw and EMA models (strict FP32, plus exact "
           "float64 for --quant on) and write summary.json")
    args = p.parse_args(argv)
    if args.amp is None:
        args.amp = "bf16" if args.quant == "off" else "none"
    if args.calibrate and args.quant != "on":
        p.error("--calibrate requires --quant on")
    if args.quant == "on" and not args.calibrate and not args.init and not args.resume:
        p.error("--quant on needs --calibrate (from an FP --init) or an --init checkpoint that is "
                "already a calibrated QAT checkpoint")
    return args


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def param_groups(model, wd, no_bn_wd):
    decay, no_decay, steps = [], [], []
    for mod in model.modules():
        for name, p in mod.named_parameters(recurse=False):
            if not p.requires_grad:
                continue
            if isinstance(mod, LSQQuantizer):
                steps.append(p)
            elif no_bn_wd and (p.ndim <= 1):
                no_decay.append(p)
            else:
                decay.append(p)
    groups = [{"params": decay, "weight_decay": wd, "name": "decay"},
              {"params": no_decay, "weight_decay": 0.0, "name": "no_decay"},
              {"params": steps, "weight_decay": 0.0, "name": "lsq_steps"}]
    return [g for g in groups if g["params"]]


def lr_at(step, total, warmup, base, min_lr):
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base - min_lr) * (1 + math.cos(math.pi * min(t, 1.0)))


@contextlib.contextmanager
def frozen_bn_stats(model):
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    saved = [m.momentum for m in bns]
    for m in bns:
        m.momentum = 0.0
    try:
        yield
    finally:
        for m, s in zip(bns, saved):
            m.momentum = s


def load_teacher(path, key, device, channels_last, compile_):
    t, ck = load_model_from_ckpt(path, key=key, device=device)
    t.eval()
    for p in t.parameters():
        p.requires_grad_(False)
    if channels_last:
        t = t.to(memory_format=torch.channels_last)
    if compile_:
        t = torch.compile(t)
    return t, ck


def main(argv=None):
    args = parse_args(argv)
    run_dir = Path(args.out_dir) / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    set_tf32(bool(args.tf32))
    seed_all(args.seed)
    quant = args.quant == "on"
    cl = torch.channels_last if args.channels_last else torch.contiguous_format

    # ---------------- model ----------------
    model_cfg = make_model_cfg(args.model, args.vgg_cfg, bool(args.w_per_channel), args.dropout)
    model = build_model(model_cfg, quant=quant).to(dev).to(memory_format=cl)
    n_params = sum(p.numel() for p in model.parameters())

    # ---------------- data ----------------
    loader = make_train_loader(args.batch_size, args.workers, args.autoaugment, args.pad_mode,
                               seed=args.seed)
    x_test, y_test = load_test_to_device(dev)
    norm = Normalizer(dev)
    steps_per_epoch = min(len(loader), args.limit_batches) if args.limit_batches else len(loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)

    optimizer = torch.optim.SGD(param_groups(model, args.wd, args.no_bn_wd), lr=args.lr,
                                momentum=args.momentum, nesterov=args.momentum > 0)

    start_epoch, step, best_acc, best_epoch = 0, 0, -1.0, -1
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    resumed = args.resume and last_path.exists()
    if not resumed and last_path.exists():
        if not args.overwrite:
            raise SystemExit(f"{last_path} exists: pass --resume to continue it or --overwrite "
                             "to start a fresh run in the same directory")
    if not resumed and (run_dir / "log.csv").exists():  # never mix logs of two runs
        os.replace(run_dir / "log.csv", run_dir / f"log.csv.old-{int(time.time())}")
    ema = None

    if resumed:
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if args.ema_decay > 0:
            ema = ModelEMA(model, args.ema_decay)
            if ck.get("ema_state") is not None:
                ema.load_state_dict(ck["ema_state"])
        start_epoch, step = ck["epoch"], ck["step"]
        best_acc, best_epoch = ck.get("best_acc", -1.0), ck.get("best_epoch", -1)
        if "rng" in ck:
            torch.set_rng_state(ck["rng"]["torch"])
            torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
            np.random.set_state(ck["rng"]["numpy"])
            random.setstate(ck["rng"]["python"])
        print(f"resumed from {last_path} at epoch {start_epoch} (step {step}, best {best_acc:.2f})")
    else:
        if args.init:
            ck = torch.load(args.init, map_location="cpu", weights_only=False)
            sd, used = pick_state(ck, args.init_key, args.init)
            model.load_state_dict(sd)
            print(f"initialised from {args.init} [{used}]")
            if quant and not args.calibrate and not (ck.get("quant") and all_initialized(model)):
                raise SystemExit(f"--quant on: {args.init} is not a calibrated QAT checkpoint; "
                                 "add --calibrate")
        if quant:
            if args.calibrate:
                from .calibrate import calibrate_model
                calib = calibrate_model(model, make_train_loader(args.batch_size, 4, False,
                                                                 args.pad_mode, persistent=False,
                                                                 seed=args.seed),
                                        norm, n_batches=args.calib_batches, device=dev)
                save_json(calib, run_dir / "calibration.json")
                set_quant_enabled(model, False)
                fp_acc, _ = evaluate(model, x_test, y_test, norm, strict=True)
                set_quant_enabled(model, True)
                q_acc, _ = evaluate(model, x_test, y_test, norm, strict=True)
                print(f"strict FP32 test acc: init FP {fp_acc:.2f}% -> 4-bit calibrated "
                      f"{q_acc:.2f}%", flush=True)
            elif not all_initialized(model):
                raise SystemExit("--quant on but the steps are not calibrated; add --calibrate")
        if args.ema_decay > 0:
            ema = ModelEMA(model, args.ema_decay)
    if quant:
        if not all_initialized(model):
            raise SystemExit(f"--quant on: model steps are not calibrated ({last_path if resumed else args.init})")
        assert_all_4bit(model)

    teacher = None
    if args.teacher:
        teacher, tck = load_teacher(args.teacher, args.teacher_key, dev, args.channels_last,
                                    args.compile)
        print(f"teacher: {args.teacher} ({tck['model_cfg']['arch']})")
    train_model = torch.compile(model) if args.compile else model

    save_json(vars(args) | {"model_cfg": model_cfg, "n_params": n_params}, run_dir / "args.json")
    fields = ["epoch", "lr", "train_loss", "train_acc", "test_acc", "test_acc_ema", "best_acc",
              "epoch_time", "train_time", "act_step_mean", "w_step_mean"]
    logger = CSVLogger(run_dir / "log.csv", fields)
    print(f"run {args.name}: {args.model} quant={quant} params={n_params/1e6:.2f}M amp={args.amp} "
          f"tf32={args.tf32} steps/epoch={steps_per_epoch} epochs={args.epochs}"
          f" teacher={'yes' if teacher is not None else 'no'} ema={args.ema_decay}", flush=True)

    eval_amp = "none" if quant else args.amp
    use_mix = args.mixup > 0 or args.cutmix > 0

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        model.train()
        loader.generator.manual_seed(args.seed * 100003 + epoch)
        mix_on = use_mix and epoch < args.epochs - args.mix_off_epochs
        loss_sum = torch.zeros((), device=dev)
        correct_sum = torch.zeros((), device=dev)
        n_seen = 0
        for i, (xb, yb) in enumerate(loader):
            if i >= steps_per_epoch:
                break
            lr = lr_at(step, total_steps, warmup_steps, args.lr, args.min_lr)
            for g in optimizer.param_groups:
                g["lr"] = lr
            xb = norm(xb.to(dev, non_blocking=True))
            yb = yb.to(dev, non_blocking=True)
            if args.cutout:
                cutout_(xb, args.cutout)
            if mix_on:
                xb, ya, yb2, lam = mix_batch(xb, yb, args.mixup, args.cutmix, args.mix_prob)
            else:
                ya, yb2, lam = yb, yb, 1.0
            xb = xb.contiguous(memory_format=cl)

            t_logits = None
            if teacher is not None:
                with torch.no_grad(), autocast_ctx("bf16"):
                    t_logits = teacher(xb).float()

            def compute_loss():
                with autocast_ctx(args.amp):
                    out = train_model(xb)
                out = out.float()
                ce = F.cross_entropy(out, ya, label_smoothing=args.label_smoothing)
                if lam < 1.0:
                    ce = lam * ce + (1 - lam) * F.cross_entropy(out, yb2,
                                                                label_smoothing=args.label_smoothing)
                if t_logits is not None:
                    T = args.kd_T
                    kd = F.kl_div(F.log_softmax(out / T, 1), F.log_softmax(t_logits / T, 1),
                                  reduction="batchmean", log_target=True) * (T * T)
                    loss = (1 - args.kd_alpha) * ce + args.kd_alpha * kd
                else:
                    loss = ce
                return loss, out

            loss, out = compute_loss()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.sam_rho > 0:
                # SAM (Foret et al. 2021): ascend to w + rho * g/||g||, take the gradient
                # there, restore w, step. BN running stats are frozen for the 2nd pass.
                params = [p for g in optimizer.param_groups if g["name"] != "lsq_steps"
                          for p in g["params"] if p.grad is not None]
                with torch.no_grad():
                    gnorm = torch.linalg.vector_norm(
                        torch.stack([torch.linalg.vector_norm(p.grad) for p in params]))
                    scale = args.sam_rho / (gnorm + 1e-12)
                    eps = [p.grad * scale for p in params]
                    torch._foreach_add_(params, eps)
                optimizer.zero_grad(set_to_none=True)
                with frozen_bn_stats(model):
                    loss2, _ = compute_loss()
                loss2.backward()
                with torch.no_grad():
                    torch._foreach_sub_(params, eps)
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            if ema is not None:
                ema.update(model)
            step += 1

            with torch.no_grad():
                bs = yb.shape[0]
                pred = out.argmax(1)
                c = (pred == ya).float().sum()
                if lam < 1.0:
                    c = lam * c + (1 - lam) * (pred == yb2).float().sum()
                loss_sum += loss.detach() * bs
                correct_sum += c
                n_seen += bs
        torch.cuda.synchronize()
        train_time = time.time() - t0

        row = {"epoch": epoch + 1, "lr": f"{lr:.6f}",
               "train_loss": f"{loss_sum.item() / n_seen:.4f}",
               "train_acc": f"{100 * correct_sum.item() / n_seen:.2f}"}
        do_eval = (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs
        acc = acc_ema = None
        if do_eval:
            acc, _ = evaluate(train_model, x_test, y_test, norm, amp=eval_amp,
                              channels_last=bool(args.channels_last), strict=quant)
            row["test_acc"] = f"{acc:.2f}"
            if ema is not None:
                acc_ema, _ = evaluate(ema.module, x_test, y_test, norm, amp=eval_amp,
                                      channels_last=bool(args.channels_last), strict=quant)
                row["test_acc_ema"] = f"{acc_ema:.2f}"
        if quant:
            a_s, w_s = act_step_stats(model)
            row["act_step_mean"], row["w_step_mean"] = f"{a_s:.5f}", f"{w_s:.6f}"

        common = {"model_cfg": model_cfg, "quant": quant, "args": vars(args),
                  "calibrated": bool(quant and all_initialized(model))}
        if do_eval:
            cand = [(acc, "raw")] + ([(acc_ema, "ema")] if acc_ema is not None else [])
            top, src = max(cand, key=lambda t: t[0])
            if top > best_acc:
                best_acc, best_epoch = top, epoch + 1
                sd = model.state_dict() if src == "raw" else ema.module.state_dict()
                atomic_save(common | {"model": sd, "epoch": epoch + 1, "acc": top, "source": src},
                            best_path)
        row["best_acc"] = f"{best_acc:.2f}"
        atomic_save(common | {
            "model": model.state_dict(),
            "ema": ema.module.state_dict() if ema is not None else None,
            "ema_state": ema.state_dict() if ema is not None else None,
            "optimizer": optimizer.state_dict(), "epoch": epoch + 1, "step": step,
            "best_acc": best_acc, "best_epoch": best_epoch,
            "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                    "numpy": np.random.get_state(), "python": random.getstate()},
        }, last_path)
        epoch_time = time.time() - t0
        row["epoch_time"], row["train_time"] = f"{epoch_time:.1f}", f"{train_time:.1f}"
        logger.log(row)

        msg = (f"ep {epoch + 1:3d}/{args.epochs} | lr {lr:.4f} | loss {row['train_loss']} | "
               f"train {row['train_acc']:>6}")
        if acc is not None:
            msg += f" | test {acc:6.2f}"
        if acc_ema is not None:
            msg += f" | ema {acc_ema:6.2f}"
        msg += f" | best {best_acc:6.2f} (ep {best_epoch})"
        if quant:
            msg += f" | s_a {row['act_step_mean']} s_w {row['w_step_mean']}"
        msg += f" | {train_time:.1f}s train, {epoch_time:.1f}s total"
        print(msg, flush=True)
        if args.stop_at_epoch and epoch + 1 >= args.stop_at_epoch and epoch + 1 < args.epochs:
            print(f"stopping after epoch {epoch + 1} (--stop-at-epoch); resume with --resume")
            return

    print(f"done. best test acc {best_acc:.2f}% at epoch {best_epoch}; checkpoints in {run_dir}")
    if args.final_eval:
        final_evaluation(model, ema, quant, x_test, y_test, norm, run_dir, args,
                         best=(best_acc, best_epoch))


def final_evaluation(model, ema, quant, x_test, y_test, norm, run_dir, args, best):
    """Evaluate the *last-epoch* raw and EMA models (the primary, unbiased numbers; best.pt is
    selected on the test set) and write summary.json."""
    from .evaluate import evaluate_exact
    summary = {"name": args.name, "epochs": args.epochs, "quant": quant,
               "last_pt": str(run_dir / "last.pt"),
               "best_acc_selected_on_test": best[0], "best_epoch": best[1]}
    for tag, m in (("raw", model), ("ema", ema.module if ema is not None else None)):
        if m is None:
            continue
        if quant:
            assert_all_4bit(m)
        acc, tta = evaluate(m, x_test, y_test, norm, tta=True, strict=True)
        summary[f"last_{tag}_strict_fp32"], summary[f"last_{tag}_strict_fp32_tta"] = acc, tta
        line = f"final [{tag}] strict FP32 {acc:.2f}% (TTA {tta:.2f}%)"
        if quant:
            t0 = time.time()
            e, e_tta = evaluate_exact(m, x_test, y_test, tta=True)
            summary[f"last_{tag}_exact"], summary[f"last_{tag}_exact_tta"] = e, e_tta
            line += f" | EXACT float64 {e:.2f}% (TTA {e_tta:.2f}%) [{time.time() - t0:.0f}s]"
        print(line, flush=True)
    save_json(summary, run_dir / "summary.json")
    print(f"wrote {run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
