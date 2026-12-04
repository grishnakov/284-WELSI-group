"""Widen the squeezed layer of a VGG student checkpoint (e.g. 8->8 to 16->16 channels).

    uv run python -m qvgg.widen --ckpt runs/fp_sq_lr05/best.pt --out runs/c16_init/widened_fp.pt \
        --channels 16 [--key model] [--bridge-scale 0.0] [--seed 0]

The squeezed conv features[s] (no BN) sits between the conv features[s-3] (+ BN [s-2], ReLU)
that produces its input and the conv features[s+2] that consumes its ReLU output. With C old
and N new channels the tool rewrites the model config (C, "SC" -> N, "SN") and builds the
wider state dict:

  * features[s-3].weight (and its per-channel weight step): old C rows copied, N-C new rows
    Kaiming-initialised (new weight steps get the mean of the old ones)
  * features[s-2] BN: old channels copied, new channels gamma=1, beta=0, mean=0, var=1
  * features[s].weight (N, N): old (C, C) block copied; new output rows Kaiming; the block
    new inputs -> old outputs is bridge_scale * Kaiming (0 by default)
  * features[s+2].weight (O, N): old input columns copied; new columns bridge_scale * Kaiming

With bridge_scale = 0 the old outputs never see the new channels, so the network computes
exactly the same function (checked on a random batch with quantization off, and also with it
on when the source checkpoint is calibrated). The output is a checkpoint `train.py --init`
loads strictly (its load_state_dict needs the new shapes).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from .models import build_model, pick_state
from .quant import QConv2d, all_initialized, set_quant_enabled


def widen_cfg(cfg: list, channels: int, sq_pos: int | None = None) -> tuple[list, int, int]:
    """Return (new cfg, position of the squeezed entry, old channel count)."""
    cfg = list(cfg)
    if sq_pos is None:
        sq_pos = next(i for i, v in enumerate(cfg) if isinstance(v, str) and v.startswith("S"))
    old = int(cfg[sq_pos][1:])
    prev = cfg[sq_pos - 1]
    if not isinstance(prev, int) or prev != old:
        raise ValueError(f"expected '{old}, S{old}' in the cfg, got {prev!r}, {cfg[sq_pos]!r}")
    if channels < old:
        raise ValueError(f"--channels {channels} < current {old}: only widening is supported")
    cfg[sq_pos - 1], cfg[sq_pos] = channels, f"S{channels}"
    return cfg, sq_pos, old


def _kaiming_like(t: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Kaiming normal (fan_out, relu) values for a conv weight of t's shape, as QVGG._init_weights."""
    fan_out = t.shape[0] * t[0, 0].numel()
    std = (2.0 / fan_out) ** 0.5
    return torch.randn(t.shape, generator=gen, dtype=t.dtype) * std


@torch.no_grad()
def widen_state(old_sd: dict, old_cfg: dict, channels: int, bridge_scale: float = 0.0,
                seed: int = 0) -> tuple[dict, dict, list[str]]:
    """Return (new model_cfg, new state dict, keys whose shape changed)."""
    new_vgg, _, old_c = widen_cfg(old_cfg["cfg"], channels)
    new_cfg = dict(old_cfg, cfg=new_vgg)
    old_model = build_model(old_cfg)
    old_model.load_state_dict(old_sd)
    s = old_model.squeezed_indices[0]
    feats = old_model.features
    assert isinstance(feats[s - 3], QConv2d) and isinstance(feats[s - 2], nn.BatchNorm2d), \
        "expected conv + BN + ReLU before the squeezed layer"
    assert isinstance(feats[s + 1], nn.ReLU) and isinstance(feats[s + 2], QConv2d), \
        "expected squeezed conv -> ReLU -> conv"
    torch.manual_seed(seed)                        # defaults of the new model (BN, steps)
    new_sd = build_model(new_cfg).state_dict()
    gen = torch.Generator().manual_seed(seed)
    pre, bn, sq, nxt = f"features.{s - 3}", f"features.{s - 2}", f"features.{s}", f"features.{s + 2}"
    C, N = old_c, channels

    changed = []
    for k, new in new_sd.items():
        old = old_sd[k]
        if old.shape == new.shape:
            new_sd[k] = old.clone()
            continue
        changed.append(k)
        if k == f"{pre}.weight":                                   # (N, Cin, 3, 3)
            w = _kaiming_like(new, gen)
            w[:C] = old
        elif k == f"{pre}.weight_quant.step":                      # (N,) per output channel
            w = torch.full_like(new, float(old.abs().mean()))
            w[:C] = old
        elif k in (f"{bn}.weight", f"{bn}.bias", f"{bn}.running_mean", f"{bn}.running_var"):
            w = {"weight": torch.ones_like(new), "bias": torch.zeros_like(new),
                 "running_mean": torch.zeros_like(new), "running_var": torch.ones_like(new)}[k.rsplit(".", 1)[1]]
            w[:C] = old
        elif k == f"{sq}.weight":                                  # (N, N, 3, 3)
            w = _kaiming_like(new, gen)                            # new output rows
            w[:C, C:] *= bridge_scale                              # new inputs -> old outputs
            w[:C, :C] = old
        elif k == f"{nxt}.weight":                                 # (O, N, 3, 3)
            w = _kaiming_like(new, gen) * bridge_scale
            w[:, :C] = old
        else:
            raise ValueError(f"unexpected shape change for {k}: {tuple(old.shape)} -> {tuple(new.shape)}")
        new_sd[k] = w
    expected = {f"{pre}.weight", f"{bn}.weight", f"{bn}.bias", f"{bn}.running_mean",
                f"{bn}.running_var", f"{sq}.weight", f"{nxt}.weight"}
    if f"{pre}.weight_quant.step" in new_sd and new_sd[f"{pre}.weight_quant.step"].numel() > 1:
        expected.add(f"{pre}.weight_quant.step")
    if N > C:
        assert set(changed) == expected, f"changed {sorted(changed)} != expected {sorted(expected)}"
    return new_cfg, new_sd, changed


@torch.no_grad()
def max_logit_diff(old_cfg, old_sd, new_cfg, new_sd, quant: bool, n: int = 8, seed: int = 0) -> float:
    """max |logits_old - logits_new| on a random float64 batch (eval mode)."""
    x = torch.randn(n, 3, 32, 32, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    outs = []
    for cfg, sd in ((old_cfg, old_sd), (new_cfg, new_sd)):
        m = build_model(cfg)
        m.load_state_dict(sd)
        set_quant_enabled(m, quant)
        outs.append(m.double().eval()(x))
    return (outs[0] - outs[1]).abs().max().item()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--channels", type=int, default=16)
    ap.add_argument("--key", default="model", help="state in --ckpt: model | ema")
    ap.add_argument("--bridge-scale", type=float, default=0.0,
                    help="scale (x Kaiming std) of the weights linking the new channels into the old "
                         "path: features[s] new inputs -> old outputs and features[s+2] new inputs. "
                         "0 keeps the function exactly")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=1e-9, help="max |logit diff| (float64) for bridge 0")
    args = ap.parse_args(argv)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    old_sd, used = pick_state(ck, args.key, args.ckpt)
    old_cfg = ck["model_cfg"]
    new_cfg, new_sd, changed = widen_state(old_sd, old_cfg, args.channels, args.bridge_scale, args.seed)
    build_model(new_cfg).load_state_dict(new_sd)          # strict, as train.py --init
    print(f"{args.ckpt} [{used}]: cfg {old_cfg['cfg']} -> {new_cfg['cfg']}")
    for k in changed:
        print(f"  widened {k}: {tuple(old_sd[k].shape)} -> {tuple(new_sd[k].shape)}")

    checks = [False]
    old_m = build_model(old_cfg)
    old_m.load_state_dict(old_sd)
    if all_initialized(old_m):
        checks.append(True)
    diffs = {}
    for q in checks:
        d = max_logit_diff(old_cfg, old_sd, new_cfg, new_sd, quant=q)
        diffs["quant_on" if q else "quant_off"] = d
        print(f"  max |logit diff| on a random float64 batch, quantization {'on' if q else 'off'}: {d:.3e}")
        if args.bridge_scale == 0.0:
            assert d <= args.tol, f"logits changed ({d:.3e} > {args.tol:g}) with --bridge-scale 0"

    out = {k: ck[k] for k in ("quant", "calibrated", "args", "epoch") if k in ck}
    out.update(model_cfg=new_cfg, model=new_sd,
               source=f"{args.ckpt} [{used}] widened to {args.channels} channels "
                      f"(bridge_scale={args.bridge_scale}, seed={args.seed})",
               widen={"channels": args.channels, "bridge_scale": args.bridge_scale, "seed": args.seed,
                      "changed": changed, "max_logit_diff": diffs})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
