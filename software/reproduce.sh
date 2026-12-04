#!/usr/bin/env bash
# Reproduce the final fully 4-bit squeezed VGG16 (95.71% exact test accuracy on CIFAR-10).
#
#   1. teacher_wrn28_10  WRN-28-10 teacher, full precision (training-only, ~97.4%)
#   2. fp_sq_lr05        squeezed VGG16, full precision (~95.7%), the QAT starting point
#   3. qat_wrnkd_a10     4-bit LSQ QAT from (2), distilled from (1); bf16 to epoch 285, FP32 after
#   4. export            EMA weights -> final/vgg16_sq_4b.pt, exact eval, psum_recovered check,
#                        hardware vectors -> ../hardware/model_export/
#
# Safe to re-run: finished stages are skipped, interrupted ones resume from runs/<name>/last.pt.
# Roughly 6 GPU-hours on one NVIDIA GB10 (teacher ~2.8 h, FP student ~0.5 h, QAT ~2.5 h).
set -euo pipefail
cd "$(dirname "$0")"

train() {  # train <name> <args...>: skip if finished, resume if interrupted
  local name=$1; shift
  if [ -f "runs/$name/summary.json" ]; then echo "== $name: done, skipping"; return; fi
  local resume=(); [ -f "runs/$name/last.pt" ] && resume=(--resume)
  echo "== $name"
  uv run python -m qvgg.train --name "$name" "$@" "${resume[@]}"
}

COMMON=(--batch-size 128 --autoaugment --cutout 16 --ema-decay 0.9995)

# 1. Teacher (full precision, training-only)
train teacher_wrn28_10 --model wrn28_10 "${COMMON[@]}" \
  --epochs 200 --lr 0.1 --wd 5e-4 --warmup-epochs 1 --compile 1 --seed 0

# 2. Full-precision squeezed VGG16
train fp_sq_lr05 --model vgg16_sq "${COMMON[@]}" \
  --epochs 300 --lr 0.05 --wd 5e-4 --warmup-epochs 5 --seed 1

# 3. 4-bit QAT with KD from the teacher: bf16 for epochs 1-285, then FP32 (+TF32) for 286-300
QAT=(--model vgg16_sq "${COMMON[@]}" --quant on --init runs/fp_sq_lr05/best.pt --calibrate
     --epochs 300 --lr 0.01 --wd 5e-4 --warmup-epochs 1
     --teacher runs/teacher_wrn28_10/best.pt --kd-T 4 --kd-alpha 1.0 --compile 1 --seed 22)
last_epoch=$(tail -n 1 runs/qat_wrnkd_a10/log.csv 2>/dev/null | cut -d, -f1 || true)
if [ ! -f runs/qat_wrnkd_a10/summary.json ] && { ! [[ "$last_epoch" =~ ^[0-9]+$ ]] || [ "$last_epoch" -lt 285 ]; }; then
  train qat_wrnkd_a10 "${QAT[@]}" --amp bf16 --stop-at-epoch 285
fi
train qat_wrnkd_a10 "${QAT[@]}" --amp none

# 4. Export the EMA weights, evaluate exactly, verify the squeezed layer, write hardware vectors
mkdir -p final
uv run python - <<'EOF'
import hashlib, torch
src = "runs/qat_wrnkd_a10/last.pt"
c = torch.load(src, map_location="cpu", weights_only=False)
out = {k: c[k] for k in ("model_cfg", "quant", "calibrated", "args", "epoch")}
out["model"], out["source"] = c["ema"], f"{src} [ema], epoch {c['epoch']}"
torch.save(out, "final/vgg16_sq_4b.pt")
print("final/vgg16_sq_4b.pt sha256", hashlib.sha256(open("final/vgg16_sq_4b.pt", "rb").read()).hexdigest())
EOF
uv run python -m qvgg.evaluate --ckpt final/vgg16_sq_4b.pt --exact --tta | tee final/eval.txt
uv run python -m qvgg.recover_psum --ckpt final/vgg16_sq_4b.pt --image-index 0 --batch 1000 | tee final/recover_psum.txt
