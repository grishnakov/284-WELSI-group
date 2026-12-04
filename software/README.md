# Software (Part 1): fully 4-bit squeezed VGG16 on CIFAR-10

This code reproduces our final model:
- **Network:** VGG16 on CIFAR-10 with every weight layer (13 convs + FC) at **4-bit weights / 4-bit inputs**, trained with LSQ quantization-aware training.
- **Squeezed layer:** the 8→8 conv is at `features[27]`, with no BatchNorm after it. This is the layer mapped onto the 8×8 systolic array.
- **Accuracy:** **95.71%** test accuracy (exact integer-arithmetic evaluation, last epoch).
- **Hardware check:** `psum_recovered` matches the next layer's pre-hooked input with error 0.

Full results and ablations: [`final/RESULTS.md`](final/RESULTS.md).

## Reproduce
Requires [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU. Run from `software/`:
```bash
uv sync
uv run pytest -q     # 35 tests: 4-bit compliance, LSQ gradients, integer equivalence, psum check
./reproduce.sh       # ~6 GPU-hours on one NVIDIA GB10; CIFAR-10 downloads to data/ on first use
```
`reproduce.sh` is safe to re-run: finished stages are skipped, and interrupted ones resume from `runs/<name>/last.pt`.

| Stage | Run | What | Result |
|---|---|---|---|
| 1 | `teacher_wrn28_10` | WideResNet-28-10, full precision, 200 ep. **Training-only teacher; not part of the delivered model.** | ~97.4% |
| 2 | `fp_sq_lr05` | Squeezed VGG16, full precision, 300 ep (AutoAugment + Cutout + EMA) | ~95.7% |
| 3 | `qat_wrnkd_a10` | 4-bit LSQ QAT from stage 2: MSE-calibrated steps, distillation from stage 1 (T=4, pure KD), 300 ep, bf16 then FP32 for the last 15 | 95.71% (EMA) |
| 4 | export | EMA weights → `final/vgg16_sq_4b.pt`; exact eval; psum check; hardware vectors → `../hardware/model_export/` | — |

Each run writes `runs/<name>/`: `args.json` (the exact arguments), `log.csv` (per-epoch metrics), `last.pt`, `best.pt` and `summary.json` (final-epoch accuracies). Report `last_*_exact` from `summary.json`. `best.pt` is selected on the test set, so its accuracy is optimistically biased.

## Code
| File | Purpose |
|---|---|
| `qvgg/quant.py` | LSQ quantizer, `QConv2d` / `QLinear` (input quantized inside `forward`), integer views (`weight_int`, `input_int`), `assert_all_4bit` |
| `qvgg/models.py` | squeezed VGG16 (`features[24..29]` = conv 256→8, BN, ReLU, **conv 8→8**, ReLU, conv 8→512) and the WRN-28-10 teacher |
| `qvgg/data.py` | CIFAR-10 loading, AutoAugment on CPU workers, normalization/Cutout on GPU |
| `qvgg/train.py` | one trainer for all three stages: SGD + warmup/cosine, KD, EMA, resume, `--stop-at-epoch` |
| `qvgg/calibrate.py` | MSE grid-search step calibration (`--calibrate`) |
| `qvgg/evaluate.py` | strict-FP32 and **exact float64** evaluation, optional flip-TTA |
| `qvgg/recover_psum.py` | squeezed-layer check (`psum_recovered` vs `features[29]` pre-hook) and hardware export |
| `qvgg/utils.py` | EMA, precision control, checkpoint/CSV helpers |
| `tests/` | pytest suite |

## Notes
- **Exact evaluation:** `evaluate.py --exact` runs the model in float64 with cuDNN disabled, so every integer product and sum is exact. That is the reported number. GPU FP32 conv algorithms (Winograd/FFT) can be off by about 0.1%.
- **Precision during QAT:** bf16 is about 1.45× faster than FP32+TF32. Products of the 4-bit operands are exact in bf16, but conv outputs and BN are rounded. That's why the final 15 epochs run in FP32.
- **Hardware export (`../hardware/model_export/`):** `x_int` [8][4][4] (0..15) and its zero-padded [8][6][6] version, `w_int` [8][8][3][3] (−8..7), `psum_int` / `psum_relu_int` [8][4][4], per-tap `psum_kij` [9][8][6][6], and `scales.json` (s_x, s_w, checkpoint SHA-256).
- **Bitwise reproducibility:** results will match ours closely but not bitwise. Data-loader worker RNG and GPU kernels are not deterministic, so expect about ±0.1%. Our original stage 3 was also launched with `--epochs 200` and extended to 300 at epoch 3, which changes the learning-rate schedule negligibly.
