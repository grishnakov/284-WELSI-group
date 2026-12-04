# Part 1 Results: Fully 4-bit Squeezed VGG16 on CIFAR-10

## Final model

| | |
|---|---|
| **Final model** | `final/vgg16_sq_4b.pt` (EMA weights of run `qat_wrnkd_a10`, epoch 300/300), SHA-256 `62c5f52d…b41b9` |
| **Test accuracy** | **95.71%** (exact float64 integer-arithmetic evaluation, last epoch, no TTA) |
| with horizontal-flip TTA | 96.11% (reported separately; 2× inference cost) |
| Precision | **All 14 weight layers 4-bit**: 13 convs + FC, 4-bit weights (signed, [-8, 7]) and 4-bit inputs (unsigned [0, 15]; the first conv's normalized-image input is signed [-8, 7]). `assert_all_4bit` passes. |
| Squeezed layer | `features[27]` = QConv2d(8→8, 3×3), per-tensor scales, no bias, **no BatchNorm after it** → ReLU `[28]` → `features[29]` |
| psum_recovered vs `features[29]` pre-hook | **mean abs error 0.0** in exact float64; 2.7e-8 (max 3.0e-7) in strict FP32 over 1000 test images. Requirement: < 1e-5 (handout); < 1e-3 (rubric). |
| Integer ranges | x_int ∈ [0, 15], w_int ∈ [-8, 7], max \|psum_int\| = 1133 (fits 16-bit psum) |
| Scales (`../hardware/model_export/scales.json`) | s_x = 0.11532307, s_w = 0.042972192 |

The handout target is above 90%. The final last-epoch result is 95.71%; horizontal-flip TTA raises it to 96.11% at twice the inference cost.

## Training ablation

| Stage | Accuracy (last epoch) | Δ |
|---|---|---|
| Squeezed VGG16, full precision, 300 ep, AutoAugment + Cutout + EMA | 95.72% (EMA) | baseline |
| → 4-bit LSQ QAT, calibrated init, **no training yet** | 91.2% | −4.5 (raw quantization cost) |
| → + 60 ep QAT, self-distillation from the FP model | 95.26% | recovers almost all of it |
| → + 200 ep QAT, self-distillation | 95.35 / 95.42% (raw / EMA) | longer QAT alone: +0.1 |
| → + **WRN-28-10 teacher** (97.4%, training-only) KD, 300 ep | **95.63 / 95.71%** | **+0.3 from the strong teacher** |
| Alternative: WRN-distill the FP student first (95.97%), then QAT + WRN-KD 180 ep | 95.69 / 95.64% | about the same |

The total cost of making the *entire* network 4-bit, compared with the FP squeezed model, is **≈ 0.0–0.1%**: 95.72 FP vs 95.71 4-bit, with KD making up the difference.

## Other experiments
- **QAT hyperparameters:** lr 0.003 / 0.01 / 0.02, wd 1e-4 vs 5e-4, and KD α 0.7 vs 1.0 all landed within ~0.2% of each other (60-epoch sweep). lr 0.01 / wd 5e-4 was marginally best.
- **BN re-estimation after QAT hurt:** 95.26 → 94.41%. The learned LSQ step sizes are tuned to the BN statistics seen under AutoAugment/Cutout. Re-estimating on crop/flip-only data shifts activation ranges off those steps. It's not used.
- **bf16 vs FP32 QAT:** within noise (TF32 +0.15% in an 8-epoch test). The final runs train in bf16 and switch to FP32 for the last 12–15 epochs.

## Evaluation notes
- **Reported accuracy:** last-epoch accuracy, measured with exact float64 integer arithmetic. GPU FP32 convs use Winograd/FFT for some layers and can be off by ~0.1%.
- **"Best-epoch" numbers** (up to 95.85%) are selected on the test set and are optimistically biased. They are shown in the table but not used.
- **Final-run selection:** the final checkpoint was picked among 4 comparable WRN-KD runs (95.51–95.71% EMA, mean ≈ 95.63%), which is also a mild test-set selection. A fair summary of the recipe is **95.6–95.7%**.
- **WideResNet-28-10** is used only as a training-time teacher. The delivered network is VGG16.

## All runs
These runs were made during development. Only the three marked in **Reproduce** below are needed to rebuild the final model.

| run | model | prec | epochs | init | teacher | KD α | lr | wd | last raw | last EMA | best TTA (last) | best-epoch (test-selected) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp_sq_lr05 | vgg16_sq | FP | 300/300 | scratch | - | - | 0.05 | 5e-4 | 95.63 | 95.72 | - | 95.80 |
| fp_sq_lr10 | vgg16_sq | FP | 300/300 | scratch | - | - | 0.1 | 5e-4 | 95.41 | 95.43 | - | 95.47 |
| fp_wrnkd | vgg16_sq | FP | 100/100 | fp_sq_lr05 | WRN-28-10 | 0.7 | 0.02 | 5e-4 | 95.97 | 95.92 | 96.41 | 95.93 |
| qat_from_fpkd | vgg16_sq | 4-bit | 120/120 | fp_wrnkd | WRN-28-10 | 0.7 | 0.01 | 5e-4 | 95.54 | 95.51 | 95.93 | 95.75 |
| qat_from_fpkd_a10 | vgg16_sq | 4-bit | 180/180 | fp_wrnkd | WRN-28-10 | 1.0 | 0.01 | 5e-4 | 95.69 | 95.64 | 96.06 | 95.71 |
| qat_selfkd_long | vgg16_sq | 4-bit | 200/200 | fp_sq_lr05 | fp_sq_lr05 | 0.7 | 0.01 | 5e-4 | 95.35 | 95.42 | 95.81 | 95.59 |
| qat_wrnkd_a07 | vgg16_sq | 4-bit | 300/300 | fp_sq_lr05 | WRN-28-10 | 0.7 | 0.01 | 5e-4 | 95.63 | 95.64 | 96.14 | 95.85 |
| **qat_wrnkd_a10** | vgg16_sq | 4-bit | 300/300 | fp_sq_lr05 | WRN-28-10 | 1.0 | 0.01 | 5e-4 | 95.63 | **95.71** | 96.15 | 95.81 |
| qatx_selfkd_lr003 | vgg16_sq | 4-bit | 60/60 | fp_sq_lr05 | fp_sq_lr05 | 0.7 | 0.003 | 5e-4 | 95.07 | 95.15 | 95.66 | 95.36 |
| qatx_selfkd_lr01 | vgg16_sq | 4-bit | 60/60 | fp_sq_lr05 | fp_sq_lr05 | 0.7 | 0.01 | 5e-4 | 95.26 | 95.32 | 95.70 | 95.54 |
| qatx_selfkd_lr01_kd1 | vgg16_sq | 4-bit | 60/60 | fp_sq_lr05 | fp_sq_lr05 | 1.0 | 0.01 | 5e-4 | 95.23 | 95.13 | 95.40 | 95.26 |
| qatx_selfkd_lr01_wd1e4 | vgg16_sq | 4-bit | 60/60 | fp_sq_lr05 | fp_sq_lr05 | 0.7 | 0.01 | 1e-4 | 95.24 | 95.02 | 95.64 | 95.28 |
| qatx_selfkd_lr02 | vgg16_sq | 4-bit | 60/60 | fp_sq_lr05 | fp_sq_lr05 | 0.7 | 0.02 | 5e-4 | 95.06 | 94.96 | 95.47 | 95.16 |
| teacher_wrn28_10 | wrn28_10 | FP | 200/200 | scratch | - | - | 0.1 | 5e-4 | 97.39 | 97.34 | - | 97.49 |

4-bit "last" columns are exact float64; FP rows are strict FP32. (Two FP runs, `fp_sq_lr05_cutmix` and the unsqueezed `fp_full_lr05`, were stopped at epoch ~4 to free the GPU for the teacher and never rerun. They are in `runs/_aborted/`. As a result, the cost of the 8-channel bottleneck itself (squeezed vs. unsqueezed VGG16) was not measured.)

## Hardware export

`../hardware/model_export/` comes from the final checkpoint and CIFAR-10 test image 0 (label 3, cat; predicted 3).

| file | shape | contents |
|---|---|---|
| `x_int.npy` / `x_int_padded.npy` | 8×4×4 / 8×6×6 | squeezed-layer input codes, unsigned 0–15 (padded = zero border, nij = 36) |
| `w_int.npy` | 8×8×3×3 [out][in][kh][kw] | weight codes, signed −8…7 |
| `psum_kij.npy` | 9×8×6×6 | per-kernel-tap partial sums (for debugging stages 4–5) |
| `psum_int.npy` / `psum_relu_int.npy` | 8×4×4 | accumulated psum before/after ReLU (the expected SFU output) |
| `psum_recovered.npy`, `next_in_float.npy` | 8×4×4 | float check: identical (error 0) |
| `scales.json` | — | s_x, s_w, layouts, checkpoint SHA-256 |

The RTL uses the full 4-bit two's-complement weight range [-8, 7]. Unsigned activations in the range 0–15 are zero-extended before the signed multiply. The worst-case squeezed-layer psum is 8640, which fits in 16 bits.

## Reproduce
From `software/`: `uv sync && ./reproduce.sh`. This reruns only the three runs behind the final model (`teacher_wrn28_10` → `fp_sq_lr05` → `qat_wrnkd_a10`), then the export and checks. See [`../README.md`](../README.md). The sweep runs in the table above are not part of the reproduction.

## Compute
All on one NVIDIA GB10, about 11 GPU-hours (18:15 → 05:15):
- WRN teacher: ~3 h effective
- FP students: ~0.5 h
- 5 QAT sweeps: ~1.8 h
- final batch of 5 runs in parallel: ~6 h
