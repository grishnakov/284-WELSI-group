# Channel tiling (+alpha 3): the squeezed layer at 16 → 16 channels

The squeezed layer `features[27]` was widened from 8→8 to 16→16 channels and the whole network
was retrained (fully 4-bit, same QAT recipe family as Part 1), so the 8×8 array runs it as
**2 input tiles × 2 output tiles = 4 tiles**. The export for the hardware is
`../hardware/model_export_c16/`. The 8-channel model and its export (`../hardware/model_export/`)
are unchanged.

## Final model

| | |
|---|---|
| **Model** | `final/vgg16_sq_c16_4b.pt` (EMA weights of run `c16_qat`, epoch 80/80; gitignored), SHA-256 `7fa614d655ac29232d99a6e221dd2732ddc92688020f650d643f85e285aef643` |
| Config | `64,64,M,128,128,M,256,256,256,M,16,S16,512,M,512,512,512,M` (`features[24]` 256→16 + BN, `features[27]` QConv2d 16→16 3×3 per-tensor, no BN → ReLU → `features[29]` 16→512) |
| **Test accuracy** | **95.35%** (exact float64, last epoch, EMA, no TTA); raw weights 95.30% |
| with h-flip TTA | 95.62% (EMA and raw) |
| vs the 8-channel model | 95.71% (`final/vgg16_sq_4b.pt`, 300-epoch QAT): **−0.36 points**, with a 4× shorter QAT schedule (80 epochs) |
| Precision | all 14 weight layers 4-bit, `assert_all_4bit` OK |
| psum_recovered vs `features[29]` pre-hook (1000 test images) | **mean abs err 0.0** (max 0.0) exact float64; strict FP32 mean 2.89e-8, max 5.75e-7. Requirement < 1e-5: **PASS** |
| Integer ranges | x_int ∈ [0, 15], w_int ∈ [−8, 7], max \|psum_int\| = 1307 over the batch (968 on the exported image), fits 16 bits |
| Scales | s_x = 0.1737832, s_w = 0.050009672, s_next = 0.38344702 |
| Integer requant (M16 / B32 / S6) | M = 23766 for all 16 channels, B = 0, S = [20, 20] (one per output tile); **0 / 256 code mismatches** int vs torch on the exported image, **0 / 256 000** on the 1000-image batch |

## Recipe

`widen` → short FP KD fine-tune → 4-bit QAT with KD. All from `software/`; teacher
`T = final_project/model/runs/teacher_wrn28_10/best.pt` (WRN-28-10, 97.49%, training only),
`CFG` as above.

1. `uv run python -m qvgg.widen --ckpt final_project/model/runs/fp_sq_lr05/best.pt --out runs/c16_init/widened_fp.pt --channels 16`
   Start: the 8-channel FP student that the Part 1 QAT started from (`fp_sq_lr05`, EMA, epoch 284, 95.80% best-epoch).
   The new rows of `features[24]` and `features[27]` are Kaiming-initialised, and the new BN channels are identity.
   The links from the new channels into the old path (`features[27]` new inputs → old outputs, `features[29]` new input columns) start at 0 (`--bridge-scale 0`), so the logits are unchanged.
   The check gives max |Δlogit| = 0.0 on a random float64 batch.
2. FP KD fine-tune `c16_fp_kd`: `--init runs/c16_init/widened_fp.pt --epochs 40 --lr 0.02 --wd 5e-4 --warmup-epochs 2 --autoaugment --cutout 16 --ema-decay 0.9995 --teacher $T --kd-T 4 --kd-alpha 0.7 --compile 1 --seed 1` (bf16).
   Last epoch: EMA 95.47% (TTA 95.83%), raw 95.38%. best.pt is from epoch 35 at 95.53%.
3. QAT `c16_qat`: `--quant on --init runs/c16_fp_kd/best.pt --calibrate --epochs 80 --lr 0.01 --wd 5e-4 --warmup-epochs 1 --autoaugment --cutout 16 --ema-decay 0.9995 --teacher $T --kd-T 4 --kd-alpha 1.0 --compile 1 --seed 22`.
   Epochs 1–70 ran in bf16 (`--stop-at-epoch 70`) and epochs 71–80 in FP32 (`--amp none --resume`).
   Calibration took the FP init from 95.52% to 89.57% before any training.
   Last epoch: EMA 95.35%, raw 95.30% (exact float64).
4. Export (the same as `reproduce.sh` step 4, which was not run because it rewrites the 8-channel files). The EMA state of `runs/c16_qat/last.pt` was saved to `final/vgg16_sq_c16_4b.pt`. Then:
   `qvgg.evaluate --exact --tta` wrote `final/eval_c16.txt`, and
   `qvgg.recover_psum --image-index 0 --batch 1000 --out ../hardware/model_export_c16 --with-requant` wrote `final/recover_psum_c16.txt`.

**Wall time** (one NVIDIA GB10, GPU otherwise idle): FP KD 643 s, QAT bf16 1251 s (~17 s/epoch), QAT FP32 plus the final exact evaluation 317 s (~21 s/epoch). That is **2211 s ≈ 37 min** of training, plus about 2 min for export and evaluation.

All reported accuracies are last-epoch EMA results evaluated in exact float64. The QAT
initialization is the FP run's `best.pt`, which was selected on the test set. Part 1 made the same choice.
This is one run, without a seed or recipe sweep or selection among runs.

## Export `../hardware/model_export_c16/` (image 0, label 3, predicted 3)

| File | Content |
|---|---|
| `x_int.npy` | int32 [16][4][4], 0..15 |
| `x_int_padded.npy` | int32 [16][6][6], zero padded (padding 1) |
| `w_int.npy` | int32 [16][16][3][3] [oc][ic][kh][kw], −8..7 |
| `psum_int.npy`, `psum_relu_int.npy` | int32 [16][4][4] (pre-ReLU, after ReLU) |
| `psum_kij.npy` | int32 [9][16][6][6], kij = kh·3+kw, summed over all 16 input channels |
| `next_in_float.npy`, `psum_recovered.npy`, `scales.json` | as the 8-channel export (layout strings follow the shapes) |
| `next_codes_torch.npy` | int32 [16][4][4], `features[29].input_int(next_in)` |
| `next_codes_int.npy` | int32 [16][4][4], `clamp(round_half_even((M·psum_int + B) >> S), 0, 15)` |
| `requant.json` | `M`[16], `B`[16], `S`[2] (one per 8-channel output tile), `s_next`, `mult_bits` 16, `bias_bits` 32, `shift_bits` 6, `mismatches_int_vs_torch` 0, plus batch statistics and the float m, b |

## Per-tile usage (all 4 tiles do real work)

Tiles are 8 channels each: itile 0 = input channels 0–7, itile 1 = 8–15; otile 0 = output channels 0–7, otile 1 = 8–15.
Channels 0–7 descend from the 8-channel model, and channels 8–15 were added by `widen`.

Weights `w_int` per (otile, itile) block, as nonzero fraction / mean |w|:

| | itile 0 | itile 1 |
|---|---|---|
| otile 0 | 0.905 / 2.75 | 0.797 / 1.44 |
| otile 1 | 0.776 / 1.54 | 0.773 / 1.30 |

Nonzero fraction of `x_int` per itile: exported image 0.844 / 0.531; 1000 test images 0.737 / 0.545.

The share of Σ|psum| from each (otile, itile) block. Each itile's contribution is that tile's 8-channel partial conv, and the partial sums add up exactly to psum_int:

| | exported image | 1000 test images |
|---|---|---|
| otile 0 ← itile 0 | 0.549 | 0.492 |
| otile 0 ← itile 1 | 0.107 | 0.146 |
| otile 1 ← itile 0 | 0.203 | 0.218 |
| otile 1 ← itile 1 | 0.141 | 0.144 |
| **itile 0 / itile 1 (all otiles)** | 0.752 / 0.248 | 0.710 / 0.290 |

Dropping either input tile changes 86–89% of the `psum_relu` values (1000 images: itile 0 changes 86.4%, itile 1 changes 87.9%).
Post-ReLU outputs are nonzero 86.6% of the time in otile 0 and 76.7% in otile 1.
The new channels are therefore not dead. The original 8 channels still carry the larger share, which is expected from a function-preserving widening of a trained 8-channel model.

## Software changes

- `qvgg/widen.py`: the widening tool (CLI `--ckpt --out --channels [--key] [--bridge-scale] [--seed]`). It checks that the logits are unchanged with quantization off, and also with it on when the source checkpoint is calibrated.
- `qvgg/recover_psum.py`: the layout strings in `scales.json` are now derived from the shapes. At 8 channels the export is byte-identical to `hardware/model_export/`: every `.npy` and `scales.json` was re-exported from the Part 1 checkpoint to a scratch directory and compared. `--with-requant` writes the three requant files.
- `tests/test_widen.py`: shapes, logit equality (FP and calibrated 4-bit), strict load into the S16 model, `assert_all_4bit` after calibration, and a 16-channel psum/requant export.
