# Vectors for the channel-tiled testbench

`make core-tiled` runs `tb/core_tiled_tb.v` from this directory. It plays a 16 in / 16 out version of the squeezed layer (3x3, padding 1, 4x4 output) on the unchanged core in WS, as 2 input tiles x 2 output tiles of 8 x 8 channels: 36 passes (output tile, input tile, kernel position), then, per output tile, the template's accumulate check, stage 6 (ACC_RAW, raw sum stored) and stage 7 (ReLU stored). `make core` and `vectors/` (the graded 8-channel baseline) are not affected.

The committed files come from the trained 16-channel layer in `hardware/model_export_c16/` (third header token `#export:model_export_c16#`; model in `software/final/RESULTS_C16.md`). The `ws/os_tiled_export` regressions and `compile_model.py --c16` read them too. To regenerate, or to make the seeded random set (`#random_seed_284#`) for testing:

```bash
cd hardware
make vectors VECTORS=vectors_c16 VEC_ARGS="--export model_export_c16 --in-ch 16 --out-ch 16" PY=../software/.venv/bin/python
make core-tiled
make vectors VECTORS=vectors_c16 VEC_ARGS="--random --seed 284 --in-ch 16 --out-ch 16" PY=../software/.venv/bin/python
```

The generator cross-checks the export (`psum_kij.npy`, `psum_int.npy`, `psum_relu_int.npy`, `x_int.npy` against `x_int_padded.npy` and `w_int.npy`) and refuses any value that does not fit 16 signed bits, including every running total in the SFU's accumulation order. The worst case of this layer, 144 products of 15 x -8, is -17,280, so psum_bw = 16 holds for any 4-bit layer of this shape.

## Tiles

Input tile i holds input channels 8i..8i+7; output tile o holds output channels 8o..8o+7. Pass (o, i, kij) loads the 8 x 8 weight block W[8o..8o+7][8i..8i+7][kh][kw] and streams activation tile i, so its psums are summed over input tile i only. The output tile's sum is the 18 pass psums (i = 0, 1, kij = 0..8) of each output pixel, added by the SFU.

## Files

Every file starts with three single-word header tokens, which the testbench skips with `%s`. Data lines are binary, left-most character first, so a line reads lane 7 first and lane 0 last.

| File | Lines | Content |
|---|---|---|
| `activation_tile{i}.txt` | 36 x 32b | padded pixel nij (row-major 6 x 6), lane r = input channel 8i+r, unsigned |
| `weight_itile{i}_otile{o}_kij{k}.txt` | 8 x 32b | line t = output channel 8o+t, lane r = input channel 8i+r, two's complement |
| `psum_itile{i}_otile{o}_kij{k}.txt` | 36 x 128b | expected OFIFO vectors of pass (o, i, k), lane c = output channel 8o+c, signed 16-bit |
| `acc_address_otile{o}.txt` | 16 x 18 x 11b | per output pixel: i = 0, 1, then kij = 0..8, the pmem address of each pass psum |
| `out_otile{o}.txt` | 16 x 128b | ReLU(sum), lane c = output channel 8o+c |
| `raw_otile{o}.txt` | 16 x 128b | signed sum before ReLU |
| `accsum_otile{o}.txt` | 16 lines | `<11b addr> <128b value>`: expected stage 6 store-back (raw sum) |
| `writeback_otile{o}.txt` | 16 lines | `<11b addr> <128b value>`: expected stage 7 store-back (ReLU) |

## Address map

| Memory | Address | Content |
|---|---|---|
| xmem | `36*i + nij` (0..71) | activation tile i |
| xmem | `0x400..0x407` | the 8 weight words of the current pass, rewritten every pass |
| pmem | `((2o + i)*9 + kij)*36 + nij` (0..1295, no reuse) | pass psums |
| pmem | `0x600 + 16o + onij` | stage 7 ReLU write-back |
| pmem | `0x620 + 16o + onij` | stage 6 raw-sum write-back |

Output pixel (oy, ox) of output tile o reads `((2o + i)*9 + kh*3 + kw)*36 + (oy+kh)*6 + (ox+kw)` for i = 0, 1 and kh, kw = 0..2.
