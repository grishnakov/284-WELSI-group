# Vectors for the course testbench

`make core` runs `tb/core_tb.v` from this directory. The generated stimulus and expected-output files are included so the test runs without regeneration. `tools/gen_vectors.py` recreates them from the exported model data.

Step 4 names the files `input.txt`, `weight.txt` and `psum.txt`. The course template reads the same data under its own names:

| Handout name | File here |
|---|---|
| `input.txt` (stimulus) | `activation_tile0.txt` |
| `weight.txt` (stimulus) | `weight_itile0_otile0_kij0.txt` to `kij8.txt`, one per kernel position |
| `psum.txt` (expected output) | `out.txt`, with `raw.txt`, `accsum.txt`, per-pass `psum_kij0..8.txt`, and `writeback.txt` as checks |

## Source data

`software/qvgg/recover_psum.py` exports the squeezed layer (`features[27]`, 8 in, 8 out, 3x3) for one test image to `hardware/model_export/`. The export is included with the vectors. To regenerate it from `software/`:

```bash
uv run python -m qvgg.recover_psum --ckpt final/vgg16_sq_4b.pt --image-index 0 --batch 1000
```

| Export | Shape | Use |
|---|---|---|
| `x_int_padded.npy` | 8 x 6 x 6 | activation codes 0 to 15, zero border |
| `w_int.npy` | 8 x 8 x 3 x 3, [out][in][kh][kw] | weight codes -8 to 7 |
| `psum_kij.npy` | 9 x 8 x 6 x 6 | per-kernel-position sums, for debugging stages 4 and 5 |
| `psum_relu_int.npy` | 8 x 4 x 4 | expected SFU output |

## Files the testbench reads

Every file starts with three header tokens that the testbench skips with `%s`, so each header must be a single word with no spaces. Data lines are binary. The left-most character is the most significant bit, so a line reads lane 7 first and lane 0 last.

| File | Lines | Line format |
|---|---|---|
| `activation_tile0.txt` | 36, one per padded pixel (row-major over the 6 x 6 map) | 32 bits: lane r = channel r, unsigned |
| `weight_itile0_otile0_kij0.txt` to `kij8.txt` | 8 each, one per output channel | 32 bits: lane r = input channel r, two's complement |
| `out.txt` | 16, one per output pixel | 128 bits: lane c = output channel c, 16 bits, after ReLU |
| `raw.txt` | 16, one per output pixel | 128 bits: lane c = output channel c, signed 16-bit sum before ReLU |
| `accsum.txt` | 16, one per output pixel | 11-bit PMEM address plus 128-bit raw sum, expected stage-6 store-back |
| `writeback.txt` | 16, one per output pixel | 11-bit PMEM address plus 128-bit ReLU result, expected stage-7 store-back |
| accumulation address file | 16 x 9 | 11-bit pmem address of each of the 9 partial sums of an output pixel |

`tb/core_tb.v` opens the accumulation address file, which the original template omitted. If stage 5 stores pass `kij`, pixel `p` at pmem address `kij*36 + p`, then output pixel (y, x) reads addresses `kij*36 + (y+kh)*6 + (x+kw)` for the nine `kij = kh*3 + kw`.

The eight weight lines follow the array's kernel load order: after loading, array column t holds line t.
