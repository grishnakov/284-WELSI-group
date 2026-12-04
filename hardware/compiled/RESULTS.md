# Compiled models in RTL: results

The four trained example models of `software/compiler/models.py` (committed checkpoints in `software/compiler/checkpoints/`), each run end to end on real CIFAR-10 test images: host quantization of the image, `frontend.from_torch`, bit-exact `reference.run` (psum_bw 24), `backend.compile_graph`, `tools/assemble_prog.py --psum-bw 24 --static`, then the real RTL (`make prog` with `+static`, `core_prog_tb`, STUBS=none, psum_bw 24). Driver: `tools/compile_model.py` (logic in `software/compiler/run.py`). Raw data of every run, per-layer stats included: [`results.json`](results.json).

## Models

Retrained on the GPU with 150 float + 50 QAT epochs (`software/compiler/train_examples.py`, details in `software/compiler/README.md`); same layer shapes as before, so the same programs. CIFAR-10 test set, 10,000 images, last-epoch accuracy:

| Model | Float % | 4-bit torch % | Integer reference % | Integer = torch (same prediction) % | Earlier integer % |
|---|---|---|---|---|---|
| `lenet16` | 71.04 | 69.28 | 69.28 | 100.00 | 65.75 |
| `lenet32` | 82.07 | 80.90 | 80.89 | 99.98 | 75.00 |
| `mlp` | 57.56 | 56.78 | 56.78 | 100.00 | 53.01 |
| `bottleneck` | 73.70 | 70.46 | 70.46 | 100.00 | 64.33 |

## Runs

Measured 2026-12-01 with tight static placement (`hardware/docs/interfaces.md` §10.1) and WS gather, which streams only the pixels each pass uses. These runs are WS only (`--mode ws`); `RESULTS_OS.md` has `auto` and `os`. Every run is a PASS: the RTL produced every checked word exactly as the integer reference, and every run is a valid static schedule (`static_ok`: no wait cycle, cycles = program lines + 2 = the backend's estimate, and the `+static` player's physical monitors found no pop of an incomplete OFIFO vector or an empty L0 row and no FIFO overflow). `final` checks the last op's raw sums on `sfp_out` (all 10 logits) plus the x_src code write-backs (CHECK_XSRC); `layer` also puts an `XMEM_CHECK` on every code word every layer writes (requant codes, pre-pool codes, pooled codes). "Tight alone" omits WS gather (`mlp`'s programs are unchanged); "Sequential schedule cycles" is the program of 2026-11-30 with the static schedule before the tight placement (`--placement seq`).

| Model | Image | Check | Result | Cycles | Program lines | Tight alone | Sequential schedule cycles | Sim wall (min) | Checks | Array passes | Bus words | Useful MACs | Utilisation | Pred. RTL | Pred. 4-bit torch | Label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `lenet16` | 0 | final | PASS | 24,788 | 24,786 | 26,228 | 59,971 | 4.9 | 883 | 176 | 1,830 | 333,056 | 20.99% | cat | cat | cat |
| `lenet16` | 1 | final | PASS | 24,788 | 24,786 | 26,228 | 59,971 | 5.4 | 883 | 176 | 1,830 | 333,056 | 20.99% | ship | ship | ship |
| `lenet32` | 0 | final | PASS | 126,780 | 126,778 | 131,676 | 307,921 | 27.0 | 4,163 | 560 | 5,172 | 2,216,960 | 27.32% | cat | cat | cat |
| `lenet32` | 1 | final | PASS | 126,780 | 126,778 | 131,676 | 307,921 | 28.7 | 4,163 | 560 | 5,172 | 2,216,960 | 27.32% | ship | ship | ship |
| `mlp` | 0 | final | PASS | 28,436 | 28,434 | same program | 55,270 | 0.3 | 15 | 808 | 6,716 | 51,520 | 2.83% | cat | cat | cat |
| `mlp` | 1 | final | PASS | 28,436 | 28,434 | same program | 55,270 | 0.2 | 15 | 808 | 6,716 | 51,520 | 2.83% | ship | ship | ship |
| `bottleneck` | 0 | final | PASS | 23,954 | 23,952 | 24,998 | 55,719 | 4.2 | 947 | 240 | 2,331 | 238,848 | 15.58% | dog | dog | cat |
| `bottleneck` | 1 | final | PASS | 23,954 | 23,952 | 24,998 | 55,719 | 3.7 | 947 | 240 | 2,331 | 238,848 | 15.58% | ship | ship | ship |
| `lenet16` | 2 | **layer** | PASS | 24,788 | 24,786 | 26,228 | 60,851 | 4.9 | 1,763 | 176 | 1,830 | 333,056 | 20.99% | ship | ship | ship |
| `bottleneck` | 2 | **layer** | PASS | 23,954 | 23,952 | 24,998 | 56,663 | 4.6 | 1,891 | 240 | 2,331 | 238,848 | 15.58% | ship | ship | ship |

- **Cycles** are the `core_prog_tb` count: one line per clock plus 2 trailing idle cycles. The tight placement makes the WS programs 1.9–2.3× shorter than the sequential static schedule, and WS gather removes another 3.7–5.5% on the three CNNs (2.3–2.4× in all; `mlp` unchanged) (whose idle words equalled the WAIT-bit programs' wait cycles: 3,544 / 13,456 / 25,856 / 6,106). The schedule does not depend on the data or the weights: every image of a model takes the same cycles. `layer` checks cost no cycles now: a check word only needs an idle cycle of its port (the sequential schedule added one cycle per check).
- **WAIT-bit runs.** The WAIT-bit programs (`--no-static`) are unchanged; their cycle counts equal the sequential static schedule's (the previous table of this file).
- **Utilisation** = useful MACs / (64 · cycles). Useful MACs count real channels only (no zero-padded lanes, no conv padding taps). It is still low: a WS pass needs a reset before its weight load (a 16-cycle array tail), every psum goes through the single-port pmem twice (store, then the SFU read), and the `mlp` (Linear only, one pixel per pass) is the extreme case.
- **Array passes**: `PRELOAD_W` + GEMM per 8×8 weight tile (the backend's count; the frontend's rough estimate `frontend.array_passes` gives 212 / 848 / 808 / 276). **Bus words**: words written from the host (`LOAD` of input and weights, `FILL` of zero borders, `PARAMS`).
- **Predictions.** "RTL" is the argmax of the host logits (`acc · scale + bias`) computed from the final raw sums; the RTL checked those sums word for word, so they are the hardware's. It agrees with the 4-bit torch model on all 10 runs. 9 of 10 are correct: image 1, a ship that every first-version CNN called an automobile, is now a ship for all four models, and the `mlp` now gets image 0 (cat) right; the `bottleneck` calls image 0 a dog (it said cat before).
- **Sim wall time**: Icarus 12, up to 12 simulations in parallel on 20 shared cores (about 70–90 cycles/s for the CNNs under that load, 1,600 cycles/s for the `mlp`). Compile + assemble takes 1–20 s per model (the selector places both variants of each layer).

Per-layer shape of the largest model, `lenet32` (from `results.json`): conv 3→16 on 32×32 streams its input from the host in 4-row bands (the 1,156-word padded input does not fit the activation region) and pools band by band; conv 16→32 on 16×16 writes its output over dead input words (overlap, checked by liveness) and needs 2 pmem batches; conv 32→32 on 8×8; Linear 512→10 as a 4×4-kernel conv, 128 passes of one pixel. 144 + 144 + 144 + 128 = 560 passes.

## How to reproduce

From the repository root (CPU only; CIFAR-10 in `software/data/`, or pass `--data DIR` / set `W284_CIFAR_ROOT`):

```sh
# one model, one image, final checks (lenet16: about 6 minutes of simulation)
software/.venv/bin/python tools/compile_model.py --model lenet16 --image-index 0   # add --no-static for the WAIT-bit programs
# per-layer checks
software/.venv/bin/python tools/compile_model.py --model lenet16 --image-index 2 --check layer
# the table above: every model on images 0 and 1, 8 simulations in parallel (~31 minutes, lenet32 is the long one)
software/.venv/bin/python tools/compile_model.py --all --image-index 0,1 --jobs 8
software/.venv/bin/python tools/compile_model.py --model lenet16,bottleneck --image-index 2 --check layer --jobs 2
# compile and assemble only (seconds)
software/.venv/bin/python tools/compile_model.py --all --no-sim
```

Output: `hardware/build/compiled/<model>_img<i>/` (`<model>.cmd`, `program.txt`, `expect.txt`, `run.log`, `report.json`) and `hardware/build/compiled/report.json`; `--out DIR` changes the directory. A program can be replayed by hand with `make prog DIR=build/compiled/lenet16_img0 DEFS=-Pcore_prog_tb.psum_bw=24 PLUSARGS=+static` from `hardware/` (drop `PLUSARGS` for a `--no-static` program) (add `VVP=` with a `vvp ... -none` wrapper to skip the VCD, which reaches gigabytes on these runs).

## Regression

Three of the compiler's example programs (`examples/conv1x1.cmd`, `examples/conv3x3_c8.cmd`, `examples/conv_pool.cmd`: PARAMS, REQUANT with x_src write-back, FILL, max-pool at psum_bw 24) are `run` lines of `hardware/regress/tests.txt` (`cc_*`). `regress/run.sh` now accepts a cmd path containing `/` relative to `hardware/`; bare names still resolve in `regress/`.

The complete regression status is recorded in `docs/results.md`. These three compiled examples pass in both the WAIT-bit and static flows.

| Test | Result | Cycles (wait) | Checks |
|---|---|---|---|
| `cc_conv1x1` | PASS | 346 (16) | 51 |
| `cc_conv3x3_c8` | PASS | 1,499 (144) | 33 |
| `cc_conv_pool` | PASS | 2,744 (144) | 91 |

The table shows the earlier WAIT-bit cycle counts. With WS gather, the WAIT-bit programs take 346 (16), 1,292 (153), and 2,384 (144) cycles (wait). With tight static placement they take 168, 663, and 1,145 cycles; the latter two were 717 and 1,235 before WS gather.
