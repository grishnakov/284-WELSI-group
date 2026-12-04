# w284 compiler: other models on the systolic core

The compiler runs quantized CNNs on the 8×8 core, end to end in RTL simulation, with every result checked bit for bit against an integer reference. It supports the squeezed VGG16 model and the smaller example models in `models.py`.

## Pipeline

```text
torch model (qvgg.quant layers)
  -> frontend.from_torch      -> ir.Graph        integer ops + requant constants
  -> reference.run            -> codes per tensor (the golden values)
  -> backend.compile_graph    -> ir.Program      command file for tools/assemble_prog.py
  -> tools/assemble_prog.py   -> program.txt / expect.txt
  -> make prog (core_prog_tb) -> PASS / FAIL, cycle count
```

Everything runs from `software/` with `.venv/bin/python` (torch, numpy). The hardware side uses the existing `hardware/` make targets.

## Contract

`ir.py` is the frontend/backend interface. The numeric behavior follows `hardware/docs/interfaces.md` (§3 control word, §5 WS sequence, §7 SFU, §8 memories, §9 numbers) and `software/qvgg/requant.py` (the bit-exact requant formula).

## Source layout

| Files | Contents |
|---|---|
| `frontend.py`, `reference.py`, `models.py` | PyTorch lowering, integer reference, example models |
| `backend.py`, `ir.py` | Graph IR, memory planning, WS/OS program generation |
| `run.py`, `tools/compile_model.py` | Compilation and RTL driver |
| `software/tests/test_compiler_*.py` | Frontend, backend, and integration tests |

## Supported scope

- WS and OS dataflow, including per-layer automatic selection. OS reads graph inputs from host im2col words and chained layers through the transposed L0 write.
- Square kernels and arbitrary channel counts, padded to multiples of 8. Feature maps are tiled or host-spilled when they exceed local memory or FIFO capacity.
- Sequential Conv/BatchNorm/ReLU/max-pool stacks followed by Linear layers. Residual connections are not supported.

## Frontend

### API

```python
from compiler import frontend, reference, models
g = frontend.from_torch(model.eval(), (3, 32, 32), "vgg16_sq")   # ir.Graph, hw=HwConfig()
x = frontend.input_codes(model, x_float)        # int64 codes, shape of x_float (first layer's input quantizer)
out = reference.run(g, x, psum_bw=24)           # {tensor name: int64 codes / raw sums}, batched like x
logits = reference.logits(g, out)               # host side: acc * scale + bias (float64)
reference.run_op(op, x_in)                      # one op: {"acc", "prepool", "out"}, for per-layer goldens
frontend.array_passes(g)                        # per op: tiles, passes per tile, passes, MACs
```

`reference.run(..., keep_acc=True)` also returns `"<op>:acc"` (raw sums) and `"<op>:prepool"` (codes before the max-pool). `psum_bw` raises `OverflowError` if an accumulator leaves the signed range. `from_torch` also checks the worst-case |acc| against `hw.psum_bw`, the 4-bit ranges, calibration and the M/B/S widths.

### Supported models and ops

An `nn.Sequential` (nested ones are flattened) or a module with `features` + `classifier` (QVGG), in forward order:

| Pattern | Lowered to |
|---|---|
| `QConv2d` → [`BatchNorm2d`] → [`ReLU`] → [`MaxPool2d(2, 2)`] (ReLU and pool in either order) | `Conv` with `requant` and `pool`; any K, stride, zero padding; square only, groups 1 |
| `Flatten` → `QLinear` → [`BatchNorm1d`] → [`ReLU`] (hidden) | `Linear` with `requant`, output `[N, 1, 1]` |
| last `QLinear` (no BN or ReLU) | `Linear`, raw sums, host `scale` and `bias` |
| `nn.Identity`, `nn.Dropout` | skipped |

Anything else raises `NotImplementedError` naming the module (float `nn.Conv2d`/`nn.Linear`, other pools, BN after a pool, a conv after `Flatten`, a missing `Flatten` before a Linear on a map, a ReLU on the logits, ...). The constants come from `qvgg.requant` (`real_affine`, then `integer_constants` at `hw.mult_bits/bias_bits/shift_bits`). Batch norm goes into M and B, never into the weights. A layer bias goes into B. A missing ReLU is the same as the requant clamp at 0, because every non-first layer must have an unsigned input quantizer.

### Tensor and layout conventions

- Layouts: activations are `[C, H, W]`, and the batch dim is first in `reference.run` output. `Conv.w` is `[Co, Ci, K, K]` and `Linear.w` is `[N_out, N_in]`, int64 −8..7. `Requant.M`/`B` are `[Co]`; `S` is `[ceil(Co/8)]`, one per 8-channel output tile (channel c uses `S[c // 8]`).
- Linear flatten order is torch's: input index `c*H*W + y*W + x`. The `mlp` model's first Linear reads the 3×16×16 input image directly (signed codes), so a Linear can consume a spatial tensor.
- Signedness: only `graph.input.signed` can be true (the first layer, `act_signed = 1`). `bottleneck` has an **unsigned** first layer. Every other tensor is unsigned 0..15.
- Padding is code 0 (= real 0, zero points are 0). Max-pool runs on the requantized codes; odd sizes floor as torch does. A conv's output tensor is post-pool, and `"<op>:prepool"` has the pre-pool codes.
- Names: the input is `"input"`, and each op and its output tensor take the module path (`features.0` ... `classifier` for QVGG, `"0"`, `"4"`, ... for a Sequential).

### Verified

- Trained VGG16-sq (`vgg16_sq_4b.pt`, SHA-256 `62c5f52d…`): the weights, M, B, S and the codes after every one of the 13 conv stages are identical to `qvgg.requant.IntegerVGG`, and the float64 logits are bit-identical (test images, `software/tests/test_compiler_frontend.py`).
- Requant matches `requant_code` on ties, negative values, clamps, shift 0 to 63 and 24/16/32-bit extremes. Conv (stride, padding, K = 1/3/5) and pool match torch.

### Example models (`models.py`, checkpoints in `checkpoints/`)

Trained by `python -m compiler.train_examples` (defaults: 150 float + 50 QAT epochs) on the GPU (one process per model, run in parallel, about 6.5 minutes in all; "Train s" is each process's wall time while sharing the GPU): 150 epochs of float training, then MSE calibration (`qvgg.calibrate`, "calib." below is the 4-bit accuracy right after it), then 50 epochs of LSQ QAT. Crop (pad 4, reflect) and flip augmentation, SGD with Nesterov momentum 0.9, linear warm-up then cosine schedule, lr 0.05 (QAT 0.01), weight decay 5e-4 (none on BN and biases), batch 256, seed 0. The weight decay was chosen on a held-out split of the training set (`--val 5000`, 60+20 epochs; 5e-4 and 1e-4 were within 1.6 points per model and 5e-4 was slightly better on average), never on the test set. All accuracies are of the last epoch (no best-epoch selection), on the CIFAR-10 test set, 10,000 images. "integer" is `from_torch` + `reference.run` + host logits. "same pred" is the share of images where the integer pipeline predicts the same class as the 4-bit torch model. "passes" is the WS estimate `ceil(Ci/8)·ceil(Co/8)·K²` per output tile of ≤ 64 pixels (pre-pool), summed over layers, with a Linear counted as a 1×1 conv on one pixel. The first version (10+6 epochs on the CPU, 6+4 for `lenet32`) reached 65.75 / 75.00 / 53.01 / 64.33 % integer accuracy.

| Model | Input | Layers | Params | Epochs fp+QAT | Train s (GPU) | Float % | Calib. 4-bit % | 4-bit torch % | Integer % | Same pred % | Passes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `lenet16` | 3×16×16 signed (normalised, 2×2 avg) | conv3 16 /2, conv3 16 /2, conv3 32 /2, FC 128→10 | 8,840 | 150+50 | 350 | 71.04 | 60.64 | 69.28 | 69.28 | 100.00 | 212 |
| `lenet32` | 3×32×32 signed (normalised) | conv3 16 /2, conv3 32 /2, conv3 32 /2, FC 512→10 | 19,640 | 150+50 | 391 | 82.07 | 67.42 | 80.90 | 80.89 | 99.98 | 848 |
| `mlp` | 3×16×16 signed | FC 768→64 (+bias, no BN), FC 64→32 (BN1d), FC 32→10 | 51,767 | 150+50 | 333 | 57.56 | 55.01 | 56.78 | 56.78 | 100.00 | 808 |
| `bottleneck` | 3×16×16 **unsigned** (x/255, 2×2 avg) | conv3 16 /2, conv1 8, conv3 16 /2, conv1 32, conv3 p0 32 (4×4→2×2), FC 128→10 | 13,058 | 150+50 | 210 | 73.70 | 58.16 | 70.46 | 70.46 | 100.00 | 276 |
| VGG16-sq (reference) | 3×32×32 signed | 13 conv, FC | — | — | — | 95.71 | — | — | 95.68 | 99.36 | 158,825 |

All convs are 3×3 with padding 1 unless marked (`conv1` = 1×1 p0, `p0` = padding 0); `/2` = 2×2 max-pool. The VGG row is from `software/final/requant_sweep.txt`. Preprocess CIFAR uint8 images with `models.prepare(name, x_uint8)` and load a trained model with `models.load(name)`.

## Backend

`backend.compile_graph(graph, x, ref, hw=HwConfig(), check="layer") -> ir.Program`; `backend.write_cmd(prog, path)` writes the command file for `tools/assemble_prog.py`. It emits WS code for the 8×8, 4-bit core and must be assembled and played at `prog.psum_bw` (24). `ref` is `reference.run(graph, x)`: every tensor it holds is first compared with the backend's own integer evaluation (`backend.evaluate`), so a frontend/backend disagreement is a `ValueError` at compile time, not a failed simulation. `check="layer"` puts an `XMEM_CHECK` on every code word a layer writes (requant codes, pre-pool codes, pooled codes); `"final"` checks only the last op's outputs. Raw outputs (a final Linear or conv without requant) are always checked on `sfp_out` (ACC_RAW, `SFU ... expect=`).

**Lowering.** A Conv stays a conv (any Ci, Co, kernel, stride, padding). A Linear on a [C, H, W] map is a conv with an H×W kernel, padding 0 and a 1×1 output: element c·H·W + h·W + w of the torch flatten is channel c of pixel (h, w), so the conv's pixel layout feeds it with no data movement. A Linear on the graph input is a 1×1 conv on one pixel with C·H·W channels (the host packs the flattened input, 8 elements per word). Channels are zero-padded to multiples of 8 (weights and constants 0, so padded lanes compute 0).

**Layout.**

| Memory | Contents |
|---|---|
| xmem 0x000..0x3FF | Activation maps: one word per padded pixel per 8-channel group, lane r = channel 8g+r, address `base + (g·PH + y)·PW + x`. Input map at one end, the next layer's padded input map at the other (ping-pong); the zero border is filled with `FILL` after the layer's last input read |
| xmem 0x400.. | Weights: 8 words per pass (o, g, kh, kw), word t = output channel 8o+t, lane r = input channel 8g+r (as `regress_gen.ws_weight_words`). The whole layer when it fits 1024 words, else one output group at a time, else chunks of passes. A max-pool temp that has no room in the activation region goes in the free tail |
| pmem 0.. | Pass psums: pass j of a batch at `j·C`, C = (R−1)·s·PW + (Wo−1)·s + 1 pixels: each pass streams only the input pixels its kernel position uses, starting at padded pixel (y0·s+kh, kw), so output (y, x) reads `j·C + (y−y0)·s·PW + x·s` in every pass (the `acc_address.txt` scheme, each pass shifted to its first used pixel; 22 instead of 36 pixels per pass for the squeezed layer). With `WS_GATHER` (default, section "Plan search, WS gather, shared im2col words") a pass streams only the R·Wo pixels its outputs use and stores them contiguously: C = R·Wo, output (y, x) reads `j·C + (y−y0)·Wo + x` (16 per pass for the squeezed layer) |
| pmem top | Raw partial sums, one word per output pixel of the band, when the passes need more than one batch |

**Schedule of a layer.** For each band of R output rows, for each output group: per pass `RESET 1`, `PRELOAD_W`, `GEMM_TILE WS` bursts of ≤ 64 pixels each (`pix=<the used pixels>` when gathered, else `act= n=`) followed by `STORE_PSUM`; then per output pixel one SFU window over all its pass words (and the previous partial). Batches before the last write raw partial sums (ACC_RAW, `SFU addrs=.. wb=..`); the last batch runs `PARAMS` (once per output group) and `REQUANT addrs=.. xwb=..`, which writes the codes into the next layer's padded layout (or into a pool temp). A max-pool then runs on the band: `CONFIG sfu_op=3`, `POOL addrs=<4 temp words> xwb=<next layout>`. The first layer's passes run under `CONFIG act_signed=1` when its input is signed (the CONFIG waits for quiet, §15.1 rule).

**Memory plan.** R is chosen by a small cycle model (`band_cost`: pass overhead, 4 cycles per streamed pixel, SFU window lengths), or with `search=True` by the exact estimate of every emitted plan, among the band sizes that fit pmem (bands of an even number of rows when a 2×2 max-pool follows, so a band pools on its own). In xmem, in order of preference: input, output and pool temp side by side; for the graph input (or any input in host RAM), streamed band by band from the host into a band buffer (halo rows loaded twice, counted in `bus_words`); output map overlapping the input map, accepted only if every shared address is written after its last read (checked on the emitted program). Else host spill (next paragraph), and without it (`backend.HOST_SPILL = False`) `ValueError("... does not fit xmem ...")`.

**Host spill** (`backend.HOST_SPILL`, on; measured results in `../../docs/results.md`). Asked for only when the plans above find nothing, so a program that fits is unchanged (`tests/test_compiler_spill.py` checks 131 programs byte for byte against hashes recorded before spill existed). The layer's input and/or output map lives in host RAM. `spill_plan_candidates` enumerates tiles of R × C output pixels × input {resident map, host} × output {resident map, `Window`} and ranks them with `spill_cost`; OS gets the window as an output placement. A host input is loaded per tile into a compact buffer of only the tile's real pixels (every zero-padding pixel of the gathered `pix=` list reads one shared zero word), all channel groups once per tile or, when that does not fit, one batch of groups per output group and batch (the batch's passes are whole groups; the next batch's words go in while the previous batch's partial-sum windows run on pmem). A `Window` holds one output group of one tile; each code written there is checked where it is written (`XMEM_CHECK`, also with `check="final"`), so the reference values a later layer's `LOAD`s carry are confirmed by the program. Weights that do not all fit stream through a ring of pass slots in execution order, each slot reloaded right after its pass, in the reset tail. The PCIe runtime plays such a program in jobs and loads the next layer's input from the codes the device wrote (`pcie/python/README.md`). VGG16-sq compiles to 11,282,504 cycles (`tools/compile_model.py --model vgg16_sq --no-sim`, checkpoint from `$W284_VGG_CKPT`).

**Assembler commands added** (`tools/assemble_prog.py` docstring; existing commands unchanged, `make regress` 17/0/2, `regress_gen.py` reproduces the committed `.cmd` files):

| Command | Cycles | Does |
|---|---|---|
| `PARAMS m=<M0..M7> b=<B0..B7> s=<S>` or `PARAMS <13 hex words>` | 13 | `sfu_param_wr` words in the §7 order (M pairs, B, S) |
| `REQUANT addrs=<a,..> xwb=<addr> [expect=<hex>]` | n + 4 (+1) | reset, n pmem reads with `acc` one behind, one idle word (latency 2), `x_src` write of `code_out` (CHECK_XSRC), optional `XMEM_CHECK` |
| `POOL ... [expect=] [xwb=<addr>]` | n + 3 | `xwb` writes the pooled codes in the first word after the last `acc` |
| `SFU addrs=.. [expect=] [wb=]` | | `expect` is now optional (raw partial sums written back unchecked) |
| `FILL <addr> <n> [<hex>]` | n | n bus writes of one word (zero borders) |
| `REQUANT_POOL addrs=<a,..;b,..;..> xwb=<addr> [expect=<hex>]` | n + 5 (+1) | requantize + 2×2 max-pool in one window (`sfu_op` 5 on the first read of pixels 1..3, 2 otherwise; latency 3), for `SFU_POOL_FUSE` |

**Stats** (`Program.stats`): `array_passes`, `gemm_bursts`, `weight_loads` (PRELOAD_W), `param_loads`, `sfu_windows`, `sfu_accumulations` (acc cycles), `bus_words` (LOAD, FILL, PARAMS), `macs` (useful MACs), `xmem_act_high`, `xmem_w_high`, `pmem_high`, `xmem_checks`, `sfp_checks`, `command_lines`, and `layers` (per layer: the same counts plus band rows, batches, pixels per pass, streamed input, overlap, region bases).

**Tests.** `software/tests/test_compiler_backend.py` builds graphs by hand with a numpy reference (qvgg `requant_code`); `W284_RTL=1 pytest tests/test_compiler_backend.py -k rtl` (or `python tests/test_compiler_backend.py --run`) assembles and plays each case with `make prog` at psum_bw 24 (VCD off). Cases: 3×3 conv 8→8; signed Ci=3 → Co=16; Ci=16; 1×1; conv + requant + max-pool; two chained convs; conv + pool + final Linear; Ci=16 10×10 (2 bursts per pass, 2 pmem batches); streamed input + band pooling + overlapping maps (activation region cut to 160 words).

**RTL results** (first version: real RTL, `make prog`, psum_bw 24, `check="layer"` unless noted; WAIT-bit programs, cycles include the WAIT cycles, equal to the sequential static schedule; command files in `hardware/compiled/examples/`; the tight static placement's counts are in "OS and mode selection" below):

| Case | What it covers | Result | Cycles (wait) | Checks |
|---|---|---|---|---|
| `conv1x1` | 1×1 conv 8→8, 5×5 | PASS | 346 (16) | 51 |
| `conv3x3_c8` | 3×3 conv 8→8, pad 1, 4×4 | PASS | 1,499 (144) | 33 |
| `linear_final` | conv + pool, then Linear 32→10 raw sums (ACC_RAW) | PASS | 2,083 (400) | 43 |
| `conv_pool` | conv + requant + 2×2 max-pool | PASS | 2,744 (144) | 91 |
| `conv_ci16` | Ci = 16 (two input groups, 18-word SFU windows) | PASS | 2,894 (288) | 33 |
| `conv_signed_c3_co16` | signed Ci = 3 input (act_signed), Co = 16 (two PARAMS tiles) | PASS | 4,016 (288) | 101 |
| `chain2` | two chained convs (x_src write-back into the next padded layout) | PASS | 4,032 (288) | 101 |
| `big_batched` | Ci = 16, 10×10: 118 pixels per pass (2 bursts), 2 pmem batches with raw partials | PASS | 12,391 (288) | 201 |
| `stream_overlap` | 160-word activation region: streamed input bands, band pooling, two overlapping map pairs | PASS | 19,826 (1,008) | 577 |
| `lenet16` shape, `check="final"` | 3 conv + pool, 2 output groups, Linear 128→10 | PASS | 59,971 (3,544) | 883 |
| `bottleneck` shape, `"final"` | 1×1 / 3×3 / padding-0 convs, Linear | PASS | 55,719 (6,106) | 947 |
| `mlp` shape, `"final"` | Linear 768→64 on the flattened input, 64→32, 32→10 | PASS | 55,270 (25,856) | 15 |

The trained `lenet16` of `models.py` (frontend `from_torch` + `reference.run` on one random CIFAR-sized input) also compiles and PASSes, 59,971 cycles; all four trained example models compile (`lenet32` uses streaming and overlap). Simulation runs at roughly 150-200 cycles per second, so a 60k-cycle model takes about 5 minutes.

**Limits.** OS reads the graph input from host im2col words and chained layers through the transposed L0 write, which is slower than WS there, so `auto` keeps WS on every chained layer of the example models (section "OS and mode selection"); OS never overlaps input and output maps. The command files leave the waits (PRELOAD_W, GEMM_TILE, STORE_PSUM wait for quiet / OFIFO) to the assembler; `run.py` assembles them with `--static`, so the programs are statically scheduled (see "Static schedule" below; the cycle counts are unchanged). A Linear loads one 8×8 weight tile per 8 inputs × 8 outputs and streams one pixel through it, so it is weight-load bound (a chained Linear in OS, through `l0_tr`, is 1.3–1.5× slower still). Maps that do not fit even with streaming and overlap spill to host RAM (above); with spill off they raise "does not fit". Max-pool with kernel ≠ stride runs as a single band. Residual connections are out of scope.

## How to run

`tools/compile_model.py` (logic in `run.py`, importable: `run.run_model`, `run.run_many`, `run.compile_model`, `run.simulate`) runs a trained example model on CIFAR-10 test images end to end: `models.load` → `models.prepare` + `frontend.input_codes` → `from_torch` → `reference.run(psum_bw=24)` → `compile_graph` → command file → `assemble_prog.py --psum-bw 24 --static` → `make prog` with `+static` (VCD off) → PASS/FAIL, cycles, host logits from the reference raw sums (exact on a PASS, since the RTL checked them), and the 4-bit torch model's prediction. From the repository root, CPU only:

```sh
software/.venv/bin/python tools/compile_model.py --model lenet16 [--image-index 0[,1,..]] [--mode auto|ws|os[,..]] [--check final|layer] [--out DIR] [--no-sim] [--jobs N] [--data DIR] [--no-static]
software/.venv/bin/python tools/compile_model.py --all --image-index 0,1 --jobs 8
software/.venv/bin/python tools/compile_model.py --m1 --mode ws,os [--psum-bw 16] [--no-static]
```

`--mode` (default `auto`) is passed to `backend.compile_graph`; with a mode other than `auto` the run directory is `DIR/<model>_<mode>_img<i>/`. `--m1` runs the M1 squeezed layer against `hardware/vectors/out.txt` (section "OS and mode selection").

One summary line per run (`cycles N (lines N-2, static ok)`); files in `DIR/<model>_img<i>/` (`.cmd`, `program.txt`, `expect.txt`, `run.log`, `report.json`) and `DIR/report.json` (default `DIR` = `hardware/build/compiled/`). CIFAR-10 comes from `--data`, `$W284_CIFAR_ROOT` or `software/data` (the pickle is read directly, nothing is downloaded). Exit status 1 if a run fails. `tests/test_compiler_run.py` covers compile + assemble of every model (no RTL).

## Static schedule

Compiled programs are statically scheduled (`hardware/docs/interfaces.md` §10): no WAIT bits, one program line per clock, so the cycle count is the line count (the player adds 2 trailing idle cycles: cycles = lines + 2). `run.py` and `tools/compile_model.py` do this by default; `--no-static` (`static=False`) keeps the old WAIT-bit programs.

**How.** The backend's command files are unchanged. `tools/assemble_prog.py --static` has two placements.

*Tight (default).* `tools/static_sched.py` places every operation of every command at the earliest cycle the RTL allows, with one in-order cursor per resource (xmem port, pmem port, array tokens, OFIFO reads), so commands overlap: a pass's executes follow its fill one cycle behind, its stores run under the executes (`ofifo_rd` every cycle, in the cycle the vector's last column is captured), the next pass's reads and the reset sit in the store's tail, SFU windows run back to back, OS tiles overlap drain and store with the next fill. The rules, and the two limits kept at their documented values (`act_signed` at E + 17, the mode-change sequence), are in `hardware/docs/interfaces.md` §10.1. Programs that test the mode guard (`EXPECT_MODE_ERR 1`) and `--bubbles` runs keep the sequential placement.

*Sequential (`--placement seq`, the schedule before the tight placement).* Each command after the previous one: each place where the assembler would set a test-only WAIT bit becomes the exact number of idle words the player would have waited (each keeps the line's mode, act_signed and sfu_op bits, as the player's own idle words do), so the cycle count equals the WAIT-bit program's. The counts come from a cycle model of the core in the assembler (`Timing`), stepped over the final program, `--bubbles` included:

| Wait (WAIT bit it replaces) | Condition | Earliest line t |
|---|---|---|
| quiet (WAIT_QUIET: CONFIG, PRELOAD_W before and after, GEMM_TILE, OS chunks, DRAIN_OS) | L0 and IFIFO empty, corelet `inflight` = 0 | t > last load/execute/os_drain + rows + cols (`inflight` = 16, interfaces.md §13.4); t > last l0_rd + rows, last ififo_rd + cols (skewed pops, §13.1) |
| OFIFO (WAIT_OFIFO: each `ofifo_rd` of STORE_PSUM) | `ofifo_valid` shows the next vector, not already popped | WS: t > its execute + rows + cols (last column captured 16 edges after the execute, §5); OS: t > its os_drain (§6); and t ≥ previous ofifo_rd + 2 (pop one edge after the read, §13.2) |

A RESET word clears the model (FIFOs, `inflight`, tokens in the array, mode); the mode register is modelled with corelet `busy`, so a rejected mode request (`mode_switch`) does not change it. Every count is exact for the programs the assembler writes (every L0 / IFIFO pop finds data); otherwise the L0 / IFIFO term would be an upper bound, still sufficient. A wait that could never end (data left in L0, `ofifo_rd` with no result in flight) is an assembler error.

**Static schedule validation.** `hardware/tb/core_prog_tb.v` run with `+static` (`make prog ... PLUSARGS=+static`; `run.py` passes it) fails any WAIT bit, requires corelet `quiet` at every line the assembler marked with a `#! quiet` directive, and checks every cycle what the RTL needs: no OFIFO pop of an incomplete vector, no pop of an empty L0 row or IFIFO column, no write into a full FIFO. (It used to require `ofifo_rd` words 2 cycles apart; that is a handshake of the WAIT-bit programs, not an RTL limit, `interfaces.md` §13.2.) A static program with one cycle too few fails with a `MISMATCH static: not quiet` / `MISMATCH phys: ...` or a data mismatch. `make limits` (hardware/) shows that each tight-placement limit is exact: with any one moved one cycle tighter (`assemble_prog.py --slack NAME=-1`) the RTL run fails, and the normal run passes. `run.py` counts a static run as passed only if the player passes, played no wait cycle and cycles = lines + 2 (`static_ok` in `report.json`).

**Results.** `make regress-static` (hardware/) assembles every program of `regress/tests.txt` with `--static` and plays it with `+static`; with the tight placement every line passes, and the programs are much shorter than with the sequential schedule (e.g. `ws_squeezed` 901 vs 2,299, `os_tiled` 1,868 vs 2,836, `video_passes` 3,461 vs 8,859, `cc_conv_pool` 1,145 vs 2,384 (1,235 vs 2,744 before the WS gather); the `--bubbles` lines and `mode_switch` keep the sequential placement and its counts). `tests/test_assemble_static.py` checks the sequential placement without the RTL; the tight one is checked on the RTL by `make regress-static` and `make limits`. The trained models through `tools/compile_model.py` (CIFAR-10 test image 0, `final`, WS only), tight against sequential:

| Model | Tight: lines | Tight: cycles | Sequential static (= WAIT bits): cycles (wait) | Pred. RTL = torch |
|---|---|---|---|---|
| `lenet16` | 24,786 | 24,788 (26,228 before the WS gather) | 59,971 (3,544) | cat |
| `bottleneck` | 23,952 | 23,954 (24,998) | 55,719 (6,106) | dog |
| `mlp` | 28,434 | 28,436 (same program) | 55,270 (25,856) | cat |
| `lenet32` | 126,778 | 126,780 (131,676) | 307,921 (13,456) | cat |

## OS and mode selection

The backend emits output-stationary (OS) code and can pick WS or OS independently for each layer.

```python
prog = backend.compile_graph(graph, x, ref, hw, check="final", mode="auto")   # 'ws' | 'os' | 'auto' (default)
prog.stats["modes"]                 # e.g. ['os', 'ws', 'ws', 'ws']
prog.stats["layers"][i]             # mode, os_source, os_legal, os_reason, est_cycles, est_cycles_ws, est_cycles_os, k, ...
prog.stats["est_cycles"]            # cycles of the whole program (static placement, tail included) = RTL cycles
```

`mode="ws"` emits exactly the first version's programs (a test compares them line for line with `hardware/compiled/examples/`). `mode="os"` uses OS on every layer where an OS plan fits and WS elsewhere. `mode="auto"` emits both variants of each layer and keeps the cheaper one. `run.run_model(..., mode=)` and `tools/compile_model.py --mode auto|ws|os[,..]` pass it through. New stats: `os_tiles` (CLEAR_OS_ACC … DRAIN_OS groups), `os_chunks` (IFIFO/L0 refills of ≤ 64), `mode_switches`.

### OS lowering

It follows the working regression programs (`tools/regress_gen.py`: `os_layout`, `os_squeezed_tiles`, `os_tiled`). A Linear is the same conv as in WS (1×1 on one pixel for the graph input, an H×W kernel on a map). L0 row m must receive A[position m, k] for k in order, and there are two sources (`os_source`):

- **`host`**: the graph-input layer. The host packs im2col words (lane m = A[m, k]), plain L0 writes.
- **`l0_tr`**: every chained layer. Its input is the map the SFU wrote on chip, one pixel word per 8 channels. The transposed L0 write (`rtl/buffers/l0.v` `tr`, control bit 42) puts one pixel word into one L0 row as 8 entries, so for each (kh, kw, channel group) the 8 pixel words of the tile's positions give 8 reduction steps to all 8 rows.

| Item | OS |
|---|---|
| Array | row m = output position, column n = output channel; one tile = ≤ 8 positions × 8 channels |
| Reduction | `host`: K = Ci·Kh·Kw over the **real** input channels, k = (kh·Kw + kw)·Ci + c (no padding of Ci to 8, so a 3-channel first layer has K = 27 rather than 9 passes of 8 lanes). `l0_tr`: K = Kh·Kw·8·⌈Ci/8⌉, k = ((kh·Kw + kw)·G + g)·8 + c |
| Weights | K IFIFO words per output group (lane n = output channel 8o+n) at 0x400. All groups stay resident when g_out·K ≤ 1024 words, else one group at a time (the `mlp`'s 768→64 Linear: 8 × 768 words, reloaded per group, the same bus words as WS) |
| Activations | `host`: im2col words (word k, lane m = the input code that position m multiplies with k), loaded one band of output rows at a time into a buffer at the input end of the activation region; with `OS_IM2COL_SHARE` (default; stride 1, Wo a multiple of 8 or dividing 8) the words are shared between kernel rows, so a band loads (row groups − 1)·rpt + Kh input rows × Kw × Ci words per block of 8 positions instead of Kh·Kw·Ci per tile. `l0_tr`: none loaded; `GEMM_TILE OS tr=<K pixel-word addresses>` reads the resident input map (rows of a partial tile repeat position 0, their sums are dropped) |
| Per tile | `CLEAR_OS_ACC`, `GEMM_TILE OS act= w= k=K` or `tr= w= k=K` (the assembler splits it into chunks of ≤ 64), `DRAIN_OS`, `STORE_PSUM` of 8 vectors at pmem (o·tiles + t)·8; OFIFO entry i is row 7 − i |
| SFU | per output group: `PARAMS`, then one window of **one** pmem word per output (REQUANT into the next layer's layout or the pool temp; ACC_RAW or ACC_RELU checked on `sfp_out` for raw outputs), then the band's max-pool, all as in WS |
| Bands | rows per band from `os_band_cost` among the sizes whose im2col buffer (`host`), output map and pool temp fit xmem next to the input, without overlap, and whose tiles fit pmem (even rows before a 2×2 pool). A chained layer whose maps only fit overlapping (`lenet32` layer 4, `stream_overlap` layers 2–3) has no OS plan and stays WS |
| Mode change | `CONFIG mode=OS act_signed=..` at the start of the layer and `CONFIG mode=WS` at the start of the next WS layer: only at layer boundaries, with the CONFIG's wait for quiet. The SFU windows reset the core inside an OS layer; `mode_ctrl` returns to WS on reset and re-applies OS on the next word, when the core is idle (no `mode_err`: every program ends with `EXPECT_MODE_ERR 0`) |

**Transposed L0 write.** The transposed write is implemented in `l0.v` and tested by `l0_tb`. `GEMM_TILE OS` takes `tr=<K addresses>` instead of `act=` (`tools/assemble_prog.py`). One pixel word takes a 9-cycle slot: xmem read, `l0_wr` + `l0_tr` with the word, then L0 is busy for 8 cycles pushing its lanes. The chunk's IFIFO weight word is read and written in the first free cycles of each slot, so the weights cost nothing extra. Each group of 8 words leaves L0's row counter back at row 0, and the `Timing` model of `--static` now counts a transposed word as one L0 entry per row (it raised an error on `l0_tr` before). It works in RTL: `chain2`, `linear_final` and `mixed` in `os` mode, with a chained conv, a chained conv + pool and chained Linears all through `l0_tr`, PASS with `+static`; the four trained models in `os` mode PASS too (`RESULTS_OS.md`); and `cc_os_tr_chain2` is a regression line.

A tile needs K pixel words, about 9K cycles to fill L0, against K cycles of execution and K words for a host-packed tile. Feeding L0 at 8 entries per 9 cycles limits OS on chained layers to about 7 MACs/cycle, below what WS reaches on the same layers once a pass streams more than a few pixels. So `auto` keeps WS on every chained layer of the four models (OS through `l0_tr` is estimated 1.96–3.46× slower per layer with the tight placement and the WS gather, 1.06–1.92× with the sequential schedule; closest: `bottleneck` layer 14, 32→32 3×3 on 4×4; table in `RESULTS_OS.md`). It would win only if L0 accepted a transposed word per cycle, or if fills overlapped execution, which the static schedule does not do yet. `backend.L0_TRANSPOSED_WRITE = False` restricts OS to the graph input again.

### Choosing the mode

`compiler/cycles.py` estimates a command list's cycles without the RTL. It runs the real assembler (`tools/assemble_prog.py`, class `Asm`) in-process to validate the commands and places them with the assembler's own static placement (`tools/static_sched.py`; `placement="seq"` steps the sequential model `Timing` instead). The estimate is therefore the static program's cycle count by construction. For each layer where OS is legal, `compile_graph` emits the WS and the OS variant from the same emitter state (the mode switch into the layer included), estimates both from an idle core and keeps the lower one: a greedy per-layer choice. With the tight placement neighbouring layers overlap, so the program total `stats["est_cycles"]` is placed once over the whole program (`cycles.program_estimate`), and each layer also gets `est_marginal`, its cost in place; `est_head` + the marginals + `est_end` + 2 = `est_cycles` exactly. Compiling both variants is cheap (the four models compile in 1–20 s each).

Before the static schedule existed, a 3-constant model was calibrated on RTL wait counts: a WAIT_QUIET ends 17 cycles after the last load/execute/drain word, a WS execute's OFIFO vector is ready 17 cycles after it, and an `os_drain` vector 2 cycles after it. It was exact on every WS and OS program of the sequential schedule. It stays as the fallback for an assembler without `Timing`, and a test checks that it agrees with `estimate(..., placement="seq")`.

**Unit cases in RTL** (`tests/test_compiler_backend.py`, `check="layer"`, psum_bw 24, static schedule with `+static`, real RTL). Every run PASSes with `static ok`. Every cycle count equals `stats["est_cycles"]` and the WAIT-bit run of the same program. `W284_RTL=1 pytest tests/test_compiler_backend.py -k rtl` plays both modes.

| Case | What | WS cycles | `os` cycles | Layer modes in `os` | `auto` picks | `auto` cycles | `auto` speedup | Checks | Tight alone: WS / `os` / `auto` | Sequential: WS / `os` / `auto` picks |
|---|---|---|---|---|---|---|---|---|---|---|
| `conv3x3_c8` | 3×3 conv 8→8, 4×4 | 663 | 581 | OS | OS | 581 | 1.14× | 33 | 717 / 605 / 605 | 1,499 / 896 / OS |
| `conv_signed_c3_co16` | signed Ci=3 → Co=16, 5×5 | 1,655 | 845 | OS | OS | 845 | 1.96× | 101 | 1,799 / 845 / 845 | 4,016 / 1,505 / OS |
| `conv_ci16` | Ci=16 → 8, 4×4 | 1,284 | 1,061 | OS | OS | 1,061 | 1.21× | 33 | 1,392 / 1,109 / 1,109 | 2,894 / 1,582 / OS |
| `conv1x1` | 1×1 conv 8→8, 5×5 | 168 | 283 | OS | WS | 168 | 1.00× | 51 | 168 / 283 / 168 | 346 / 488 / WS |
| `conv_pool` | conv + requant + 2×2 pool | 1,145 | 1,387 | OS | **WS** | 1,145 | 1.00× | 91 | 1,235 / 1,387 / 1,235 | 2,744 / 2,142 / OS |
| `chain2` | two chained convs | 1,679 | 3,879 | OS/OS (`l0_tr`) | **WS/WS** | 1,679 | 1.00× | 101 | 1,823 / 3,879 / 1,823 | 4,032 / 5,027 / OS/WS |
| `linear_final` | conv + pool, Linear 32→10 raw | 971 | 1,268 | OS/OS (`l0_tr`) | OS/WS | 893 | 1.09× | 43 | 1,025 / 1,292 / 917 | 2,083 / 1,726 / OS/WS |
| `mixed` | signed conv 3→16, conv 16→8 + pool, Linear 128→24, Linear 24→10 | 8,368 | 16,926 | OS/OS/OS/OS (`l0_tr`) | OS/WS/WS/WS | 6,677 | 1.25× | 425 | 8,872 / 17,052 / 7,055 | 20,461 / 21,031 / OS/WS/WS/WS |
| `big_batched` | Ci=16, 10×10 | 4,692 | 6,247 | OS | **WS** | 4,692 | 1.00× | 201 | 5,316 / 6,247 / 5,316 | 12,391 / 9,324 / OS |
| `stream_overlap` | 160-word act region, 3 layers | 8,195 | 6,529 | OS/WS/WS (overlapping maps: no OS plan) | OS/WS/WS | 6,529 | 1.26× | 577 | 8,717 / 6,889 / 6,889 | 19,826 / 14,234 / OS/WS/WS |

Real RTL, tight static placement (2026-12-01). With the sequential schedule OS won wherever the first layer had a 3×3 kernel; with the tight placement WS lost more of its overhead (2-cycle OFIFO reads, quiet waits, fill-then-execute) than OS, so the selector now keeps WS on three of those cases (bold). The WS gather and shared im2col words (section "Plan search, WS gather, shared im2col words") shorten the cases further and leave the choices as they are. OS keeps a large lead where the input has few channels (`conv_signed_c3_co16`: K = 27 instead of nine passes that carry 3 of 8 rows). WS still wins the 1×1 conv on 25 pixels: one pass, against 4 OS tiles that each stream their weights.

### M1 through the compiler

`tools/compile_model.py --m1 --mode ws,os` (`run.compile_m1`, `run.run_m1`) builds the squeezed VGG layer (`features[27]`: 8→8, 3×3, padding 1, 4×4 output) as a one-op graph on `hardware/model_export/x_int.npy` and `w_int.npy`. The IR needed one addition: `ir.Conv.relu` (default `False`, so existing graphs are unchanged). A Conv with no requant and `relu=True` outputs max(acc, 0); `reference.run_op` and `backend.evaluate` apply it, and the backend checks it under ACC_RELU (`sfu_op` 0) on `sfp_out`. At compile time `compile_m1` checks three things: the reference equals `hardware/vectors/out.txt` and `model_export/psum_relu_int.npy`, and the program's 16 `sfp_out` expectations, in output-pixel order, are the `out.txt` words bit for bit (psum_bw 16, the 16-bit lanes of `out.txt`). The simulation then checks the hardware against them.

| Mode | Layer modes | Result | Cycles (= lines + 2) | sfp_out checks = `out.txt` words |
|---|---|---|---|---|
| `ws` | WS | PASS, static ok | 646 (tight alone 700, sequential 1,453) | 16 / 16 |
| `os` | OS | PASS, static ok | 564 (tight alone 588, sequential 850) | 16 / 16 |
| `auto` | OS | PASS, static ok | 564 (tight alone 588, sequential 850) | 16 / 16 |

For comparison, the course-flow regression programs of the same layer take 778 (`ws_squeezed`, a full 36-pixel store per pass; 1,958 sequential) and 589 cycles (`os_squeezed_k72`; 849), without their verification lines. The compiled WS program streams only the 16 pixels each pass's outputs use (WS gather, `GEMM_TILE WS pix=`, as `tools/gen_video.py --gather` does for Part 2); the earlier implementation streamed the 22-pixel run from the first to the last used pixel.

`make regress` plays both (`cc_m1`, `cc_m1_os`), plus `cc_os_signed_co16` (OS, signed input, two output groups, PARAMS + REQUANT), `cc_auto_os_ws` (OS conv + pool, `CONFIG mode=WS`, WS Linear with raw sums in one run) and `cc_os_tr_chain2` (two chained OS convs, the second through `l0_tr`).

### C16: channel tiling (alpha 3)

`tools/compile_model.py --c16 [--requant] --mode ws,os,auto [--export DIR] [--vectors DIR]` (`run.tiled_graph`, `run.compile_c16`, `run.run_c16`) builds the same layer retrained at 16 → 16 channels as a one-op graph on `hardware/model_export_c16/` and runs it on the unchanged 8×8 core as 2 × 2 channel tiles: WS has 2 input × 2 output tiles × 9 = 36 passes and 18 pass words per output; OS has 2 output-channel × 2 position tiles with K = 144 accumulated in the PEs (chunks of 64 + 64 + 16). Raw mode (ReLU of the raw sums, ACC_RELU) proves at compile time that the reference equals `psum_int.npy` and `psum_relu_int.npy` and that the 32 `sfp_out` checks, in program order, are the words of `hardware/vectors_c16/out_otile0.txt` then `out_otile1.txt` (not compared, with a note, when that directory is absent or holds `#random_seed_284#` vectors). `--requant` ends the layer with `requant.json`'s M, B and the two tile shifts S: the reference codes and the 32 REQUANT checks must equal `next_codes_int.npy`; the count that differs from torch's `next_codes_torch.npy` is reported only (a 16-bit M can round a tie the other way). `auto` picks OS, and its command file equals `os`'s after the header line.

Real RTL, psum_bw 16, on a fake export in the agreed layout (`tests/test_compiler_c16.py` writes it; seeded random codes, requant constants from `qvgg.requant.integer_constants`). Every 16 → 16 run PASSes with the tight static schedule (`static ok`, 2026-12-01) and with WAIT bits (the sequential counts: 5,614 / 2,772 / 5,705 / 2,863; 576 wait cycles in WS, 192 in OS). The 8 → 8 rows are the M1 runs above. The schedule depends on the shapes only, so the cycle counts hold for the trained export.

| Layer | Mode | Cycles (= lines + 2) | Array passes | OS tiles | Weight loads | pmem words | Bus words | Utilisation |
|---|---|---|---|---|---|---|---|---|
| 8 → 8 (M1) | ws | 646 (tight alone 700) | 9 | 0 | 9 | 144 | 108 | 22.29% |
| 8 → 8 (M1) | os / auto | 564 (588) | 0 | 2 | 0 | 16 | 192 | 25.53% |
| 16 → 16 raw | ws | 2,454 (2,670) | 36 | 0 | 36 | 288 | 360 | 23.47% |
| 16 → 16 raw | os / auto | 1,812 (1,860) | 0 | 4 | 0 | 32 | 528 | 31.79% |
| 16 → 16 requant | ws | 2,488 (2,704) | 36 | 0 | 36 | 288 | 386 | 23.15% |
| 16 → 16 requant | os / auto | 1,859 (1,907) | 0 | 4 | 0 | 32 | 554 | 30.98% |

Utilisation = MACs / (64 · cycles), with the backend's MAC count (every kernel position of every output pixel: 9,216 for 8 → 8, 36,864 for 16 → 16). OS is 1.35× faster at 16 → 16 (1.15× at 8 → 8; 1.44× and 1.19× with the tight placement alone, 2.03× and 1.71× with the sequential schedule): WS pays 18 SFU reads per output, a psum store per pass and a reset before each weight load, OS one SFU read per output. `W284_RTL=1 pytest tests/test_compiler_c16.py -k rtl` plays all six programs and the course-flow `ws_tiled_export` / `os_tiled_export` (`tools/regress_gen.py`).

### Plan search, WS gather, shared im2col words

Three scheduling changes were measured with the exact static estimate (equal to RTL cycles) on the four models (image 0, `final`), M1 and C16, in `auto`, WS-only and OS-only:

| Change | Switch (default) | What | Kept because |
|---|---|---|---|
| WS gather | `backend.WS_GATHER` (on) | A WS pass streams the R·Wo pixels its outputs use (`GEMM_TILE WS pix=`) instead of the contiguous run from its first to its last used pixel, which includes the Kw − 1 border pixels between output rows (18% of the run on an 8×8 map, 27% on 4×4, for a 3×3 kernel with padding 1); psums stored contiguously, so a pass also needs fewer pmem words (one pmem batch instead of two for `big_batched`). Layers without border pixels (1×1, Linear) keep `act= n=` | never slower on any program; 2–8% fewer cycles on WS layers with 3×3 kernels |
| Shared im2col words | `backend.OS_IM2COL_SHARE` (on) | Word (kh, kw, c) of the OS tile at output row y is word (kh−1, kw, c) of the tile one row group lower: the host loads each band's input rows once per (kw, c), in a layout that keeps every tile's K words contiguous (`GEMM_TILE OS act= k=` unchanged) | never slower; 20–33% fewer bus words on the models, and taller bands where the im2col buffer limited them (`lenet32` layer 0: 2 → 8 rows, `PARAMS` 32 → 8) |
| Plan search | `compile_graph(search=True)`, `backend.PLAN_SEARCH`, `tools/compile_model.py --search` (off) | Every legal WS / OS band plan of a layer is emitted and placed, and the one with the fewest exact cycles is kept, instead of the first legal plan in `band_cost` / `os_band_cost` order | off: it changes only `lenet32` (layer 4: 6-row bands in one pmem batch instead of 8-row bands in two; 1.2% in `auto`, 1.8% WS-only) and costs 3× the compile time |

An earlier prototype also used row-aligned WS bursts. Gathering saves the same cycles or more without requiring plan search, so the row-aligned variant is not used.

Cycles (exact estimate; every RTL run below matched it), before → after these changes; bus words are in brackets where they change:

| Program | `auto` | WS-only | OS-only | `auto` with `--search` |
|---|---|---|---|---|
| `lenet16` | 20,616 → **19,101** (−7.3%) [2,280 → 1,714] | 26,228 → **24,788** (−5.5%) | 43,091 → **42,512** (−1.3%) [2,280 → 1,714] | 19,101 |
| `lenet32` | 110,602 → **104,086** (−5.9%) [7,114 → 4,786] | 131,676 → **126,780** (−3.7%) | 175,077 → **170,577** (−2.6%) [7,114 → 4,786] | 102,822 (−7.0%) [4,838]; WS-only 124,472 [5,036] |
| `mlp` | 20,791 (same program) | 28,436 (same) | 22,666 (same) | 20,791 |
| `bottleneck` | 19,347 → **18,267** (−5.6%) [2,755 → 2,215] | 24,998 → **23,954** (−4.2%) | 35,726 → **35,186** (−1.5%) [2,755 → 2,215] | 18,267 |
| M1 8→8 | 588 → **564** (−4.1%) [216 → 192] | 700 → **646** (−7.7%) | = `auto` | 564 |
| C16 16→16 raw | 1,860 → **1,812** (−2.6%) [576 → 528] | 2,670 → **2,454** (−8.1%) | = `auto` | 1,812 |
| C16 16→16 requant | 1,907 → **1,859** (−2.5%) [602 → 554] | 2,704 → **2,488** (−8.0%) | = `auto` | 1,859 |

Each change alone on the base, `auto` (WS-only where it is the only one that acts): gather −936 / −4,032 / 0 / −540 (`lenet16` / `lenet32` / `mlp` / `bottleneck`), M1 WS −54, C16 WS −216; shared im2col words −579 / −2,484 / 0 / −540, M1 −24, C16 −48; plan search 0 / −1,408 / 0 / 0 (on top of the other two: 0 / −1,264 / 0 / 0). `mlp` has no 3×3 layer and no WS pass with border pixels, so nothing changes there. `auto` picks the same layer modes as before on every program, and the all-assignments check (every one of the 2^L WS/OS assignments compiled with `mode=[...]` and placed) confirms greedy is optimal on all six programs, with and without the plan search and with the switches off.

Compile time of `compile_graph` (`auto`, one process, the machine busy with simulations): `lenet16` 1.8 s → 12.3 s with `--search`, `lenet32` 10.6 → 33.1 s, `mlp` 1.3 → 2.7 s, `bottleneck` 0.9 → 6.4 s, M1 and C16 under 0.5 s.

RTL (real core, `+static` physical monitors, cycles = estimate on every run): `lenet16`, `bottleneck`, `lenet32` in `auto` with every code word checked (`check="layer"`); `lenet16` and `bottleneck` also WS-only (`layer`) and OS-only (`final`); `lenet32` WS-only and OS-only (`final`); M1 and C16 (raw and requantized) in WS and `auto`; the backend unit cases (`W284_RTL=1 pytest`), `make regress` and `make regress-static` (the regenerated `hardware/compiled/examples/`).

### Requantize + 2×2 max-pool in one SFU window (off by default)

`backend.SFU_POOL_FUSE` (`tools/compile_model.py --pool-fuse`; off by default, so default programs are unchanged). For a layer with a 2×2, stride-2 max-pool, today's SFU work per pooled output is four REQUANT windows (each pixel's pass words → its code in the pool temp) and one POOL window (the four codes from xmem → the next layer's map). With the switch, each output group whose `M_c` are all ≥ 0 gets one `REQUANT_POOL addrs=<pixel 0 words>;<pixel 1>;<pixel 2>;<pixel 3> xwb=<dst>` instead: the SFU (`sfu_op` 5, REQUANT_MAXPOOL, `rtl/sfu/sfu.v`, `hardware/docs/interfaces.md` §7) sums each pixel's words, keeps the largest pixel sum and requantizes it, code valid in the third cycle after the last accumulate. Since the code `clamp(round_half_even((M·a + B) >> S), 0, 15)` is non-decreasing in `a` when `M` ≥ 0, REQUANT of the max is the max of the four codes, so the outputs are bit-identical; a group with a negative `M_c` keeps the two-window path (all four trained models have every `M_c` > 0). Pixels that floor pooling drops are not requantized at all. With `check="layer"` the pre-pool codes are no longer written, so they are not checked; the pooled codes are.

Real RTL (`+static`), image 0, `check="layer"`, every run PASS with cycles = estimate and prediction = torch:

| Model | `auto`: off → on | WS-only: off → on | Step-1 estimate (latency 3, `auto` / WS) |
|---|---|---|---|
| `lenet16` | 19,101 → **16,781** (−12.1%) | 24,788 → **22,852** (−7.8%) | 16,781 / 22,852 |
| `lenet32` | 104,086 → **93,398** (−10.3%) | 126,780 → **117,628** (−7.2%) | 93,398 / 117,628 |
| `bottleneck` | 18,267 → **16,123** (−11.7%) | 23,954 → **22,194** (−7.3%) | 16,123 / 22,194 |

`mlp` has no pooled layer and does not change. The "off" columns are the default programs. The estimate came from rewriting the default programs (the four REQUANT windows of a pooled output and its POOL replaced by one window over all the pixels' words, timed with one extra cycle) and placing them with the tight placement; the measured programs, emitted by the backend, take exactly those cycles. Moving the fold in front of the multiplier would reduce latency to two cycles and save one more cycle per pooled output, at the cost of a 24-bit compare on the REQUANT multiply path. The planner continues to reserve the pool temporary even though fusion makes it unnecessary.

### WS weight reuse (measured, not changed)

Within a band, the WS schedule already loads each 8×8 weight tile once and streams every pixel of the band through it (up to 2 bursts per pass). Weight tiles are reloaded only when a layer runs in several bands. In the four models (auto mode) that happens in one layer: `lenet32` layer 4 (16→32 on 16×16), with 144 `PRELOAD_W` for 72 tiles, from 2 bands of 8 rows. Full reuse needs one 16-row band, which needs 3 pmem batches (more raw partial-sum SFU windows). By the calibrated estimate that is 1.2% slower (119,052 vs 117,684 cycles); 6-row bands (216 loads) would be 1.4% faster. So the loss is in band choice, not loop order. Ranking WS plans by `cycles.estimate` instead of `band_cost` would gain 0.5–1.7% on the layers that have a choice. The default WS programs remain unchanged, so `mode="ws"` reproduces the earlier implementation. The large WS costs are the per-pixel psum store (2 cycles per pixel per pass) and the per-pass SFU reads, which OS removes, not the weight loads.

### Per-layer mode-selection results

Real RTL, tight static schedule with WS gather and shared im2col words (2026-12-01; "tight alone" omits those changes), image 0, `final` (all runs, per-layer data, M1, units: `hardware/compiled/RESULTS_OS.md`, `hardware/compiled/results_os.json`). Every run PASSes with `static ok` and cycles = estimate, and the hardware's prediction equals the 4-bit torch model's on all 24 model runs (images 0–2; `ws`, `os`, `auto`).

| Model | WS-only cycles | auto cycles | Speedup | `os` (all OS) cycles | WS util. | auto util. | WS bus words | auto bus words | auto layer modes | `os` layer modes | Tight alone: WS / auto / `os` | Sequential: WS / auto / `os` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `lenet16` | 24,788 | 19,101 | 1.30× | 42,512 | 20.99% | 27.24% | 1,830 | 1,714 | OS/WS/WS/WS | OS/OS/OS/OS | 26,228 / 20,616 / 43,091 | 59,971 / 42,221 / 54,139 |
| `lenet32` | 126,780 | 104,086 | 1.22× | 170,577 | 27.32% | 33.28% | 5,172 | 4,786 | OS/WS/WS/WS | OS/WS/OS/OS | 131,676 / 110,602 / 175,077 | 307,921 / 240,551 / 277,867 |
| `mlp` | 28,436 | 20,791 | 1.37× | 22,666 | 2.83% | 3.87% | 6,716 | 7,388 | OS/WS/WS | OS/OS/OS | same programs | 55,270 / 30,326 / 31,382 |
| `bottleneck` | 23,954 | 18,267 | 1.31× | 35,186 | 15.58% | 20.43% | 2,331 | 2,215 | OS/WS/WS/WS/WS/WS | OS/OS/OS/OS/OS/OS | 24,998 / 19,347 / 35,726 | 55,719 / 37,943 / 46,159 |

`auto` puts OS on the first layer (estimated 1.4–1.9× faster than WS on that layer; 1.9–2.4× with the sequential schedule) and WS on every chained layer, as before. The per-layer selection gains 1.22–1.37× over WS-only (1.19–1.37× with the tight placement alone, 1.28–1.82× with the sequential schedule): the tight placement shortened WS more than OS. `os` also runs the chained layers OS through `l0_tr` (`lenet32` layer 4 has no non-overlapping OS plan); that is 1.96–3.46× slower than WS per layer (1.87–3.21× with the tight placement alone, 1.06–1.92× sequential), because the 9-cycle transposed write is now the bound, so `os` is slower than WS-only on all models but `mlp`.

## WS-only results

All four trained models (the retrained checkpoints: 69.28 / 80.89 / 56.78 / 70.46 % integer accuracy) PASS in RTL on real CIFAR-10 test images with the tight static schedule (`static_ok` on every run, 2026-12-01), and the hardware's prediction equals the 4-bit torch model's on every run (full table, reproduction commands and per-layer data: `hardware/compiled/RESULTS.md`, `hardware/compiled/results.json`). WS only:

| Model | Images | Cycles | Sequential schedule cycles (idle words) | Array passes | Bus words | Utilisation | Sim wall | Correct / runs |
|---|---|---|---|---|---|---|---|---|
| `lenet16` | 0, 1 final; 2 layer | 24,788 (tight alone 26,228) | 59,971 (3,544) | 176 | 1,830 | 20.99% | 5 min | 3 / 3 |
| `lenet32` | 0, 1 final | 126,780 (131,676) | 307,921 (13,456) | 560 | 5,172 | 27.32% | 27-29 min | 2 / 2 |
| `mlp` | 0, 1 final | 28,436 (same program) | 55,270 (25,856) | 808 | 6,716 | 2.83% | 0.3 min | 2 / 2 |
| `bottleneck` | 0, 1 final; 2 layer | 23,954 (24,998) | 55,719 (6,106) | 240 | 2,331 | 15.58% | 4 min | 2 / 3 |

Utilisation = useful MACs / (64 · cycles). The cycle counts, checks, passes and bus words do not depend on the weights or the data; `layer` runs now take the same cycles as `final` runs (a check word only needs an idle port cycle). The WAIT-bit programs (`--no-static`) are unchanged and take the sequential schedule's cycles. `make regress` plays three of the compiled examples (`cc_conv1x1`, `cc_conv3x3_c8`, `cc_conv_pool`) as WAIT-bit programs; `make regress-static` plays them with the tight placement (168, 663, 1,145 cycles; 717 and 1,235 before the WS gather).
