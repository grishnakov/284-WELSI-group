# Results

Measurements use the real RTL (`STUBS=none`) unless noted otherwise. For `core_prog_tb`, cycle counts include its two trailing idle cycles. The PCIe device reports the same programs without those two cycles.

## Model and baseline core

| Item | Result | Source |
|---|---|---|
| 4-bit VGG16 test accuracy | 95.71% exact float64, last epoch; 96.11% with horizontal-flip TTA | [`software/final/RESULTS.md`](../software/final/RESULTS.md) |
| Squeezed-layer psum recovery | Mean absolute error 0.0 in exact float64; 2.7×10⁻⁸ in strict FP32 | `software/final/recover_psum.txt` |
| Course testbench | “No error detected”; 16/16 template outputs, 9/9 pass psums, 16/16 raw sums, and 16/16 ReLU store-backs | `make core` with `hardware/vectors/` |
| Stage 6 raw-sum store | ACC_RAW at `0x610 + onij`, checked against `accsum.txt` and `raw.txt` | `hardware/tb/core_tb.v` |
| Stage 7 ReLU store | ACC_RELU at `0x600 + onij`, checked against `writeback.txt` and `out.txt` | `hardware/tb/core_tb.v` |
| Integer requantization | 95.68% test accuracy with 16-bit M, 32-bit B, and 6-bit S; 99.36% of predictions match the float model | `software/final/requant_sweep.txt` |
| SFU max-pool | `maxpool`, `maxpool_psum24`, and `maxpool_bubbles` pass with 15 checks each | `make regress` |

## FPGA results

All builds target the Cyclone IV GX EP4CGX150DF31I7AD in Quartus Prime 19.1. Fmax is reported for the Slow 1200 mV 100C model. Power figures are vectorless estimates with low confidence.

| Configuration | Constraint and result | Resources | Power |
|---|---|---|---|
| Plain `corelet`, 16-bit | 12.5 ns met with +1.050 ns slack; 87.34 MHz Fmax | 28,327 LEs; 15,510 registers; 16 nine-bit multipliers | 377.45 mW at 74.07 MHz; 397.29 mW at 80 MHz |
| `corelet_timed`, 16-bit, SFU-store multicycle | 13.0 ns met with +1.064 ns slack; 83.78 MHz Fmax | 28,309 LEs; 16,010 registers | 354.87 mW at 74.07 MHz |
| Full 24-bit core, SFU-store multicycle | 13.2 ns met on 3/3 seeds; lowest Fmax 75.84 MHz | About 35,400 LEs; 20,848 registers; 458,752 memory bits; 32 nine-bit multipliers | 504.21 mW at 75.76 MHz |
| Full 24-bit core, all FIFOs in RAM with registered input-FIFO heads | 13.0 ns met on 3/3 seeds; 76.9 MHz clock | 14,286 LEs; 4,712 registers; 80 M9Ks | See `hardware/fpga/reports/infifo-ram-head/` |
| Eight full 24-bit cores, all FIFOs in RAM with registered heads and SFU-store multicycle | 13.17 ns met on 3/3 seeds; 75.93 MHz clock; Fmax 77.38/79.09/77.03 MHz | 115,822 LEs (77%); 640/720 M9Ks | 1.816 W at the constraint frequency |

The original 16-bit baseline corelet measured 74.41 MHz and 345.92 mW. Registered L0/IFIFO heads raised the later plain build to 84.09 MHz before the fused REQUANT_MAXPOOL SFU. Without the SFU-store timing exception, the full 24-bit core meets 15.0 ns (68.27 MHz). The exception is justified by the static schedule's two-cycle constant-stability rule in `hardware/docs/interfaces.md` §7.

Detailed path groups, seed sweeps, optional FIFO configurations, and build commands are in [`hardware/fpga/README.md`](../hardware/fpga/README.md). These are Quartus results, not board measurements.

## Verification

| Check | Result |
|---|---|
| `make compile` | All tops elaborate |
| `make units` | 12 `TB_PASS` results, including SRAM widths 32, 128, and 192 |
| `make core` | Pass on the real model vectors |
| `make core-tiled` | 36/36 pass psums, 32/32 template outputs, 32/32 raw sums, and 32/32 ReLU results; 10,571 cycles |
| `sfu_requant_tb`, 16/24-bit | 451/510 vectors checked with zero errors; 59 vectors exceed the 16-bit DUT and are skipped there |
| Software pytest | 233 passed, 26 skipped; 259 passed with RTL-backed compiler cases enabled |
| `make regress` | 33 passed, 0 failed, 5 skipped; four skipped runs are opt-in full-frame video programs |
| `make regress-static` | 33 passed, 0 failed, 5 skipped; static physical monitors enabled |
| `make limits` | Every normal schedule passes; each of nine one-cycle-tighter variants fails as expected |
| Full-frame video programs | Four pass with 2,049 checks each and zero mismatches |

## WS and OS cycle counts

The current programs use tight static placement. The compiled WS programs also use gather, and the compiled OS programs share im2col words. `python3 tools/cycle_breakdown.py --static` reproduces the course-flow comparisons.

| Program | Dataflow | Cycles | Useful MACs | Utilization | Earlier sequential schedule |
|---|---|---:|---:|---:|---:|
| `ws_squeezed` | WS | 778 | 9,216 | 18.5% | 1,958 |
| `os_squeezed_k72` | OS | 589 | 9,216 | 24.4% | 849 |
| `ws_tiled_16x16_psum24` | WS | 2,925 | 36,864 | 19.7% | 7,631 |
| `os_tiled_16x16_k144` | OS | 1,861 | 36,864 | 31.0% | 2,771 |
| Compiled M1 | WS | 646 | 9,216 | 22.3% | 1,453 |
| Compiled M1 | OS | 564 | 9,216 | 25.5% | 850 |
| Compiled C16 | WS | 2,454 | 36,864 | 23.5% | 5,614 |
| Compiled C16 | OS | 1,812 | 36,864 | 31.8% | 2,772 |

OS takes 1.32× fewer cycles than WS on the course-flow squeezed layer and 1.57× fewer on the tiled layer. For the compiled versions, the ratios are 1.15× and 1.35×. The earlier sequential schedule showed larger gaps because WS paid for two-cycle OFIFO reads, quiet waits after weight loads, and non-overlapped fill/execute/store phases.

WS stores every pass's psums and reads them back through the single-port pmem. OS retains the reduction in PE registers and stores one vector per output row, but pays for operand staging and drain. On chained layers, the 9-cycle transposed L0 write usually makes OS slower than WS.

### Sequential schedule breakdown

| Program | Load | Weight preload | Compute | Drain | Psum store | SFU | Control | Waits | Tail | Cycles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ws_squeezed` | 108 | 171 | 666 | 0 | 648 | 192 | 27 | 144 | 2 | 1,958 |
| `os_squeezed_k72` | 216 | 0 | 444 | 18 | 32 | 64 | 9 | 64 | 2 | 849 |
| `ws_tiled_16x16_psum24` | 360 | 684 | 2,664 | 0 | 2,592 | 672 | 81 | 576 | 2 | 7,631 |
| `os_tiled_16x16_k144` | 576 | 0 | 1,764 | 36 | 64 | 128 | 9 | 192 | 2 | 2,771 |

“Compute” includes FIFO fills and execute cycles. Utilization is useful MACs divided by 64 × cycles.

## Channel tiling

The squeezed `features[27]` layer was retrained at 16 input and 16 output channels. It runs as four 8×8 channel tiles on the unchanged core. The model reaches 95.35% exact last-epoch EMA accuracy, or 95.62% with horizontal-flip TTA. Psum recovery error is zero in exact float64, and all 256,000 requantized codes in the 1,000-image evaluation match torch.

| Layer and flow | Passes / OS tiles | Weight loads | Pmem words | Bus words | Cycles | Utilization |
|---|---:|---:|---:|---:|---:|---:|
| 8→8 compiled WS | 9 passes | 9 | 144 | 108 | 646 | 22.3% |
| 8→8 compiled OS | 2 OS tiles | 0 | 16 | 192 | 564 | 25.5% |
| 16→16 course-flow WS | 36 passes | 36 | 1,296 + 64 | — | 10,571 | 5.4% |
| 16→16 compiled WS | 36 passes | 36 | 288 | 360 | 2,454 | 23.5% |
| 16→16 compiled OS | 4 OS tiles | 0 | 32 | 528 | 1,812 | 31.8% |
| 16→16 compiled WS + requant | 36 passes | 36 | 288 | 386 | 2,488 | 23.2% |
| 16→16 compiled OS + requant | 4 OS tiles | 0 | 32 | 554 | 1,859 | 31.0% |

Four times the MACs cost 3.80× the cycles in WS and 3.21× in OS. OS combines both input-channel tiles into one K=144 reduction; WS instead accumulates 18 pass words per output. Model training and export details are in [`software/final/RESULTS_C16.md`](../software/final/RESULTS_C16.md).

## Differential video

The input frames are four unsigned 8-bit [8,16,16] tensors. The host forms ΔXi = Xi − X0 and clips it to −8..7. Every supplied delta is already in −7..7, so reconstruction is exact for these frames.

| Frame | Delta range | Saturated deltas | Max error | MSE | SQNR |
|---|---|---:|---:|---:|---:|
| X1 | −7..7 | 0% | 0 | 0 | ∞ |
| X2 | −7..7 | 0% | 0 | 0 | ∞ |
| X3 | −7..7 | 0% | 0 | 0 | ∞ |
| X2 using previous-frame deltas | −12..13 | 6.05% | 86 | 312 | 50.2 dB |
| X3 using previous-frame deltas | −14..13 | 4.88% | 87 | 539 | 47.8 dB |

| Method | Array passes | Weight loads | Activation words | Host work |
|---|---:|---:|---:|---|
| Conventional: two nibble passes per frame | 1,152 | 144 | 4,608 | Nibble split of four frames |
| Differential: X0 nibbles plus three deltas | 720 | 144 | 2,880 | X0 nibble split and 3×2,048 subtract/clip operations |

| Schedule | Differential cycles | Conventional cycles | Saving | Checks per run |
|---|---:|---:|---:|---:|
| Tight static placement | 46,069 | 65,857 | 30.0% | 2,049 |
| Tight placement with gather | 31,669 | 42,817 | 26.0% | 2,049 |
| Earlier sequential schedule | 132,028 | 201,372 | 34.4% | 2,049 |

All six full-frame RTL runs complete with zero mismatches. The largest output magnitude is 12,761; the conservative accumulator bound is 151,488, so the video flow uses 24-bit psums. Delta generation is host-side and is not included in the hardware cycle count.

Reproduce with:

```bash
cd hardware
make regress-static FULL_VIDEO=1
```

## Integer requantization sweep

`python -m qvgg.requant`, run from `software/`, evaluates the complete network with the SFU's integer formula on all 10,000 CIFAR-10 test images.

| M width | One S per tile: accuracy | Same prediction | Worst isolated layer mismatch | Per-channel S: accuracy | Same prediction | Worst isolated layer mismatch |
|---|---:|---:|---:|---:|---:|---:|
| Float model | 95.71% | — | — | — | — | — |
| 8 bits | 95.68% | 98.80% | 5.90% | 95.81% | 99.21% | 1.73% |
| 10 bits | 95.63% | 99.06% | 2.62% | 95.68% | 99.20% | 0.43% |
| 12 bits | 95.73% | 99.24% | 1.19% | 95.67% | 99.31% | 0.11% |
| 14 bits | 95.62% | 99.25% | 0.28% | 95.78% | 99.44% | 0.027% |
| 16 bits | 95.68% | 99.36% | 0.069% | 95.69% | 99.66% | 0.009% |
| 20 bits | 95.72% | 99.52% | 0.008% | 95.71% | 100.00% | 0.0003% |

The hardware configuration uses 16-bit M, 32-bit B, and one 6-bit S per 8-channel tile. Accuracy changes little across these widths; code agreement with the float model is the more useful distinction.

## Compiled example models

Each model runs from CIFAR-10 input through the compiler and real 24-bit RTL. `auto` selects WS or OS per layer. Full run tables are in [`hardware/compiled/RESULTS.md`](../hardware/compiled/RESULTS.md) and [`hardware/compiled/RESULTS_OS.md`](../hardware/compiled/RESULTS_OS.md).

| Model | Integer accuracy | WS-only cycles | Auto cycles | Speedup | WS utilization | Auto utilization |
|---|---:|---:|---:|---:|---:|---:|
| `lenet16` | 69.28% | 24,788 | 19,101 | 1.30× | 20.99% | 27.24% |
| `lenet32` | 80.89% | 126,780 | 104,086 | 1.22× | 27.32% | 33.28% |
| `mlp` | 56.78% | 28,436 | 20,791 | 1.37× | 2.83% | 3.87% |
| `bottleneck` | 70.46% | 23,954 | 18,267 | 1.31× | 15.58% | 20.43% |

Every measured RTL prediction matches the corresponding 4-bit torch prediction. The selector's exact static estimate equals the RTL cycle count. OS is selected for the first layer of each model; WS remains preferable on the chained layers because of the transposed L0 write cost.

```bash
software/.venv/bin/python tools/compile_model.py --all --image-index 0 --mode ws,os,auto --jobs 12
software/.venv/bin/python tools/compile_model.py --m1 --mode ws,os,auto --jobs 3
```

## Full VGG16-sq

The complete trained 4-bit VGG16 runs end to end on the unchanged core. Feature maps that exceed the 1,024-word activation region are held in host RAM. The single-program host-spill flow takes 11,282,504 cycles per image, including 157,961 WS passes and 1,024 OS tiles. The full model needs 24-bit psums. At the 75.76 MHz that one 24-bit core meets after place and route, that corresponds to 148.92 ms or 6.71 images/s. The 87.34 MHz Fmax belongs to the 16-bit Step 5 corelet and does not apply here.

On the Verilated PCIe device, CIFAR-10 images 0–31 produce layer outputs and final raw sums equal to the integer reference: 72,897 checked values per image, zero mismatches, and bit-identical logits. Host-loaded words come from the device's own earlier captures rather than from reference activations.

Re-run on 2026-12-03 on `main` @ `620300f` after a from-scratch Verilator build: images 0–7 on the Verilated device and image 0 through the QEMU guest and Linux driver, 72,897 of 72,897 checks each, 158.3 ms modelled per image through the Gen4 x4 link at the 24-bit core's 75.76 MHz. Every PCIe gate passes; the commands and results are in [`pcie/README.md`](../pcie/README.md), "Verification record".

### N cores on one control stream

`ncore_top` replicates the complete core. All cores share one control word, but each receives its own 32-bit data word, so total input bandwidth scales with N. The host gathers each layer's output captures and broadcasts the next layer's input to every core.

| Cores | Cycles per image | Speedup over one core in the same flow | Time per image | Images/s |
|---:|---:|---:|---:|---:|
| 1 | 11,262,153 | 1.00× | 148.66 ms at 75.76 MHz | 6.73 |
| 2 | 5,653,311 | 1.99× | — | — |
| 4 | 2,846,869 | 3.96× | — | — |
| 6 | 2,186,984 | 5.15× | — | — |
| 8 | 1,439,622 | 7.82× | 18.96 ms at 75.93 MHz | 52.74 |

Every layer's output map and the logits match the integer reference. On 8 cores, CIFAR-10 images 0–7 all have the same cycle count and produce predictions equal to the reference, 4-bit torch, and the labels. The block-RAM FIFO configuration used for the 8-core Quartus fit produces identical RTL cycles and outputs.

These are device-cycle measurements from RTL simulation. Host time between layer jobs is excluded, the N-core stream has not been run through the PCIe model, and no board run has been performed.

```bash
W284_VGG_CKPT=<vgg16_sq_4b.pt> W284_CIFAR_ROOT=<data-dir> \
  software/.venv/bin/python tools/ncore_network.py --model vgg16_sq --n 8
```
