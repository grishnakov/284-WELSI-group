# Team We-L-S-I — Multi-Core Systolic Array System with Compiler-Driven Dataflow Reconfiguration

- Alexey Grishakov
- Allen Yan
- Anirudhh Raghavan
- Palaniappan Ramasamy
- Soobum Huh

## Project

We-L-S-I is a 4-bit CNN accelerator built around an 8×8 systolic array. The array supports weight-stationary (WS) and output-stationary (OS) execution, and the SFU provides accumulation, ReLU, requantization, and max-pooling. The software flow compiles quantized PyTorch models into statically scheduled control words and checks RTL results against an integer reference.

- [`docs/WELSI_poster.pdf`](docs/WELSI_poster.pdf) — project poster
- [`docs/ECE284_Progress_Report.docx`](docs/ECE284_Progress_Report.docx) — progress report
- [`docs/results.md`](docs/results.md) — measured accuracy, performance, and verification results
- [`hardware/README.md`](hardware/README.md) — RTL and simulation
- [`software/README.md`](software/README.md) — model training and export
- [`pcie/README.md`](pcie/README.md) — simulated PCIe device and PyTorch runtime

## N cores on one control stream

`hardware/rtl/system/ncore_top.v` instantiates `ncore` copies of the core. All cores share one 43-bit control word and receive independent 32-bit data words. Each core executes a different slice of a layer's output-channel tiles using the same static schedule.

`software/compiler/multicore.py` splits and merges the per-core programs. The resulting programs run in Icarus with `hardware/tb/ncore_prog_tb.v` or in Verilator with `make nprog-fast`.

For full VGG16-sq in RTL, 8 cores take 1,439,622 cycles per image, compared with 11,262,153 cycles for one core in the same flow (7.82×). Every layer's output and the logits match the integer reference. CIFAR-10 images 0–7 all produce the expected predictions on 8 cores. The block-RAM FIFO configuration produces the same cycles and outputs.

At the fitted clocks, 8 cores run at 75.93 MHz and one core at 75.76 MHz. This gives 18.96 ms per image (52.74 images/s) on 8 cores, compared with 148.66 ms (6.73 images/s) on one core. These are RTL and Quartus results; the design has not been run on a board.
