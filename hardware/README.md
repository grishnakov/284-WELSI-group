# Hardware

The accelerator core contains an 8×8 systolic array with runtime weight-stationary (WS) and output-stationary (OS) modes, an SFU for accumulation and layer post-processing, local SRAMs, and edge FIFOs. `rtl/system/ncore_top.v` replicates the complete core under a shared control stream.

The signal and timing details are in [`docs/interfaces.md`](docs/interfaces.md). Measured results are collected in [`../docs/results.md`](../docs/results.md).

## Simulation

Run the following commands from `hardware/`:

```bash
make compile       # elaborate every testbench top
make units         # run the self-checking unit testbenches
make unit T=mac_array_tb DEFS=-DPSUM_BW=16
make unit T=sfu_tb
make core          # course testbench with the committed 8→8 vectors
make core-tiled    # 16→16 layer as four channel tiles
make regress       # assembled programs on the real RTL
make regress FULL_VIDEO=1
make regress-static
make limits        # check the static scheduler's cycle limits
make nprog DIR=<program-dir> NCORE=8 NPSUM=24
make nprog-fast DIR=<program-dir> NCORE=8 NPSUM=24
make ncore-regress NSIM=both
make pending       # regenerate the local list of PENDING markers
```

Icarus Verilog 12 or newer is required for the Icarus flows. The Verilator N-core player uses the `welsi-pcie-sim` container when Verilator is not installed locally. The RTL uses Verilog-2001 and is also used by the Quartus Prime 19.1 projects in `fpga/`.

`video_passes` checks one interior tile through all five differential-video passes: two unsigned X0 nibble passes and three signed-delta passes. `FULL_VIDEO=1` extends the video programs to all 16 tiles and includes the conventional eight-pass schedule for comparison.

## Design

- `core` preserves the course ports and control-word layout. Extended programs use 43 bits; the original 34-bit layout remains valid.
- The control word is the hardware instruction stream. Software emits one word per clock, and the testbench or device sequencer applies it directly.
- WS weights remain in the PEs while activations move through the array. In OS, the PEs hold output sums and weights enter from the north through IFIFO.
- The SFU implements raw accumulation, ReLU, integer requantization, max-pooling, fused requantization/max-pooling, and the shift-by-4 accumulation used for differential video.
- Optional FIFO block-RAM and weight-re-arm features are disabled by default. The default configuration retains the course behavior.

Component notes: [array](docs/part_a_array.md), [SFU](docs/part_b_sfu.md), [core integration](docs/part_c_core.md), and [buffers/system/FPGA](docs/part_d_system.md).

## Layout

```text
rtl/
  core_defs.vh             control-word bit names and SFU opcodes
  core.v corelet.v         complete core and SRAM-free corelet
  mode_ctrl.v              runtime mode register and guard
  array/                   MAC, PE, row, and 8×8 array
  sfu/                     accumulation, requantization, and parameters
  buffers/                 L0, IFIFO, OFIFO, and FIFO primitives
  memory/                  activation and partial-sum SRAM models
  system/                  shared-bus and shared-control multicore tops
tb/
  core_tb.v                course testbench with both SFU store-backs
  core_tiled_tb.v          channel-tiled course flow
  core_prog_tb.v           single-core program player
  multicore_tb.v           shared-bus multicore player
  ncore_prog_tb.v          shared-control N-core player
  ncore_vtop.v             Verilator N-core wrapper
  unit/                    block-level testbenches
vectors/                   8→8 course-flow vectors
vectors_c16/               16→16 channel-tiled vectors
regress/                   command programs and regression drivers
compiled/                  compiled examples and measured RTL results
sim/stubs/                 optional simulation stand-ins
fpga/                      Quartus projects, wrappers, and reports
docs/                      interface and component documentation
course_templates/          original course files
```

## Course files

Files marked "Created by prof. Mingu Kang" originate from the private ECE 284 course repository.

| File | State |
|---|---|
| `rtl/buffers/fifo_depth64.v`, `fifo_mux_*.v` | Course FIFO implementation with optional registered-head and block-RAM extensions |
| `rtl/memory/sram_32b_w2048.v`, `sram_128b_w2048.v` | Original course SRAM models |
| `rtl/array/mac.v` | Course MAC with signed/unsigned activation selection |
| `rtl/array/mac_array.v`, `mac_row.v`, `mac_tile.v` | Course array modules extended for WS/OS execution |
| `rtl/buffers/l0.v`, `ofifo.v` | Implemented from the course templates |
| `tb/core_tb.v` | Course testbench with completed stages and raw-sum/ReLU store-back checks |
| `tb/unit/l0_tb.v`, `sram_tb.v` | Self-checking unit-test adaptations |
