# ECE 284 Final Project — Team We-L-S-I

This submission includes a 4-bit VGG16 model workflow, an 8×8 systolic array, and a differential video processing demonstration. The shared implementation is in [hardware](hardware/), [software](software/), [tools](tools/), and [PCIe](pcie/).

| Part | Contents |
| --- | --- |
| [Part 1 · Vanilla](Part1_Vanilla/) | 4-bit VGG16 training and the 8×8 weight-stationary course testbench |
| [Part 2 · Differential processing](Part2_Diff_Processing/) | Full-frame differential and conventional RTL simulation |
| [Part 3 · Alphas](Part3_Alphas/) | Seven extensions in poster order |
| [Part 4 · Documents](Part4_docs/) | Final report, poster, progress report, and FPGA report |

See the [project overview](docs/project.md) for the team, architecture, and measured results.

## Software environment

The [software README](software/README.md) describes the Python environment and model training. The [PCIe README](pcie/README.md) describes the Verilator and QEMU builds. The repository includes the four example compiler checkpoints and the exported VGG layer vectors.

## Running the hardware

From a part or alpha's `sim/` directory, use these commands.

```sh
iveri filelist
irun
```

With stock Icarus Verilog, use these equivalent commands in the same directory.

```sh
iverilog -g2001 -s core_tb -o sim.vvp -f filelist
vvp sim.vvp
```
