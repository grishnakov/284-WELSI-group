# Buffers, memory, multicore, and FPGA

This part of the design contains the edge FIFOs, local SRAMs, multicore wrappers, and Quartus projects. Signal behavior and capacity limits are specified in [`interfaces.md`](interfaces.md) §§4, 6, 8, 11, and 16.

## Buffers and memory

- **L0:** eight row FIFOs with one-cycle row skew. Its transposed-write mode places the eight channels of one pixel into one row as eight sequential entries for OS execution.
- **IFIFO:** eight column FIFOs with one-cycle column skew. It supplies OS weights to the array's north edge.
- **OFIFO:** eight column FIFOs written independently by the array's `valid` signals and read as one psum vector.
- **SRAMs:** one 2048×32 activation/weight memory and one 2048-word psum memory. The psum lanes are 16 bits in the course configuration and 24 bits for full-model and video runs.

All SRAMs are single-port with registered read addresses. The 64-entry FIFO depth determines the maximum reduction chunk and WS burst size. Static scheduling accounts for the single memory ports, FIFO capacities, and read latencies.

The FIFO implementation supports optional registered heads and flags, inferred block RAM, and a registered head in front of block RAM. These options are disabled by default. `tb/unit/fifo_ramhead_eq_tb.v` compares the block-RAM/registered-head implementation with the register FIFO over randomized traffic and reset sequences.

## Multicore organizations

`rtl/system/multicore_top.v` connects cores with independent control words to one shared 32-bit data bus. The static program selects the bus source and output destination.

`rtl/system/ncore_top.v` instead drives every core with one shared 43-bit control word and provides an independent 32-bit data word per core. The compiler assigns contiguous output-channel tiles to each core and verifies that their control streams are identical. Results from this organization explicitly use N data words per cycle, unlike the shared-bus design.

## FPGA mapping

The Quartus projects target the Cyclone IV GX EP4CGX150DF31I7AD with Quartus Prime 19.1. `corelet` is the course Step 5 top; `corelet_timed` adds registers around its inputs and outputs so SRAM-facing paths are timed. `multicorelet` and `ncore_timed` provide fit-only multicore wrappers.

```bash
cd hardware/fpga
quartus_sh --flow compile corelet
quartus_pow corelet
quartus_sh --flow compile corelet_timed
quartus_pow corelet_timed
```

Build commands, timing constraints, resource counts, power estimates, and seed results are recorded in [`../fpga/README.md`](../fpga/README.md). The reports distinguish plain corelet builds, full cores with SRAMs, optional FIFO RAM configurations, and multicore fits.
