# Part 1 hardware

Run these commands(../../README.md#running-the-hardware) from `sim/`. The testbench performs the seven course stages and prints `Data matched` for pass psums and final features, then `TB_PASS core_tb`. It also verifies the SRAM store-backs for raw sums and ReLU.

The replaceable inputs are `activation.txt`, `weight_kij0.txt` through `weight_kij8.txt`, and the ReLU output `psum.txt`. These are the course binary vectors with three header tokens per file. The testbench derives intermediate expectations from the loaded activation and weights. Layout and packing details are in the [vector README](../../hardware/vectors/README.md). The working implementation and controller are in the [hardware tree](../../hardware/) and [course testbench](../../hardware/tb/core_tb.v).
