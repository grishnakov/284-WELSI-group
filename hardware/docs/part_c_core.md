# Core integration and program control

`core.v` combines `corelet.v` with the activation/weight SRAM and psum SRAM. `corelet.v` connects the array, L0, IFIFO, OFIFO, SFU, and mode guard. The complete interface is documented in [`interfaces.md`](interfaces.md).

## Control and data selection

The testbench or host runtime supplies one control word per clock. There is no instruction decoder or runtime scheduler in the core. The compiler and assembler determine addresses, operation ordering, and cycle spacing.

`corelet.v` selects pmem write data from OFIFO after a psum read or from the SFU during store-back. The xmem write-data mux selects the external bus or the SFU's 4-bit output codes. The latter path allows one layer's requantized output to become the next layer's input.

`mode_ctrl.v` applies WS/OS requests only while the core is idle. A request during active execution leaves the mode unchanged and sets the sticky `mode_err` flag. The busy calculation accounts for nonempty FIFOs, array instructions in flight, an incomplete OS tile, and pending SFU accumulation.

## Course testbench

`tb/core_tb.v` implements the seven course stages: xmem loading, kernel loading, activation loading, execution, psum storage, raw-sum store-back, and ReLU store-back. It reads the committed vectors in `hardware/vectors/` and checks the template output, every pass psum, and both store-back regions.

`tb/core_tiled_tb.v` repeats the flow over the four channel tiles of the 16→16 layer using `hardware/vectors_c16/`.

```bash
cd hardware
make core
make core-tiled
```

## Program players and regression flow

`tb/core_prog_tb.v` plays assembled `program.txt` and `expect.txt` files, checks output values, and reports cycles, utilization, and `mode_err`. `tools/assemble_prog.py` accepts the higher-level command format; `tools/static_sched.py` produces the default tight static schedule.

The regression programs cover WS and OS execution, mode changes, partial tiles, signed inputs, FIFO stalls, layer chaining, requantization, max-pooling, channel tiling, and differential video.

```bash
cd hardware
make regress
make regress-static
make limits
make regress FULL_VIDEO=1
```

The N-core players are `tb/ncore_prog_tb.v` for Icarus and `tb/ncore_vtop.v` with `tb/ncore_vplay.cpp` for Verilator. They apply one shared control word to every core while checking each core's data and captures independently.
