# WELSI as a PCIe device: contract

The 8×8 core becomes a PCI device that a Linux guest in QEMU sees, drives with a kernel driver, and uses from PyTorch. The device is the real RTL, compiled with Verilator.

The numbers (registers, bit positions, structs) are in `pcie/include/welsi_hw.h`, `welsi_dev.h` and `welsi_ioctl.h`. This file describes their behavior.

## 1. The stack

```text
Guest Linux (QEMU, KVM)                          Host (in the welsi-pcie container)
  PyTorch model
   -> welsi wheel: compile once, patch input,
      submit, decode logits        (pcie/python)
   -> /dev/welsi0  ioctl           (pcie/driver)
   -> PCI 1234:0284  BAR0 + DMA + MSI
            |                                    welsi-vfu                  (pcie/server)
            +---- vfio-user socket ------------>  libvfio-user: config space, BAR0, DMA, IRQ
                                                  libwelsidev               (pcie/sim)
                                                   PCIe hard-IP stand-in (C++): MMIO, DMA, irq
                                                   Verilated welsi_dev_top  (pcie/rtl)
                                                    CSRs, DMA FSMs, sequencer, clock gate,
                                                    corelet + SRAMs (hardware/rtl, unchanged),
                                                    capture
```

What is RTL and what is not: everything that would be our logic on an FPGA is Verilog in `pcie/rtl`. Only the PCIe hard IP and its bus-master bridge (vendor IP on a real board) are behavioural C++ in `pcie/sim`. `hardware/rtl` is not modified.

The same `libwelsidev` also loads into Python directly (`SimTransport`), so the wheel can be tested without QEMU.

## 2. Why a command stream and a gated clock

`hardware/docs/interfaces.md` §1: the testbench is the controller, one control word per clock, static schedules, no handshake. A PCIe host cannot keep that cadence, so the device has a **sequencer**: it takes command entries from host memory by DMA and applies exactly one per **core clock**. The core clock is the bus clock gated by "an entry is available and its captures can be stored". When the sequencer has nothing to play, the core clock stops, so the core never sees a cycle the program did not contain.

Consequences:

- A program runs with exactly the timing it has under `core_prog_tb`. Only static programs are accepted (no WAIT bits).
- Core state (PE registers, FIFOs, SFU, both SRAMs) survives between jobs, so a long program may be split into jobs at any entry boundary.
- `CYCLES` counts core clocks = command entries executed. `core_prog_tb` reports 2 more (its trailing idle words).

## 3. A job

1. Host writes `PROG_ADDR`, `PROG_LEN`, `RES_ADDR`, `RES_CAP`, then `CTRL.START` (with `IRQ_EN` as wanted).
2. `STATUS.BUSY` = 1, `DONE` = 0, `RES_COUNT` = `CMD_DONE` = 0.
3. The device reads `PROG_LEN` entries of 16 bytes from `PROG_ADDR` by DMA and plays one per core clock: `inst` = `w0[42:0]`, `D_xmem` = `d_xmem`, `reset` = `w0[48]`.
4. Each capture flag produces one 32-byte result entry, written by DMA to `RES_ADDR + 32·i`. Results appear in command order; within one command in the order SFP, XD, XQ, PQ, STAT.
5. When every entry has been played and every result written: `BUSY` = 0, `DONE` = 1, `IRQ_STATUS.DONE` = 1, interrupt if `IRQ_EN`.

`PROG_LEN` = 0 finishes at once: the device is never `BUSY`, and `DONE` and the interrupt are set by the `START` write itself.

Errors:

- `ERR_RES_OVERFLOW`, `ERR_DMA` and `ERR_BAD_CMD` stop the job where it is: no further entry is played, then step 5.
- `BAD_CMD`: the offending entry is not played and not counted.
- `RES_OVERFLOW`: the entry is played and counted. Its captures that still fit, in result order, are written; the rest are lost.
- `ERR_MODE` is set when `mode_err` rises. It does not stop anything.
- `ERR` is sticky. `START` does not clear it; write 1 to a bit to clear it.

The interrupt line is `IRQ_EN && IRQ_STATUS != 0`. Writing 1 to an `IRQ_STATUS` bit clears it.

`CTRL.SOFT_RESET` aborts the job and clears `ERR`, `IRQ_STATUS`, `CYCLES` and the job counters. It keeps the address and length registers and `IRQ_EN`. A `START` in the same write is ignored. A DMA burst already in flight drains first, so `BUSY` can stay 1 for a few tens of bus clocks; a result write the device had already presented may complete in the clock of the `SOFT_RESET` write itself, and nothing is written after it. The core is not clocked or reset.

DMA sizes: one read per burst of up to 32 command entries (512 bytes), one write per 32-byte result entry.

## 4. Capture timing

Entry n is on the core's inputs for core cycle n and is sampled by the rising core-clock edge that ends that cycle.

| Flag | Result kind | Value |
|---|---|---|
| `CAP_SFP` | `SFP` | `sfp_out` during cycle n, entry n applied. Same value `core_prog_tb` compares for CHECK_SFP. |
| `CAP_XD` | `XD` | `xmem_d` during cycle n. With `x_src` = 1 this is the SFU `code_out` being written: the value CHECK_XSRC captures. |
| `CAP_XQ` | `XQ` | `xmem_q` after the edge that ends cycle n. Entry n must be the xmem read (CEN 0, WEN 1). |
| `CAP_PQ` | `PQ` | `pmem_q` after the edge that ends cycle n. Entry n must be the pmem read. |
| `CAP_STAT` | `STAT` | bit 0 `mode_err`, bit 1 `ofifo_valid`, during cycle n. |

There is no backdoor into the SRAMs. `core_prog_tb`'s CHECK_XMEM / CHECK_PMEM peeks become real reads, and a read is an operation of the program: it uses the SRAM port and it changes the SRAM output, which the core consumes. Under the tight static placement (`tools/static_sched.py`, `hardware/docs/interfaces.md` §10.1) a check sits in any idle cycle of its port, often between an SFU window's pmem read and its `acc`, or on the write that replaces the checked word ("which they read before the edge"). Reading on the check line there would change what the program computes. The translator therefore resolves every check as follows. It adds no entry and removes none, so the program keeps its timing (§2).

**What a check needs.** CHECK_XMEM / CHECK_PMEM on line n compares `mem[A]` after the edge that ends cycle n−1, A = the line's address field. Let w be the last write of A before n and v the first write of A at or after n (v = n when line n writes A). Every read of A in a cycle s with w < s < v, captured after its edge (`CAP_XQ` / `CAP_PQ`), returns exactly that word.

**When a read may go into cycle s.** The port is idle in s (no read, no write), and the read changes nothing the program computes. The SRAM output is `mem[last read address]` (`hardware/rtl/memory`: `Q = memory[add_q]`), consumed by `l0_wr` and `ififo_wr` (`xmem_q`), by `acc` under MAXPOOL (`xmem_q`) and by `acc` otherwise (`pmem_q`). The read is safe if no consumer of that output comes after s up to and including the next real read of the port, or if the last real read before s read A and A has not been written since (the output is the same word either way, also for an SRAM that holds its read data). Each read is checked against the program's own reads only, and that is enough for several: a consumer that follows inserted reads sees the last of them, which by this rule either has no consumer before the next real read or reads the word the program's last read had read.

**Resolution**, per port, the same in `welsi-play` and `welsi.progbin` (cross-checked byte for byte: entries and check map):

1. A line that already reads A is captured as it is (*exact*).
2. Every other check gets a cycle by maximum bipartite matching (augmenting paths; checks in line order) over its candidates, in this order of preference: its own line if idle and safe (*exact*), idle safe cycles after it up to v−1 (*later*), idle safe cycles before it down to w+1 (*earlier*); at most 64 per side, within 4,096 cycles. The entry in that cycle becomes the read of A (`CEN` 0, `WEN` 1, address field A) with `CAP_XQ` / `CAP_PQ`. A cycle holds one such read.
3. A check without a cycle is verified *at the source*, where the program wrote the word in cycle w (between w and the check nothing writes A, by the definition of w): CHECK_XMEM by `CAP_XD` on that write (`xmem_d`, the data written); CHECK_PMEM by `CAP_SFP` on that write when `pmem_d` = `sfp_out` there, i.e. cycle w−1 has no `ofifo_rd` (or resets the core).
4. Otherwise the check is *unverifiable*: a psum store from the OFIFO (the device has no capture of `pmem_d` = `ofifo_out`) with no idle safe cycle while the word stands, or a word the program never writes. `welsi-play` and `welsi.play` name each one (also with `-q`); `welsi-play --strict` fails on them; `make -C pcie/sim regress` counts them.

Each result belongs to the entry that captured it (`tag`), and each check to the result that verifies it; the hosts compare the expect value with that result. Before the tight placement every check was exact; in `make -C pcie/sim regress` today (66 programs) 48 of 10,224 memory checks are moved (43 later, 5 earlier), none is verified at the source and 4 are unverifiable (`ws_os_ws`, `pcie/sim/README.md`). Reading on the check line instead corrupts three SFU sums of `ws_signed` (`make -C pcie/sim test`). `welsi-play --dump-tb` writes the entries as the device plays them, with each memory check on the entry that verifies it, as a `core_prog_tb` program; the regression plays a sample of those in Icarus (`TB_PASS`, the same cycles).

## 5. Mapping `program.txt` to command entries

| `program.txt` flag | Command entry |
|---|---|
| RESET | `WELSI_CMD_RESET` |
| CHECK_SFP | `CAP_SFP`, expect value compared by the host |
| CHECK_XSRC | `CAP_XD` (the host compares it with the reference code, or with a later `CAP_XQ` of the same address) |
| CHECK_XMEM / CHECK_PMEM | a read + `CAP_XQ` / `CAP_PQ` in the cycle §4 chooses, else `CAP_XD` / `CAP_SFP` on the write of the word, else unverifiable (reported) |
| CHECK_MODE_ERR | `CAP_STAT` |
| WAIT_QUIET / WAIT_OFIFO | rejected: assemble with `--static` (the tight placement, `assemble_prog.py`'s default) |

`tag` is the 0-based index of the command entry: control-word lines only, comments and `#!` lines not counted. Results are matched to `expect.txt` values through the check resolution of §4 (for CHECK_SFP and CHECK_MODE_ERR: the check's own entry).

CHECK_XSRC has no `expect.txt` value. `welsi-play` and `welsi.play` compare the `XD` capture with a later `XQ` capture of the same address before the address is written again, when the program has one, and report the rest as unverified. The PyTorch runtime compares every `XD` capture with the integer reference's codes.

The device is built at `psum_bw` = 24 (what the compiled models use). A 16-bit build of the same top exists only to replay the 16-bit regression programs in `pcie/sim`.

## 6. PCI function and driver

Config space: 1234:0284, class 0x120000, revision 1. BAR0 is 4 KiB of registers. BAR2 is 4 KiB and holds only the MSI-X table and pending bits. Capabilities: MSI-X (1 vector), MSI (1 vector), and PCI Express (Endpoint, with the link registers of §7) with function-level reset, so a guest-side reset reaches the device model. In QEMU the device sits behind a PCI Express root port: on the root bus QEMU would turn it into a Root Complex Integrated Endpoint, which has no link registers.

`/dev/welsi0`, `WELSI_IOC_RUN` (`welsi_ioctl.h`): a program of any length in, results out. The driver copies the program into DMA-coherent buffers one chunk at a time (16,384 commands, 8,192 results), counts each chunk's capture flags so the results always fit its result buffer, starts a job per chunk and sleeps on the interrupt (MSI-X, else MSI, else INTx, else polling `STATUS`).

`welsi_run.cycles` is the `CYCLES` register after the run: cumulative since power-on or `SOFT_RESET`, not per run. The cycles of one run are `cmd_done`.

## 7. Link and time model (v1.1)

QEMU and vfio-user do not model link speed, so the PCIe stand-in in `pcie/sim` does. The numbers this gives are **modelled hardware time**, not simulation wall time.

**Clock.** One bus clock is `1 / CLK_HZ` seconds (default 74 MHz, the corelet's Fmax on the course FPGA; `welsi_dev_set_clk_hz`). The core clock is that clock, gated.

**Link.** `welsi_dev_set_link(gen, width)`, default Gen4 x4. Usable bytes per second in each direction:

| Gen | Per lane, after line coding |
|---|---|
| 1 | 2.5 GT/s × 8/10 = 250 MB/s |
| 2 | 5 GT/s × 8/10 = 500 MB/s |
| 3 | 8 GT/s × 128/130 = 984.6 MB/s |
| 4 | 16 GT/s × 128/130 = 1,969.2 MB/s |
| 5 | 32 GT/s × 128/130 = 3,938.5 MB/s |

times the lane count, times a packet efficiency of 256 / (256 + 24): a 256-byte maximum payload with 24 bytes of framing, sequence number, header and LCRC per packet. Gen4 x4 is 7.20 GB/s, which is 97 bytes per bus clock at 74 MHz; the command stream needs 16.

The stand-in keeps one byte budget per direction (command data toward the device, result data toward the host), refilled every bus clock, and delivers DMA data only as the budget allows. Read-request round-trip latency, flow-control credits and the host's time between jobs are not modelled.

**What software sees.** `JOB_CLOCKS` counts the bus clocks a job was `BUSY`. `job_clocks / clk_hz` is the device time of a run; `cmd_done / job_clocks` is the fraction of that time the core clock ran. The PCI Express capability advertises the configured generation and width, so the guest's `lspci` shows it and the driver reports it in `welsi_info`.

## 8. Source layout

| Path | Content |
|---|---|
| `pcie/docs/device.md`, `pcie/include/`, `pcie/README.md` | Device contract and register definitions |
| `pcie/rtl/`, `pcie/sim/`, `pcie/docker/sim.Dockerfile` | Device RTL, Verilator model, `libwelsidev`, `welsi-play`, regression replay |
| `pcie/server/`, `pcie/driver/`, `pcie/guest/`, `pcie/docker/qemu.Dockerfile`, `pcie/Makefile`, `pcie/scripts/` | vfio-user server, kernel driver, QEMU guest image, run scripts |
| `pcie/python/` | `welsi` wheel: program encoder, transports, runtime, PyTorch integration |
| `pcie/build/` | Build output (git-ignored) |

## 9. Verification

The verification flow has three levels:

1. **Simulation parity:** regression and compiled-model programs pass on the Verilated device through DMA, with cycle counts equal to `core_prog_tb` minus its two trailing idle cycles.
2. **Guest device access:** QEMU exposes device 1234:0284, the Linux driver binds, and `/dev/welsi0` returns the same results with interrupt delivery.
3. **PyTorch integration:** trained models classify CIFAR-10 images through `/dev/welsi0`, with every checked value equal to `compiler.reference.run`.
