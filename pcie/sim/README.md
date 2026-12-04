# pcie/sim: the device RTL under Verilator

The WELSI device of [`../docs/device.md`](../docs/device.md) §1-§5 and §7 (contract v1.1), built from real RTL:

- [`../rtl/welsi_dev_top.v`](../rtl/welsi_dev_top.v): BAR0 register block, DMA read requester (command entries, bursts of up to 32), 64-entry command FIFO, sequencer (one entry per core clock), core clock gate ([`welsi_icg.v`](../rtl/welsi_icg.v), latch-based ICG model), `corelet` + `xmem` + `pmem` instantiated as `hardware/rtl/core.v` does (`hardware/` unchanged), capture register for the five CAP flags, 16-entry result FIFO, DMA write requester, `irq`, v1.1's `CLK_HZ` (from a `clk_hz` strap input the stand-in drives) and `JOB_CLOCKS` (bus clocks `BUSY`, reset by `START` and `SOFT_RESET`, HI latched on a LO read). Verilog-2001, one bus clock, synchronous reset; `psum_bw` parameter (24 = the device, 16 = replay of the 16-bit regression programs).
- `dev_model.h`, `link_model.h`, `model.cpp`, `welsi_dev.cpp`: the C API of [`../include/welsi_dev.h`](../include/welsi_dev.h) around the Verilated top. The C++ part is only the PCIe hard-IP stand-in: an MMIO access is one register-bus cycle (one bus clock), DMA requests from the RTL are served through `welsi_host_ops_t`, `irq()` is called when the RTL's `irq` output changes, and the DMA data move only as fast as the modelled PCIe link allows (below).
- `welsi_play.cpp`: `welsi-play`, the `core_prog_tb` replacement that runs a program through registers + DMA.
- `regress.sh`, `test.sh`, `test_dev.cpp`, `dlcheck.c`: regression replay and device tests.

## Build

```sh
make -C pcie/sim lib    # pcie/build/sim/libwelsidev.so (psum_bw 24), libwelsidev.a, libwelsidev16.so
make -C pcie/sim all    # + welsi-play, test_dev, welsi-dlcheck
make -C pcie/sim lint   # verilator --lint-only -Wall (psum_bw 24 and 16) + iverilog -g2001
```

With `verilator` on PATH (any container that has it) the targets build directly. Without it (the host) they re-run themselves in the `welsi-pcie-sim` image ([`../docker/sim.Dockerfile`](../docker/sim.Dockerfile): ubuntu:24.04, apt's Verilator 5.020, g++ 13), built on first use, as the calling user with the worktree mounted at the same path. A clean build takes about 80 s.

- `libwelsidev.so` needs only `libstdc++.so.6`, `libm.so.6`, `libc.so.6` (Verilator runtime compiled in, `-static-libgcc`) and exports only `welsi_dev_*` (version script `exports.map`), so two builds or another Verilated library can share a process. `make test` loads it with `dlopen` on the host, from Python `ctypes`, and in a bare `ubuntu:24.04` container.
- `libwelsidev.a`: the same objects (`-fPIC`) in one archive; link with `g++` (or `-lstdc++ -pthread`).
- `libwelsidev16.so`: the same top at `psum_bw` 16, same API (`welsi_dev_create` gives a 16-bit device). Only for replaying 16-bit programs.
- Two extra exports beyond the header: `welsi_dev_create_bw(ops, 16|24)` (NULL if the library lacks that build; `welsi-play` has both) and `welsi_dev_bus_clocks(dev)`.
- `$WELSI_LINK` (`gen1x1` .. `gen5x16`, `none`) and `$WELSI_CLK_HZ` (`74000000`, `1e9`) are read when a device is created, so every embedder can be overridden; a bad value is reported on stderr and ignored. Explicit `welsi_dev_set_link` / `welsi_dev_set_clk_hz` calls win (welsi-vfu always makes them).

## Link and time model (device.md §7)

`link_model.h`. One byte budget per direction: command data toward the device (DMA read beats, 16 bytes) and result data toward the host (DMA writes, 32 bytes). Every bus clock both grow by the link's usable bytes per second ÷ `CLK_HZ`; a read beat is handed to the RTL, and a write acknowledged, only when its budget covers it (the RTL already accepts spaced beats and a held `dmaw_ack`). The fraction is kept exactly: the budgets count in units of 1 / (den · 280 · clk_hz) byte, a clock adds width · lane_num · 256 units, a byte costs den · 280 · clk_hz units (lane_num / den = one lane's bytes per second after 8b/10b or 128b/130b; 256/280 = packet efficiency), all in 64-bit integers for every gen, width and 32-bit clock.

- A budget holds at most one read burst (512 bytes) or one clock's refill + one result entry, whichever is more, so an idle link banks no more than that. The host's time between jobs is not modelled, so both budgets are filled when a job starts: a job's time does not depend on the jobs before it (tested).
- `gen` 0 (`none`): no limit, the v1.0 behaviour. Default Gen4 x4 at 74 MHz: 97 bytes per clock, more than the 16 + 32 the RTL can move per clock, so Gen4 x4 (and Gen4 x1, 24 bytes per clock) give exactly the clocks of no limit.
- Not modelled: read-request latency, flow-control credits, link training, replay.

`make test` checks `JOB_CLOCKS` against the analytic link time (16 bytes per entry ÷ bytes per clock, less the banked first burst; for a result-bound program, 160 bytes of results per entry) to within 1% + 16 clocks, on synthetic programs and on the three test programs, at 74 MHz and at odd clocks (12,345,678 Hz to 4 GHz); where commands and results carry similar byte counts (the tight ws_squeezed) the directions overlap only in part and the time must lie between the busier direction's and both together. E.g.:

```text
  link       B/clock    jobclk  analytic         ms  (program: 1143 entries, 91 results, 74 MHz)
  none         0.000      1249      1249     0.0169
  gen1x1       3.089      5764      5755     0.0779
  gen1x4      12.355      1454      1439     0.0196
  gen3x1      12.165      1475      1461     0.0199
  gen4x1      24.330      1249      1249     0.0169
  gen4x4      97.321      1249      1249     0.0169
  idle x3000, gen1x1 at 74000000 Hz: 3.089 B/clock, job clocks 15383, analytic 15374
  idle x3000, gen1x1 at 1000000000 Hz: 0.229 B/clock, job clocks 207768, analytic 207760
  5 captures x600, gen1x1 at 74000000 Hz: job clocks 30924, analytic 30914
```

## welsi-play

```sh
pcie/build/sim/welsi-play DIR [--psum-bw 16|24] [--chunk N | --split-seed S [--split-max M]] \
                              [--link gen4x4|gen1x1|...|none] [--clk-hz HZ] \
                              [--dump-bin prog.bin] [--dump-res res.bin] [--dump-checks FILE] [--dump-tb DIR] \
                              [--translate-only] [--strict] [--max-report N] [-q]
```

`DIR` holds `program.txt` + `expect.txt` assembled with `--static` (the tight placement by default, `tools/static_sched.py`; the sequential one where the assembler keeps it). The translation follows device.md §4 and §5: RESET → `WELSI_CMD_RESET`; CHECK_SFP → `CAP_SFP`; CHECK_XSRC → `CAP_XD`; CHECK_MODE_ERR → `CAP_STAT`; CHECK_XMEM / CHECK_PMEM → a real read of the checked word with `CAP_XQ` / `CAP_PQ` in a cycle the check resolution chooses (below), else the capture of the write that produced the word, else reported as unverifiable; `tag` = 0-based index of the program line (= of the entry). No entry is added or removed. It refuses (exit 2) WAIT bits and a CHECK_XSRC that is not an `x_src` = 1 xmem write. It then runs the entries as one job (or jobs of N entries, or random lengths 1..M with `--split-seed`), each job with `IRQ_EN` and a result buffer of exactly its captures, checks per job that the interrupt rose, `STATUS`, `ERR`, `RES_COUNT` and `CMD_DONE`, compares every check with the result that verifies it, and prints the mismatches, the accounting of the memory checks, `cycles` (the device's `CYCLES`, which must equal the entry count; `core_prog_tb` prints 2 more), core cycles per second, the modelled hardware time (`JOB_CLOCKS` summed over the jobs, in ms at `CLK_HZ`, and the share of those clocks the core clock ran), and `PASS` / `FAIL`. `--link` / `--clk-hz` choose the link and the clock (default Gen4 x4, 74 MHz, or `$WELSI_LINK` / `$WELSI_CLK_HZ`); the results do not depend on them:

```text
memory checks: xmem 0 (exact 0, later 0, earlier 0, source 0, unverifiable 0), pmem 36 (exact 10, later 23, earlier 3, source 0, unverifiable 0)
modelled hw: job clocks 237 = 0.003 ms at 74.000 MHz, link gen4x4, 7.20 GB/s; core clock ran 63.7% of them
```

**Check resolution** (device.md §4; `translate()`, the same algorithm as `welsi.progbin`, cross-checked byte for byte by `test_sim.py`: `--dump-bin` and `--dump-checks` on every regression program). Under the tight placement a check word is any idle cycle of its port: often between an SFU window's pmem read and its `acc`, or on the write that replaces the word. A read on the check line there would change what the program computes (`--naive-reads`, test only, does exactly that: `ws_signed` then gets three wrong SFU sums, on the device and in Icarus). So per port: a line that reads the word is captured as it is; every other check gets an idle cycle where the word stands (between the write before the check and the next write of the address) and the read is safe (no consumer of the SRAM output up to the next real read, or the last real read was the same unchanged word), by maximum bipartite matching over all checks, preferring its own line, then later cycles, then earlier ones; a check without one is verified by `CAP_XD` / `CAP_SFP` on the write of its word when that captures the data written; the rest (a psum store from the OFIFO with no free cycle) are printed by name as `UNVERIFIABLE`, also with `-q`, and `--strict` fails them.

- `--dump-bin`: the translated `struct welsi_cmd` array. `--dump-res`: the `struct welsi_res` entries the device wrote, in order. They do not depend on the job split (tested). `--dump-checks`: one line per memory check: check, line, address, how (`exact`, `later`, `earlier`, `source`, `unverifiable`), entry of its capture. `--dump-tb DIR`: the entries as the device plays them as a `core_prog_tb` program, each memory check on the entry whose read verifies it (a check verified at the source or unverifiable stays on its line if that line still addresses its word); `regress.sh` plays these in Icarus. `--translate-only`: stop after the translation.
- CHECK_XSRC has no expect value: `core_prog_tb` peeks xmem through a backdoor. `welsi-play` compares the `XD` capture with the first later `XQ` capture of the same address before the address is rewritten, when there is one, and counts the others (`xsrc N of which M read back`). In the regression 14,894 XSRC captures are made, 2,900 of them read back and equal (e.g. all 880 of lenet16 `--check layer`); the rest are recorded in `res.bin`. Since `XD` is `xmem_d`, the value written, `core_prog_tb`'s check ("xmem holds what code_out was") is the same mux check by construction.
- As in `core_prog_tb`, the run fails if `mode_err` rose (`ERR_MODE`) without a CHECK_MODE_ERR expecting 1, or if the program has no checks.

## Regression: `make -C pcie/sim regress`

Builds (`all`), then on the host (needs Python with numpy and torch: by default `../284-WELSI/software/.venv/bin/python` as an interpreter only, CIFAR-10 from `../284-WELSI/software/data`; override with `PY=`, `DATA=`):

1. regenerates the video programs with `tools/gen_video.py` as `hardware/regress/run.sh` does with `FULL_VIDEO=1` (into `pcie/build/sim/regress/gen/`, full-frame `video_diff` / `video_conventional` and their `--gather` variants included),
2. assembles every `run` line of `hardware/regress/tests.txt` with `--static` (the tight placement, as `make regress-static`; the assembler keeps the sequential one for the `--bubbles` lines and `mode_switch`) at its psum_bw, bubbles and seed, plus every `hardware/compiled/examples/*.cmd`, plus the four trained models from `tools/compile_model.py --no-sim` (image 0, `--mode auto` and `ws`; lenet16 and bottleneck also image 2 with `--check layer`),
3. plays each one on the device as one job and again as random-length jobs (≤ 500 entries) and requires both to PASS with byte-identical `res.bin`; writes the check map (`checks.txt`) and the as-played program (`tb/`),
4. plays a sample with Icarus (`make prog ... PLUSARGS=+static` from `hardware/`): the program as assembled and the program as the device plays it (`tb/`), and requires `TB_PASS` for both and tb cycles = device cycles + 2.

Result (2026-12-01, on main @ `54101fa` merged: tight placement, WS gather, registered FIFO heads; 168 s wall on 20 cores, everything in `pcie/build/sim/regress/`, table in `summary.txt`):

**66 passed, 0 failed, 669,021 core cycles; random splits byte-identical on all 66.** Memory checks: 10,224 (CHECK_XMEM 2,908, CHECK_PMEM 7,316): exact 10,172, moved later 43, moved earlier 5, at the source 0, unverifiable 4. The 4 are `ws_os_ws` entries 332-335 (`pmem[0x11f..0x122]`): psum stores from the OFIFO whose word stands only until the end of the program, where every idle pmem cycle already holds another of its 36 checks; the device has no capture of `ofifo_out`, so they are reported by name (a `CAP_PD` capture of `pmem_d` would close this; not added, it would change the contract). Moved checks: `ws_signed` 26, `os_drain_probe` 8, `ws_os_ws` 8, `os_odd_tile` 6.

| Group | Programs | Result | Examples (device cycles; `core_prog_tb` = +2) |
|---|---|---|---|
| `tests.txt` run lines | 37 (all, incl. the 4 full-frame video ones run.sh skips without `FULL_VIDEO`) | 37 PASS | ws_squeezed 899; ws_bubbles 2,854 (sequential); os_tiled 1,866; os_drain_probe 586; video_passes 3,459 (1,621 checks); video_diff 46,067; video_conventional 65,855; video_diff_gather 31,667; video_conv_gather 42,815; cc_conv_pool 1,143; cc_c16_rq_os 1,857 |
| `compiled/examples/*.cmd` | 19 | 19 PASS | big_batched 4,690; stream_overlap 8,193 (577 checks); os_tr_chain2 3,877 |
| models, `--mode ws` (as `hardware/compiled/RESULTS.md`) | 4 | 4 PASS | mlp 28,434; lenet16 24,786; lenet32 126,778 (4,163 checks); bottleneck 23,952: each exactly RESULTS.md's cycles − 2 |
| models, `--mode auto` (the default) | 4 | 4 PASS | mlp 20,789; lenet16 19,099; lenet32 104,084; bottleneck 18,265: `RESULTS_OS.md` − 2 |
| models, `--check layer`, image 2 | 2 | 2 PASS | lenet16 19,099 (1,763 checks); bottleneck 18,265 (1,891 checks): a check costs no cycle in the tight placement |

Icarus cross-check (`core_prog_tb +static`, real RTL with the registered FIFO heads; "as played" = `welsi-play --dump-tb`, with the checks it verifies):

| Test | Icarus | tb cycles | device + 2 | as played | tb cycles | checks |
|---|---|---|---|---|---|---|
| ws_squeezed (16) | TB_PASS | 901 | 901 | TB_PASS | 901 | 357 |
| os_bubbles (16, bubbles 0.3) | TB_PASS | 1,112 | 1,112 | TB_PASS | 1,112 | 49 |
| maxpool_bubbles (16) | TB_PASS | 82 | 82 | TB_PASS | 82 | 15 |
| cc_c16_rq_os (16) | TB_PASS | 1,859 | 1,859 | TB_PASS | 1,859 | 65 |
| video_passes (24) | TB_PASS | 3,461 | 3,461 | TB_PASS | 3,461 | 1,621 |
| cc_os_tr_chain2 (24) | TB_PASS | 3,879 | 3,879 | TB_PASS | 3,879 | 101 |
| cc_auto_os_ws (24) | TB_PASS | 893 | 893 | TB_PASS | 893 | 43 |
| model_mlp (24, auto) | TB_PASS | 20,791 | 20,791 | TB_PASS | 20,791 | 15 |
| ws_signed (16; 26 checks moved) | TB_PASS | 153 | 153 | TB_PASS | 153 | 41 |
| ws_os_ws (16; 8 moved, 4 unverifiable) | TB_PASS | 339 | 339 | TB_PASS | 339 | 85 |
| os_odd_tile (16; 6 moved) | TB_PASS | 140 | 140 | TB_PASS | 140 | 17 |
| os_drain_probe (16; 8 moved) | TB_PASS | 588 | 588 | TB_PASS | 588 | 33 |

`ICARUS_SAMPLE="..."` picks other tests, `NO_ICARUS=1` skips it.

## Simulation speed

About **256,000 core cycles/s** in one process (lenet32 WS: 126,778 cycles in 0.50 s; video_conventional 65,855 in 0.25 s; host: 20-core aarch64; about 294,000 before the registered FIFO heads), about the same per process with 20 in parallel. That is roughly 1,000× the Icarus player (70-1,600 cycles/s in `RESULTS.md`). Each bus clock is two Verilator evaluations (rising and falling edge; the ICG latch updates while the clock is low); bus clocks exceed core cycles by about 6% on the models (the capture register takes one capture per command at a time, and a DMA read burst leaves a 2-clock bubble every 32 entries). `-O3` instead of `-O2` for the generated C++ changed nothing measurable. `welsi_dev_step` returns at once when the device is idle.

## Device tests: `make -C pcie/sim test`

Runs in about 4 s. All pass:

- `welsi-play` on three programs (cc_conv_pool: XD/XQ/STAT at psum_bw 24; ws_squeezed: SFP/PQ/STAT at 24 and at 16; tight placement): one job, `--chunk 1` (1,143 jobs), `--chunk 37`, three random splits; every `res.bin` byte-identical. Refusals: WAIT bits, CHECK_XSRC on a non-write. Check resolution (device.md §4): a CHECK_PMEM on an idle word becomes exactly `read | CAP_PQ` there; one whose read the next `acc` would consume gets it in the `acc` entry instead (`later`); `ws_signed` passes with 26 moved reads while `--naive-reads` (reads on the check lines) gets three wrong SFU sums; `ws_os_ws` passes and names its 4 unverifiable checks even with `-q`, and `--strict` fails it.
- `test_dev` (2,319 / 1,956 / 1,956 checks on the three programs, 0 failed), through `welsi_dev.h` only, with a host model that can fail DMA:
  - registers: ID, VERSION, CAPS (8, 8, psum_bw, 4), RW / RO behaviour, unmapped offsets read 0, `step` burns no clocks when idle;
  - one job = reference; 6 random splits (jobs of 1-7 and 1-400 entries) = reference, CYCLES runs across jobs, 2 irq edges per job; one entry per job;
  - two jobs split mid-program with idle clocks between: same results (core state, FIFOs, SFU, SRAMs kept);
  - PROG_LEN = 0: DONE and IRQ_STATUS at the START write, never BUSY, no DMA;
  - RES_OVERFLOW: buffer full at a single-capture entry (that entry is played, CMD_DONE includes it), RES_CAP = 0, and an entry with all five flags and room for two (SFP and XD written, the rest lost);
  - BAD_CMD at entries 0, n/2, n/3, n/4 with reserved bits 43, 47, 54, 63 (the entry is not played, earlier results all written), the whole reserved mask, and an entry with every legal bit set (accepted, five results in order);
  - DMA errors: a read failing mid-program, the first read failing, the 10th result write failing (9 written, nothing attempted after it); ERR sticky across START, W1C, writing 0 clears nothing, STATUS.ERROR follows ERR;
  - interrupt: no call with IRQ_EN = 0; enabling with a pending status raises the line; W1C of 0 changes nothing, W1C of 1 drops it; low for the whole job and one rise at the end; masking drops it; exact edge sequences, never a call without a change;
  - SOFT_RESET mid-job (BUSY, DONE, ERR, IRQ_STATUS, CYCLES, CMD_DONE, RES_COUNT cleared, IRQ_EN and the job registers kept, at most the one result write already presented completes in the reset's clock and nothing is written after it, no interrupt, core not clocked, the next job correct), SOFT_RESET while a DMA read burst is in flight (dropped, idle within 100 clocks), START + SOFT_RESET in one write;
  - MMIO reads interleaved every 5 clocks with a job (CMD_DONE / RES_COUNT monotonic, BUSY until done, CYCLES ≥ CMD_DONE, results unchanged); START while busy ignored;
  - CYCLES_LO / CYCLES_HI latch; `welsi_dev_run_local` (results, host ops untouched and restored, the host sees the interrupt raised during the call, usage errors return -1);
  - v1.1: `CLK_HZ` (default 74 MHz, follows `set_clk_hz`, RO), `set_link` / `set_clk_hz` accept exactly gen 0-5 × width 1/2/4/8/16 and hz > 0; `JOB_CLOCKS` ≥ `CMD_DONE`, kept after DONE, not counted while idle, reset by `START` and `SOFT_RESET`, counting mid-job; the link model on the program and on two synthetic ones (command-bound, result-bound) under 7 links and 10 link/clock pairs: results byte-identical, `JOB_CLOCKS` within 1% + 16 clocks of the analytic time where one direction carries at least twice the bytes of the other, and between the busier direction's time and both directions' together where they are close (the new ws_squeezed: 14,384 command bytes, 11,424 result bytes: Gen1 x1 4,993 clocks, bounds 4,491..8,189), equal to no limit where the link cannot bind; link and clock changed between jobs; the same job twice gives the same time; `$WELSI_LINK` / `$WELSI_CLK_HZ` (and bad values ignored).
- `welsi-play` under `--link none`, `gen1x1`, `gen1x4`, `gen3x1`, `gen4x4`, `gen5x16`, and Gen1 x1 at 250 MHz, Gen2 x2 at 12,345,678 Hz, Gen3 x1 at 1 GHz in 37-entry jobs: `res.bin` byte-identical to the default run, on all three programs.
- Libraries: NEEDED only libstdc++ / libm / libc / ld-linux, only `welsi_dev_*` exported, `dlopen` on the host, Python `ctypes`, and `dlopen` in a bare `ubuntu:24.04` container, for both `.so`.

## Behaviour where the contract leaves a choice

These are the readings implemented (the contract files are unchanged):

- **tag**: the 0-based index of the program line counting control-word lines only (comments and `#!` directives are not program lines), which is the entry index. `core_prog_tb` reports file line numbers; `welsi-play` prints both.
- **CHECK_XMEM / CHECK_PMEM**: no longer a reading of this README. With the tight placement the rule became the contract's (device.md §4, check resolution), written into device.md together with this change; see the welsi-play section.
- **RES_OVERFLOW** (§3 "the capture that did not fit is lost"): the entry is played and counted in CMD_DONE/CYCLES; its captures that still fit, in result order, are written; the rest are lost; no further entry is played; results already captured are still written before DONE.
- **ERR_DMA**: on a read error, entries fetched but not yet played are not played; results of played entries are still written. On a write error the remaining results are dropped; RES_COUNT counts the entries actually written.
- **ERR** is not cleared by START (sticky, W1C). `welsi_dev_run_local` clears it before its job so that `*err` is that job's.
- **ERR_MODE** is set when `mode_err` rises (edge, not level); a `mode_err` left high by an earlier job is visible in STATUS.MODE_ERR but does not set ERR_MODE again after the host clears it.
- **SOFT_RESET** keeps PROG_ADDR/LEN, RES_ADDR/CAP and IRQ_EN (written by the same CTRL write). An entry is not played in the clock of a SOFT_RESET write. START together with SOFT_RESET is a reset only. A DMA read burst already accepted is drained and discarded, so `welsi_dev_busy` can stay 1 for about one burst (up to ~35 clocks) after the reset.
- **PROG_LEN = 0**: DONE and IRQ_STATUS.DONE are set by the START write itself; BUSY is never 1.
- **MMIO**: each access is one bus clock (a running job advances by one clock). `csr_rdata` is combinational; the CYCLES_HI latch happens at the read's edge. Misaligned or out-of-range offsets read 0 and ignore writes.
- **DMA granularity** of the stand-in (matters to the vfio-user server): one `dma_read` per burst of up to 32 entries (512 bytes, never past the job's last entry), one `dma_write` per 32-byte result entry. `welsi_dev_create(NULL)` is allowed (every DMA then fails). The link model delays when the beats of a burst reach the RTL and when a write is acknowledged; the host is still read once per burst, at acceptance.
- **JOB_CLOCKS** counts every bus clock with `BUSY` = 1, the finishing one included; a `PROG_LEN` = 0 job leaves it 0. A DMA burst still draining after `SOFT_RESET` is not counted (`BUSY` is 0).
- **Checks `core_prog_tb` makes that a device cannot**: the `+static` schedule checks (corelet `quiet` at the `#! quiet` words; the physical monitors every cycle: no OFIFO pop of an incomplete vector, no L0 / IFIFO pop of an empty row or column, no FIFO overflow), "OFIFO empty at a mode change", and X detection. They need hierarchical access; the Icarus cross-check covers them for the sample above, on the program as assembled and as the device plays it.
- **Model cycle counts**: `tools/compile_model.py` defaults to `--mode auto` (`RESULTS_OS.md`); `RESULTS.md` is WS only. The regression runs both; each equals its table's cycles − 2.
