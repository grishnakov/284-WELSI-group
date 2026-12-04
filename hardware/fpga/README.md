# FPGA mapping

The Step 5 flow maps `corelet.v` on a Cyclone IV GX EP4CGX150DF31I7AD with Quartus Prime 19.1. The recorded metrics are slow-corner frequency and power at a 20% input activity factor. Full-core and multicore wrappers have separate results below.

## How to run

Quartus Prime 19.1 (Lite is enough) with the Cyclone IV GX device package. From this directory:

```bash
quartus_sh --flow compile corelet    # synthesis, fit, assembler, timing
quartus_pow corelet                  # power, needs the assembler output
```

or open `corelet.qpf` in the GUI. A full run takes about 2 minutes. Build outputs stay out of git; copy the summaries into `reports/`.

## Results: baseline corelet (2026-11-23)

Top `corelet`, `psum_bw` = 16, RTL snapshot `0538ab8` plus the `fifo_mux_2_1.v` fix below. Quartus Prime 19.1.0 Build 670 Lite, EP4CGX150DF31I7AD. Reports: [`reports/`](reports/).

| Item | Value |
|---|---|
| **Fmax, Slow 1200mV 100C** | **74.41 MHz** (constraint 13.5 ns = 74.07 MHz, setup slack +0.061 ns) |
| Fmax, Slow 1200mV −40C | 83.49 MHz |
| Logic elements | 22,733 / 149,760 (15%) |
| Registers | 14,510 |
| Embedded multipliers, memory bits | 0, 0 (the 4-bit MACs are in LUTs; FIFOs are registers) |
| **Total power at 74.07 MHz, 20% input toggle** | **345.92 mW** |
| Core dynamic / core static / I/O | 215.87 mW / 119.95 mW / 10.10 mW |
| Power estimation confidence | Low (vectorless, no simulation activity file), as expected for this method |

The critical path runs from an IFIFO read pointer through the 64:1 FIFO read mux into a PE accumulator (`ififo … rd_ptr` → `mac_tile … psum_q`), the OS north-operand path. The registered-head build below moves this mux out of the PE cycle. With a 10 ns target the fitter reached 76.35 MHz but missed timing; the numbers above are from the build that meets its constraint.

**Scope of the power number.** It covers `corelet` only: no SRAMs (they sit outside the corelet in `core.v`) and no real I/O, since every port except `clk` is a virtual pin. Virtual pins are not I/O pins, so `POWER_DEFAULT_INPUT_IO_TOGGLE_RATE` never reaches them: on the first run the power analyzer estimated them at 0 toggles. The `.qsf` therefore puts `POWER_TOGGLE_RATE_PERCENTAGE 20` on every input bit (wildcards are not accepted for this assignment) and holds `reset` deasserted. Quartus ignores the assignment on inputs with no logic inside the corelet: `inst[32:7]` (SRAM address and enables, used only in `core.v`), `inst[41]` (SFU parameter write, not implemented yet), and `D_xmem` with `inst[40]`, which only feed the `xmem_d` output mux and were merged into it.

**Fixes needed on the first run.** `rtl/buffers/fifo_mux_2_1.v` (course file) had a generate `for` loop without `generate`/`endgenerate`, which Quartus rejects in Verilog-2001 mode; it is now wrapped. Virtual pins are assigned per bus with `name[*]`.

## Results: corelet with timed inputs and outputs (2026-11-29)

RTL snapshot `c14a5d9`, including the two-cycle REQUANT pipeline. Same tool, device, 13.5 ns clock and 20% toggle setup as the baseline. Reports: [`reports/t24/`](reports/t24/) (`corelet.*` is the plain build, `corelet_timed.*` the timed one, `corelet_timed.io_paths.txt` the worst path per path group).

**Why a second build.** In the plain build every corelet port except `clk` is a virtual pin with no I/O delay, so paths that start at a corelet input or end at a corelet output have no requirement. Its timing report lists 46,344 unconstrained input-port paths and 14,465 unconstrained output-port paths. In `core.v` those outputs are SRAM write data (`xmem_d`, `pmem_d`) captured on the next edge, so they must fit in one cycle.

`corelet_timed.v` is a timing-only wrapper (not in `rtl/`). It registers every corelet input and output, so every path through the corelet is register to register on one clock. It is built as its own project (`corelet_timed.qpf`/`.qsf`, same `corelet.sdc`, same port names, so the virtual-pin and per-bit toggle assignments carry over):

```bash
quartus_sh --flow compile corelet_timed && quartus_pow corelet_timed
quartus_sta -t report_io_paths.tcl      # writes reports/t24/corelet_timed.io_paths.txt
```

How the timing was checked: in `corelet_timed` the unconstrained paths drop to 210 input and 290 output paths. That is one path per virtual pin, from the pin to its wrapper register or back, with no logic on it. The setup analysis now covers paths ending at the `pmem_d`, `xmem_d` and `sfp_out` registers and paths through the SFU round and clamp logic (table below). `corelet.qsf` and `corelet.sdc` are unchanged, so the plain build is still the Step 5 build.

**Output-delay experiment.** In the timing analyzer the virtual pins are ports (`get_ports` returns all 527), and it accepts `set_output_delay` on them, so their paths become constrained. But a virtual pin has no clock pin. The analyzer adds the launch register's clock-tree delay (3.39 ns at Slow 100C) to the data arrival and compares it with an ideal capture clock at time 0. That charges every output path the whole clock insertion delay and credits every input path with it. On the plain fit, with 1 ns input and output delays, the worst path to `pmem_d` came out at −15.99 ns slack (25.08 ns data delay, −3.39 ns skew), mostly routing to virtual-pin cells placed with no timing pressure. The SRAMs in `core.v` share the corelet's clock tree, so a register at each end on the same clock is the right model.

| Item | Baseline (2026-11-23) | Earlier requantizer (2026-11-24) | Plain corelet, `c14a5d9` | **`corelet_timed`, `c14a5d9`** |
|---|---|---|---|---|
| Corelet inputs and outputs timed | no | no | no | **yes** |
| Fmax, Slow 1200mV 100C | 74.41 MHz | 74.5 MHz | 74.0 MHz | **73.19 MHz** |
| Fmax, Slow 1200mV −40C | 83.49 MHz | | 83.22 MHz | **82.1 MHz** |
| Setup slack / TNS, Slow 100C (13.5 ns) | +0.061 / 0 ns | | −0.013 / −0.014 ns | **−0.164 / −0.448 ns** |
| Setup slack / TNS, Slow −40C | +1.523 / 0 ns | | +1.483 / 0 ns | +1.319 / 0 ns |
| Hold slack, Slow 100C / Fast −40C | +0.379 / +0.160 ns | | +0.376 / +0.159 ns | +0.378 / +0.159 ns |
| Critical path | IFIFO `rd_ptr` → PE `psum_q` | IFIFO → PE | L0 `rd_ptr` → OFIFO (WS west path through PE row 7); IFIFO → PE at −0.001 ns | IFIFO `rd_ptr[4]` → PE `psum_q[15]` (OS north path), 13.58 ns, 10 levels |
| Logic elements | 22,733 (15%) | 26,121 | 25,533 (17%) | 25,578 (17%) |
| Registers | 14,510 | | 15,190 | 15,690 (500 are wrapper registers) |
| 9-bit multipliers / memory bits | 0 / 0 | 16 / 0 | 16 / 0 | 16 / 0 |
| Total power, 74.07 MHz, 20% input toggle | 345.92 mW | 351.47 mW | 371.76 mW | 351.16 mW |
| Core dynamic / core static / I/O | 215.87 / 119.95 / 10.10 mW | | 241.52 / 120.13 / 10.10 mW | 220.98 / 120.07 / 10.10 mW |
| Power estimation confidence | Low (vectorless) | Low | Low | Low |

Critical warnings, both timed-I/O builds: 332148 "Timing requirements not met" and 169085 "No exact pin location assignment(s) for 1 pins" (`clk`, expected). Both builds miss the 13.5 ns target, by 13 ps and 164 ps. The constraint was not relaxed and the RTL was not changed, so the Fmax rows are the analyzer's numbers.

**Path groups in `corelet_timed`** (worst setup slack at 13.5 ns, from `corelet_timed.io_paths.txt`):

| Group | Slow 100C | Slow −40C | Worst path |
|---|---|---|---|
| Whole design | −0.164 | +1.319 | IFIFO `rd_ptr` → PE `psum_q` |
| Into the PE accumulators | −0.164 | +1.319 | same |
| To `pmem_d` registers | +0.482 | +1.966 | SFU shift parameter `S` (`sfu_params` `store[386]`) → shift, round, clamp → `pmem_d`, 12.99 ns |
| To `xmem_d` registers | +0.834 | +2.390 | same source → `xmem_d`, 12.64 ns |
| To `sfp_out` registers | +0.834 | +2.288 | same source → `sfp_out` |
| From the REQUANT pipeline register `rq_v_q` | +2.090 | +3.147 | `rq_v_q` → round, clamp → `pmem_d`, 11.76 ns, 12 levels |
| Into `rq_v_q` (lane sum × `M_c` + `B_c`) | +3.306 | +4.620 | `sum` → multiplier → `rq_v_q`, 10.05 ns |
| From the corelet inputs | +0.711 | +2.125 | `inst[35]` (OS drain) → OFIFO write |

**Pipelined REQUANT timing.** The earlier combinational requantizer path to `pmem_d`/`xmem_d` was about 25 ns at the slow corner. With the pipeline register, both halves meet 13.5 ns at Slow 100C: the multiply-add has 3.31 ns slack and the round and clamp into the SRAM write data 2.09 ns. The tightest output path starts at the SFU shift amount `S`, which drives the variable shift. It has 0.48 ns slack, which is thin: an SRAM or M9K input has a different setup time and routing than the wrapper's logic register. `S` does not change during a layer, so a multicycle exception would be defensible, but none is applied. The output paths alone would allow about 76.8 MHz. Fmax is still set by the FIFO read mux → PE paths, IFIFO in OS and L0 in WS. Registering the FIFO head (see the baseline section) is still the fix for a faster clock. (The L0 → OFIFO path counted as WS here cannot be triggered; see "Registered FIFO heads".)

**Power.** The plain corelet's 371.76 mW is the Step 5 figure. The wrapper's 500 extra registers are not part of the design. The wrapper total is lower even so, because in the plain build the virtual-pin cells sit on untimed paths and get placed far from their logic. In the hierarchy table, the corelet's own top-level logic and routing take 80.78 mW in the plain build against 18.08 mW inside the wrapper, and the SFU 28.84 mW against 13.49 mW. The rise from 351.47 mW to 371.76 mW comes with the REQUANT pipeline registers (8 lanes × 33-bit `rq_v_q`) and a different placement. It is a vectorless estimate, so treat differences of a few percent as noise.

## Results: registered FIFO heads (2026-12-01)

RTL snapshot `cdcca54` based on `2438ad1`. Same tool, device and 20% toggle setup as the timed-I/O builds, and the committed 12.5 ns clock for both builds. Reports: [`reports/fifo-heads/`](reports/fifo-heads/):
- `corelet.*`: the plain build.
- `corelet_timed.*`: the timed wrapper, with `corelet_timed.io_paths.txt` from `quartus_sta -t report_io_paths.tcl reports/fifo-heads/corelet_timed.io_paths.txt`.
- `*_74MHz.*`: the same two fits re-timed and power-analysed with a 13.5 ns clock, so their power compares with the earlier timed-I/O numbers.
- `corelet_11ns.*.summary`: an earlier plain build constrained to 11.0 ns (pushed harder).

**What changed.** `fifo_depth64` has two new parameters, both 0 by default, so the course template instance and the OFIFO are unchanged.
- `reg_head = 1` gives the FIFO a head register that holds `q[rd_ptr]` in every cycle. On a pop it loads the next entry through a second read mux indexed by a registered `rd_ptr + 1`, and a write into the slot that will be the head is bypassed into it.
- `reg_flags = 1` makes `empty` and `full` registers computed from the next pointer values.

L0 and IFIFO use both. The output, the flags and every other signal have the same value in every cycle as before (cycle-exact); regression cycle counts are unchanged. The 64:1 read mux and the pointer compare now run in the cycle before the output-stationary multiply-accumulate instead of inside it.

| Item | Earlier plain (`c14a5d9`, 13.5 ns) | **Registered heads, plain** | Earlier `corelet_timed` (13.5 ns) | **Registered heads, `corelet_timed`** |
|---|---|---|---|---|
| Clock constraint of the build | 13.5 ns | **12.5 ns** (committed `corelet.sdc`) | 13.5 ns | **12.5 ns** |
| Fmax, Slow 1200mV 100C | 74.0 MHz | **84.09 MHz** | 73.19 MHz | **80.08 MHz** |
| Fmax, Slow 1200mV −40C | 83.22 MHz | 94.99 MHz | 82.1 MHz | 90.74 MHz |
| Setup slack, Slow 100C | −0.013 ns | **+0.608 ns (met)** | −0.164 ns | **+0.013 ns (met)** |
| Hold slack, Slow 100C / Fast −40C | +0.376 / +0.159 ns | +0.395 / +0.166 ns | +0.378 / +0.159 ns | +0.395 / +0.166 ns |
| Critical path, Slow 100C | L0 `rd_ptr` → OFIFO (cannot be triggered, see below) | `mode_ctrl` `mode_q` → OFIFO write data | IFIFO `rd_ptr` → PE `psum_q` | SFU shift parameter `S` (`sfu_params` `store[387]`) → `pmem_d` |
| Logic elements | 25,533 | 27,807 (+2,274) | 25,578 | 27,889 (+2,311) |
| Registers | 15,190 | 15,382 (+192) | 15,690 | 15,882 (+192) |
| 9-bit multipliers / memory bits | 16 / 0 | 16 / 0 | 16 / 0 | 16 / 0 |
| Total power at 74.07 MHz | 371.76 mW | 376.50 mW (+4.74) | 351.16 mW | 347.48 mW (−3.68) |
| Core dynamic / static / I/O at 74.07 MHz | 241.52 / 120.13 / 10.10 | 246.22 / 120.18 / 10.10 | 220.98 / 120.07 / 10.10 | 217.33 / 120.05 / 10.10 |
| Total power at the committed 80 MHz | – | 396.26 mW (265.92 / 120.22 / 10.12) | – | 364.93 mW (234.72 / 120.09 / 10.12) |
| Power estimation confidence | Low (vectorless) | Low | Low | Low |

**11 ns build.** A plain build of the same RTL constrained to 11.0 ns reached **90.83 MHz** at Slow 100C (102.8 MHz at −40C) and missed 11.0 ns by 9 ps. It used 27,806 LEs and 15,382 registers, and drew 445.99 mW at 90.91 MHz and 387.37 mW at 74.07 MHz. Its limit was the same `mode_q` → OFIFO path. Summaries: `corelet_11ns.*.summary`. The committed plain numbers are the 12.5 ns build above, which meets its constraint. Fmax from a build at a looser constraint is typically lower, because the fitter stops working on timing once the constraint is met.

**Costs.** Area goes up by about 2.3k logic elements, almost all of it the second read mux in each of the 16 L0 and IFIFO lanes. There are 192 more registers: the head, `rd_ptr + 1` and the two flags per lane. At the same 74.07 MHz clock, plain-build power goes up by 4.7 mW (+1.3%); the 11.0 ns build showed +15.6 mW, so placement alone moves this by several mW. The timed build comes out 3.7 mW lower, which is within the noise of a vectorless estimate on a different placement. The plain number is the comparable Step 5 result.

**Clock period.** Both builds meet 12.5 ns (80 MHz) at Slow 100C, which is the period in `corelet.sdc`. The timed build is the tighter of the two: `corelet_timed` times every path of the corelet including its inputs and outputs, and its limit is no longer the FIFO. It is the SFU output path from the shift parameter `S` through the variable shift, round and clamp into `pmem_d` (+0.013 ns), the same path that had 0.48 ns slack in the earlier timed build.

`corelet_timed.io_paths.txt` lists the other groups at Slow 100C:
- `sfp_out`: +0.37 ns.
- From the corelet inputs (`inst[35]`, OS drain → OFIFO): +0.76 ns.
- `xmem_d`: +1.21 ns.
- REQUANT output stage: +1.27 ns.
- Into the PE accumulators: +1.44 ns.
- From the FIFO read pointers, now ending at the L0 head register: +1.61 ns.

The plain corelet's limit is the mode register (`mode_ctrl` `mode_q`) through the PE output mux into the OFIFO write data. `mode` changes only when the core is idle, so that path could take a multicycle exception, but none is applied. No timing exceptions are applied anywhere.

**Two earlier critical paths cannot be triggered. Nothing is excluded in the SDC.** `mac_tile.v` multiplies `mac_a = mode ? in_w : a_q` and `mac_b = mode ? in_n[3:0] : weight_q`, and drives `out_s = mode ? (drain ? psum_q : weight_q) : mac_out`. A path that enters the multiplier through `in_w` or `in_n` needs `mode = 1`. A path that leaves the tile through `out_s = mac_out` needs `mode = 0`. `mode` is one signal, so no path can do both.

The worst earlier plain path (−0.013 ns) is L0 row 7 `rd_ptr` → read mux → `mac_a` → multiplier → `out_s` → OFIFO column 0 `q`: L0 in, `mac_out` out, so it can never be triggered. The second (−0.001 ns), IFIFO column 0 `rd_ptr` → row 1 `psum_q`, enters row 0's multiplier through `mac_b` and leaves through row 0's `out_s = mac_out` into row 1, so it is false as well.

Method:
- RTL snapshot `eb324f1` reproduces the earlier plain summaries exactly.
- Re-time it with `quartus_sta` using `set_false_path` sets that remove only these structurally impossible start/end pairs:
  - L0 or IFIFO → OFIFO;
  - IFIFO → PE rows 1 to 7;
  - L0 row r → PE rows other than r.
- `set_case_analysis` on `mode` would be the direct method, but the 19.1 Lite timing analyzer does not accept it.

With those pairs removed:
- The real limit of that plain fit was **75.59 MHz** at Slow 100C (84.74 MHz at −40C), set by IFIFO `rd_ptr` → row 0 `psum_q` (+0.271 ns at 13.5 ns). That is the output-stationary north-operand path this change cuts.
- Removing the IFIFO → array and L0 → `psum_q` paths as well (weight stationary only) gave 78.20 MHz, limited by `mode_q` → OFIFO.

These exceptions were used for analysis only and are not in `corelet.sdc`.

## Results: SFU REQUANT_MAXPOOL, the current design (2026-12-01)

`sfu_op` 5, REQUANT_MAXPOOL, in `rtl/sfu/sfu.v` implements requantize plus 2×2 max-pool in one SFU window (`hardware/docs/interfaces.md` §7). The change adds one signed `best` register per lane, a compare, a 2:1 mux before the sum adder and a 2:1 mux in front of the requantizer's multiplier. It exists in every build, so these are the reports of the current design. Reports: [`reports/sfu-rqpool/`](reports/sfu-rqpool/):
- `corelet.*`: the plain build at the committed 12.5 ns `corelet.sdc`.
- `corelet_timed.*`: the timed wrapper at its own `corelet_timed.sdc`, 13.0 ns, default seed, with `corelet_timed.io_paths.txt`.
- `*_74MHz.*`: both fits re-timed and power-analysed at 13.5 ns, as for `fifo-heads`.
- `seeds/`: the summaries and path groups of the other timed builds.

Same tool, device and 20% toggle setup. RTL snapshot `2a158b4` also contains the default-off `ofifo_ram` and `weight_rearm` parameters. Its plain fit, timing, and power summaries match the earlier `fa6504a` build apart from date lines.

**Clock periods.**
- **Plain build:** meets the committed **12.5 ns** with +1.050 ns of slack.
- **Timed build at 12.5 ns:** met on 2 of 3 fitter seeds (default −0.359 ns, seed 2 +0.064 ns, seed 3 +0.012 ns). The limiting path, the SFU shift parameter `S` → shift, round, clamp → `pmem_d`, had only +0.013 ns in the earlier `fifo-heads` build (one seed).
- **Its own period.** The timed project therefore has its own constraint, `corelet_timed.sdc`, instead of a pinned seed.
- **12.9 ns** missed on the default seed (−0.080 ns), so seeds 2 and 3 were not run there.
- **13.0 ns** is met on **3 of 3 seeds**. No `SEED` assignment is committed.
- **The timed Fmax quoted is the lowest of the three: 77.77 MHz.** The fitter optimises only to the constraint, so the seed results at one period say nothing about another; each period was rebuilt.

| Timed build | Period | Seed | Setup slack, Slow 100C | Fmax, Slow 100C | Fmax, Slow −40C | Logic elements | Worst path, Slow 100C |
|---|---|---|---|---|---|---|---|
| `seeds/corelet_timed_12.5ns_seed1` | 12.5 ns | default | **−0.359 ns (missed)** | 77.77 MHz | 87.83 MHz | 28,279 | `S` (`store[386]`) → `pmem_d[34]` |
| `seeds/corelet_timed_12.5ns_seed2` | 12.5 ns | 2 | +0.064 ns | 80.41 MHz | 90.89 MHz | 28,323 | `S` → `pmem_d[83]` |
| `seeds/corelet_timed_12.5ns_seed3` | 12.5 ns | 3 | +0.012 ns | 80.08 MHz | 89.81 MHz | 28,206 | `S` → `pmem_d[34]` |
| `seeds/corelet_timed_12.9ns_seed1` | 12.9 ns | default | **−0.080 ns (missed)** | 77.04 MHz | 87.06 MHz | 28,266 | `S` → `pmem_d[65]` |
| `corelet_timed.*` | **13.0 ns** | default | +0.177 ns | 77.98 MHz | 87.37 MHz | 28,331 | `S` (`store[385]`) → `pmem_d[67]` |
| `seeds/corelet_timed_13.0ns_seed2` | **13.0 ns** | 2 | +0.142 ns | **77.77 MHz** | 87.49 MHz | 28,247 | `S` → `pmem_d[99]` |
| `seeds/corelet_timed_13.0ns_seed3` | **13.0 ns** | 3 | +0.607 ns | 80.69 MHz | 90.67 MHz | 28,272 | `S` → `pmem_d[81]` |

The 12.5 ns timed builds are from `fa6504a`, which has the same SFU RTL. Every timed build has 16,010 registers and positive hold slack (+0.377 to +0.396 ns Slow 100C, +0.158 to +0.167 ns Fast −40C).

| Item | Registered heads, plain (before) | **REQUANT_MAXPOOL, plain** | Registered heads, `corelet_timed` (before) | **REQUANT_MAXPOOL, `corelet_timed`** |
|---|---|---|---|---|
| Clock constraint | 12.5 ns | **12.5 ns** (`corelet.sdc`) | 12.5 ns | **13.0 ns** (`corelet_timed.sdc`) |
| Fmax, Slow 1200mV 100C | 84.09 MHz | **87.34 MHz** | 80.08 MHz (one seed) | **77.77 MHz** (lowest of 3 seeds; 77.98 / 77.77 / 80.69) |
| Fmax, Slow 1200mV −40C | 94.99 MHz | 98.65 MHz | 90.74 MHz | 87.37 MHz (default seed) |
| Setup slack, Slow 100C | +0.608 ns | **+1.050 ns (met)** | +0.013 ns | **+0.177 / +0.142 / +0.607 ns (met, 3 of 3)** |
| Hold slack, Slow 100C / Fast −40C | +0.395 / +0.166 ns | +0.395 / +0.167 ns | +0.395 / +0.166 ns | +0.395 / +0.166 ns (default seed) |
| Critical path, Slow 100C | `mode_ctrl` `mode_q` → OFIFO write data | the same (`mode_q` → OFIFO `q0[12]`, 11.36 ns) | SFU shift parameter → `pmem_d` | the same SFU path (13.06 ns, default seed) |
| Logic elements | 27,807 | 28,327 (+520) | 27,889 | 28,331 (+442; default seed) |
| Registers | 15,382 | 15,510 (+128: `best`, 8 × 16 bits) | 15,882 | 16,010 (+128) |
| 9-bit multipliers / memory bits | 16 / 0 | 16 / 0 | 16 / 0 | 16 / 0 |
| Total power at 74.07 MHz | 376.50 mW | **377.45 mW** (+0.95) | 347.48 mW | 362.14 mW |
| Core dynamic / static / I/O at 74.07 MHz | 246.22 / 120.18 / 10.10 | 247.21 / 120.13 / 10.10 | 217.33 / 120.05 / 10.10 | 231.94 / 120.10 / 10.10 |
| Total power at the build clock | 396.26 mW (80 MHz) | 397.29 mW (80 MHz; 266.99 / 120.18 / 10.12) | 364.93 mW (80 MHz) | 371.09 mW (76.92 MHz; 240.86 / 120.12 / 10.11) |

**Timing effects.**
- **Plain build:** Fmax goes up 3.3 MHz. That is placement: the new logic is not on its limiting path.
- **Timed build:** its limit is still the shift-parameter path `S` → `pmem_d`. The fused operation does not touch that logic: only the output select's condition grows from `op == 2` to `op == 2 || op == 5`, with no mux level added. Its data delay ranges from 12.71 to 13.13 ns over the seeds, against 12.84 ns before, and the miss at 12.5 ns comes from where the fitter places the endpoint.
- **The added cost** is the 2:1 mux in front of the multiplier, on the path into the REQUANT pipeline register `rq_v_q`. In the timed builds that group's worst path now starts at the `sfu_op` bits of the control word (`inst_r[37..39]` → `rq_v_q`). Its slack is +0.51 to +0.85 ns at 12.5 ns (+2.27 ns before) and +1.22 ns at 13.0 ns for the default seed. It is not the limit.
- **The power** of the timed build at 74.07 MHz is 14.7 mW above `fifo-heads` on a different placement, with the same vectorless setup. The plain build, the graded configuration, differs by +0.95 mW.

Flow (from this directory):

```bash
quartus_sh --flow compile corelet && quartus_pow corelet                   # plain, corelet.sdc (12.5 ns)
quartus_sh --flow compile corelet_timed && quartus_pow corelet_timed       # timed, corelet_timed.sdc (13.0 ns)
quartus_sta -t report_io_paths.tcl reports/sfu-rqpool/corelet_timed.io_paths.txt
# other seeds: set_global_assignment -name SEED <n> in a copy of corelet_timed.qsf (not committed)
# 74.07 MHz: set the period in the project's SDC to 13.5 ns, then quartus_sta and quartus_pow again
```

## Experiment: OFIFO in block RAM (2026-12-01, not the graded configuration)

**This is an experiment, not the graded configuration.** `corelet.v` is meant to hold no bulk memory, and the default build keeps it that way. Reports: [`reports/ofifo-ram/`](reports/ofifo-ram/):
- `corelet.*` and `corelet_timed.*`: built with the define, at the committed 12.5 ns. `corelet_timed.io_paths.txt` comes from `report_io_paths.tcl`.
- `*_74MHz.*`: the same fits re-timed and power-analysed with a 13.5 ns clock.
- `default_corelet.*.summary`: the same RTL without the define.

`fifo_depth64` has a third option, `use_ram` (default 0). With it, the 64 entries live in an inferred synchronous block RAM (one M9K per OFIFO column) instead of `q0`..`q63` and the 64:1 read mux.
- The RAM is read with the read pointer the next edge will load, so its registered output holds `q[rd_ptr]` in the same cycle as the combinational read.
- A write into the slot being read is bypassed, because the Cyclone IV block RAM returns the old word in that case.
- The behaviour is cycle-exact.

It is reached through `ofifo` (`use_ram`) and `corelet` (`ofifo_ram`). Both parameters are 0 by default, and no port or module name changes. The define `WELSI_OFIFO_RAM` flips both defaults:
- in simulation: `make <target> OFIFO_RAM=1`;
- in Quartus: add `set_global_assignment -name VERILOG_MACRO "WELSI_OFIFO_RAM=1"` to `corelet.qsf` or `corelet_timed.qsf`. This line is not committed.

L0 and IFIFO keep their registered-head register FIFOs.

**The default build is unchanged.** A build without the define, at the committed 12.5 ns, gives fit, timing and power summaries identical to the registered-heads build in `reports/fifo-heads/`. Both have 27,807 LEs, 15,382 registers, 0 memory bits, 84.09 MHz at Slow 100C and 376.50 mW at 74.07 MHz. Summaries: `reports/ofifo-ram/default_corelet.*.summary`.

| Item | Graded configuration, plain (`reports/fifo-heads/corelet.*`) | **OFIFO in block RAM, plain** (`corelet.*`) | Graded, `corelet_timed` | **OFIFO in block RAM, `corelet_timed`** |
|---|---|---|---|---|
| Clock constraint of the build | 12.5 ns | 12.5 ns | 12.5 ns | 12.5 ns |
| Fmax, Slow 1200mV 100C | 84.09 MHz | **89.32 MHz** (met, +1.304 ns) | 80.08 MHz | **82.63 MHz** (met, +0.398 ns) |
| Fmax, Slow 1200mV −40C | 94.99 MHz | 100.81 MHz | 90.74 MHz | 94.18 MHz |
| Critical path, Slow 100C | `mode_q` → OFIFO write data | L0 `rd_en` → L0 head register | SFU shift parameter → `pmem_d` | SFU shift parameter → `pmem_d` |
| Logic elements | 27,807 | **18,179** (−9,628) | 27,889 | **18,154** (−9,735) |
| Registers | 15,382 | **7,326** (−8,056) | 15,882 | **7,826** (−8,056) |
| Memory bits / M9K blocks | 0 / 0 | 8,192 / 8 | 0 / 0 | 8,192 / 8 |
| 9-bit multipliers | 16 | 16 | 16 | 16 |
| Total power at 74.07 MHz | 376.50 mW | **301.66 mW** (171.93 / 119.62 / 10.10) | 347.48 mW | **283.76 mW** (154.10 / 119.56 / 10.10) |
| Total power at 80 MHz | 396.26 mW | 315.46 mW (185.69 / 119.65 / 10.12) | 364.93 mW | 296.13 mW (166.42 / 119.59 / 10.12) |

The power rows give total, then core dynamic / static / I/O in brackets. No timing exceptions are applied.

With the RAM option the timed build is still limited by the SFU output path (shift parameter → `pmem_d`). Its other groups in `corelet_timed.io_paths.txt` all have more slack:
- From the corelet inputs: +0.79 ns.
- `xmem_d`: +1.00 ns.
- `sfp_out`: +1.34 ns.
- From the FIFO read pointers: +1.69 ns.

The timed Fmax rises from 80.08 to 82.63 MHz with a different placement of the smaller design; the SFU path's logic is the same.

The OFIFO's 8,192 storage registers and its read mux were roughly a third of the corelet's logic. They also carried most of the clock-tree load and much of the dynamic power, so moving them into 8 of the device's 720 M9K blocks:
- removes about 35% of the logic elements;
- removes about 20% of the power at equal clock;
- takes the OFIFO write path off the critical list.

The cost is the graded rule that the corelet holds no bulk memory. That is why this stays an option.

## Experiment: L0 and IFIFO in block RAM, and all three FIFOs in block RAM (2026-12-01, not the graded configuration)

**This is an experiment, not the graded configuration.** `corelet.v` is meant to hold no bulk memory, and the default build keeps it that way.

The input-FIFO option is the counterpart of the OFIFO option. `l0` and `ififo` get a `use_ram` parameter and `corelet` gets `infifo_ram`, all 0 by default; each is passed down to `fifo_depth64`'s existing `use_ram` storage.
- With it, the L0 and IFIFO storage goes into one M9K per row and column (16 in total). The block RAM replaces the registered head; the registered flags stay.
- The behaviour is cycle-exact against the register FIFOs in every mode, including the transposed L0 write and the IFIFO's gated output. The read latency does not change: the RAM is read with the read pointer the next edge will load, and a write into the slot being read is bypassed.
- No port or module name changes.

The define `WELSI_INFIFO_RAM` flips the defaults and is independent of `WELSI_OFIFO_RAM`:
- in simulation: `make <target> INFIFO_RAM=1`, or `OFIFO_RAM=1 INFIFO_RAM=1` for all three FIFOs;
- in Quartus: add `set_global_assignment -name VERILOG_MACRO "WELSI_INFIFO_RAM=1"`, plus `set_global_assignment -name VERILOG_MACRO "WELSI_OFIFO_RAM=1"` for all three, to `corelet.qsf` or `corelet_timed.qsf`. These lines are not committed.

**Reports.** All builds use the committed constraints: `corelet` at 12.5 ns (`corelet.sdc`), `corelet_timed` at 13.0 ns (`corelet_timed.sdc`). The RTL snapshot is `32bda28` with this option.
- [`reports/infifo-ram/`](reports/infifo-ram/): L0 and IFIFO in RAM.
- [`reports/all-fifos-ram/`](reports/all-fifos-ram/): all three FIFOs in RAM.
- `*_74MHz.*`: the same fits re-timed and power-analysed with a 13.5 ns clock.
- `reports/infifo-ram/default_corelet.*.summary`: the build without any define. Its fit, timing and power summaries are identical to the current design's in `reports/sfu-rqpool/corelet.*`.

| Item | Current design, plain (`sfu-rqpool/corelet.*`) | **L0+IFIFO in RAM, plain** | **All three in RAM, plain** | Current design, timed (`sfu-rqpool/corelet_timed.*`) | **L0+IFIFO in RAM, timed** | **All three in RAM, timed** |
|---|---|---|---|---|---|---|
| Clock constraint | 12.5 ns | 12.5 ns | 12.5 ns | 13.0 ns | 13.0 ns | 13.0 ns |
| Fmax, Slow 1200mV 100C | 87.34 MHz | **80.08 MHz** (met, +0.013 ns) | **81.29 MHz** (met, +0.199 ns) | 77.98 MHz | **77.18 MHz** (met, +0.044 ns) | **81.97 MHz** (met, +0.801 ns) |
| Fmax, Slow 1200mV −40C | 98.65 MHz | 91.52 MHz | 92.0 MHz | 87.37 MHz | 87.24 MHz | 91.67 MHz |
| Critical path, Slow 100C | (see the SFU section) | L0 RAM → OFIFO write data (a path that cannot be triggered, see below) | IFIFO RAM → row 0 PE `psum_q` | (see the SFU section) | L0 RAM → OFIFO write data (cannot be triggered) | SFU shift parameter → `pmem_d` |
| Logic elements | 28,327 | 20,988 | **11,352** | 28,331 | 21,094 | **11,306** |
| Registers | 15,510 | 11,334 | **3,278** | 16,010 | 11,834 | **3,778** |
| Memory bits / M9K blocks | 0 / 0 | 4,096 / 16 | 12,288 / 24 | 0 / 0 | 4,096 / 16 | 12,288 / 24 |
| Total power at 74.07 MHz | 377.45 mW | 338.77 mW | **260.60 mW** | 362.14 mW | 324.91 mW | 260.93 mW |
| Total power at the build clock | 397.29 mW (80 MHz) | 355.53 mW (80 MHz) | 271.13 mW (80 MHz) | 371.09 mW (76.92 MHz) | 332.44 mW (76.92 MHz) | 266.01 mW (76.92 MHz) |

No timing exceptions are applied. Every build met its constraint on the default seed, so no seed sweep was needed.

**Limiting paths.** With L0 and IFIFO in RAM, the PE operand comes from the M9K's data output, through the write bypass, instead of from the head register. That brings the FIFO read back into the multiply-accumulate cycle; only the 64:1 mux is gone. So both plain builds lose Fmax against the current design (80.08 and 81.29 MHz against 87.34 MHz), although every build meets the committed constraint.

The L0+IFIFO builds are limited by the L0 RAM → multiplier → `out_s` → OFIFO path. That is the same path that can never be triggered as described in "Registered FIFO heads": it enters the multiplier with `mode = 1` and leaves the tile with `mode = 0`. The first real path is L0 RAM → PE `psum_q`, with +0.904 ns in the timed build (`infifo-ram/corelet_timed.io_paths.txt`).

With all three FIFOs in RAM, that path ends at an M9K input register instead, and the plain limit is the real IFIFO RAM → row 0 `psum_q` path.

Putting a register after the RAM output would take the read out of the PE cycle again, but it costs a cycle of read latency, which changes the schedules. So it is not done here.

**Resource and power savings.** All three FIFOs in RAM use 24 of the device's 720 M9K blocks and cut the corelet:
- to 40% of its logic elements;
- to 21% of its registers;
- by 31% in power at equal clock (377.45 → 260.60 mW at 74.07 MHz).

That is the configuration for fitting many corelets in one device. L0 and IFIFO alone save 26% of the logic elements and 10% of the power.

## SFU constant-store multicycle (2026-12-01)

The SFU constants (`M_c`, `B_c`, `S`) live in `sfu_params` `store` and change only on `sfu_param_wr`. The schedule rule in [`hardware/docs/interfaces.md`](../docs/interfaces.md) §7 and §10 allows no `sfu_param_wr` in cycle W−2 or W−1 before any cycle W that consumes a REQUANT / REQUANT_MAXPOOL code, so the constants are stable for two edges before every capture that uses them. Three checks enforce it:
- the `core_prog_tb` player monitor (`+static`, and `+phys` for WAIT-bit programs);
- the `param_hold` case of `make limits`;
- `tools/check_sfu_params.py`.

The paths from `store` to every other register may therefore take two cycles. [`sfu_store_mcp.sdc`](sfu_store_mcp.sdc) states that:
```
set sfu_store [get_registers {*sfu_params:sfu_params_instance|store*}]
set sfu_other [remove_from_collection [all_registers] $sfu_store]
set_multicycle_path -setup -end 2 -from $sfu_store -to $sfu_other
set_multicycle_path -hold  -end 1 -from $sfu_store -to $sfu_other
```
- `corelet_timed.qsf` reads it as a second `SDC_FILE`.
- The plain, graded `corelet` build (`corelet.qsf`, `corelet.sdc`) has no timing exception.
- store → store stays single-cycle, because the constants shift in one word per cycle.
- Setup 3 would exceed the schedule's two-edge guarantee.

**Pitfall: `store*`, not `store[*]`.** The fitter duplicates store registers (`store[62]~_Duplicate_2`; 224 duplicates in the 24-bit core). With the pattern `store[*]` some duplicates fall outside the store set. Real store → store shift paths then get the 2-cycle relationship: 25 ns at 12.5 ns, against 12.5 ns for `store*` or an explicit store → store override. Checked on the same fit with `reports/sfu-store-mcp/vtest.tcl` and `vO.sdc` / `vA.sdc` / `vC.sdc`.

**Coverage check** (`cover.tcl`, `mcp_130/cover.txt`, `corelet_timed_13.0ns/corelet_timed.mcp_coverage.txt`):
- The store set includes the fitter duplicates (640 registers in the 24-bit core, 512 in `corelet_timed`).
- These destinations get twice the period: the pmem and xmem data-in registers (`porta_datain_reg`), `rq_v_q`, and the wrapper's `pmem_d` / `xmem_d` / `sfp_out` registers.
- Every store → store endpoint keeps exactly one period (480 of 480 in `corelet_timed`).
- Hold is clean in every build.
- The exception report lists both exceptions as "Complete (not overridden)".

**Timed corelet (psum_bw 16), committed files.** The build uses `corelet_timed.sdc` at 13.0 ns plus `sfu_store_mcp.sdc`, default seed. Reports: `reports/sfu-store-mcp/corelet_timed_13.0ns/`. It is the timed reference.
- **83.78 MHz** at Slow 100C (met, +1.064 ns), 92.8 MHz at −40C.
- 28,309 LEs, 16,010 registers.
- 363.53 mW at 76.92 MHz; 354.87 mW at 74.07 MHz.
- The SFU shift → `pmem_d` path, the limit before, now has +6.84 ns. The new limits: OS drain input → OFIFO write data (+1.064 ns), `rq_v_q` → `pmem_d` (+1.144 ns), `sfu_op` → `rq_v_q` (+1.145 ns).
- Before, without the exception (`reports/sfu-rqpool/`): 77.77 MHz, the lowest of 3 seeds at 13.0 ns.
- Pushed: one seed at 12.0 ns met with +0.894 ns, **90.04 MHz** (`corelet_timed_16bit_12.0ns/`; one seed, not a committed period).

**24-bit single core** (`ncore_timed.v`, N = 1). One full `core`: corelet, xmem 2048×32 and pmem 2048×192, psum_bw = 24, every input and output registered. RTL snapshot `e46851c`; reports in `reports/sfu-store-mcp/<run>/`; `SOURCE.txt` says how they were built.

| Run | Exception | Period | Slack, Slow 100C | Fmax 100C / −40C | Limiting path |
|---|---|---|---|---|---|
| `base_142` | no | 14.2 ns | −0.681 ns (missed) | 67.2 / 75.7 MHz | SFU shift `S` (`store[385]`) → shift, round, clamp → pmem data-in |
| `base_150` | no | 15.0 ns | +0.352 ns (met) | **68.27** / 75.47 MHz | same |
| `mcp_125` | yes | 12.5 ns | −0.180 ns (missed) | 78.86 / 90.28 MHz | `sfu_op` (`inst[38]`) → `rq_v_q` |
| `mcp_130` | yes | 13.0 ns | −0.069 ns (missed) | 76.52 / 87.57 MHz | `sfu_op` → `rq_v_q` |
| `mcp_132` | yes | 13.2 ns | +0.014 ns (met) | **75.84** / 86.18 MHz | `sfu_op` → `rq_v_q` |
| `mcp_135` | yes | 13.5 ns | +0.886 ns (met) | 79.28 / 89.63 MHz | instruction bits → OFIFO write data |
| `mcp_132_s2` | yes, seed 2 | 13.2 ns | +0.511 ns (met) | 78.81 / 89.38 MHz | `sfu_op` → `rq_v_q` |
| `mcp_132_s3` | yes, seed 3 | 13.2 ns | +0.625 ns (met) | 79.52 / 90.01 MHz | `sfu_op` → `rq_v_q` |

Every 24-bit build uses about 35,400 LEs, 20,848 registers, 458,752 memory bits and 32 nine-bit multipliers. Power: 451.51 mW at 66.67 MHz (`base_150`); 504.21 mW at 75.76 MHz (`mcp_132`). The seed runs were built on fwork, the others on zephyrka (same Quartus).

**The defended 24-bit single-core clock is 75.8 MHz (13.2 ns).**
- It meets on 3 of 3 seeds (+0.014 / +0.511 / +0.625 ns), and 75.84 MHz is the lowest Fmax among the exception fits that met.
- Without the exception the same core meets 15.0 ns: 68.27 MHz.
- 79.28 MHz, seen on the 13.5 ns fit, is not claimed. The 12.5 and 13.0 ns fits missed.

**Next limit.** `inst[37..39]` (`sfu_op`) → `op_rqmax ? best : sum` → requant multiply-add → `rq_v_q`: 13.04 ns of data delay in `mcp_125`. After it come `sum → rq_v_q` and the OS drain input → OFIFO write data.

## Experiment: registered head in front of the L0/IFIFO block RAM (2026-12-01, not the graded configuration)

**This is an experiment, not the graded configuration.** It refines the L0/IFIFO block-RAM option above. `corelet.v` is meant to hold no bulk memory, and the default build keeps it that way.

With `use_ram = 1`, the PE operand used to come straight from the M9K's read data through the write bypass. So the RAM's clock-to-output, the multiply and the add shared one cycle, and L0 RAM → PE `psum_q` limited the all-RAM builds. `fifo_depth64` now has `ram_head` (default 0, only with `use_ram = 1`). It puts a registered head in front of the RAM (first-word fall-through):
- `head_q` holds `q[rd_ptr]` in every cycle, as the register FIFO's head does.
- The RAM is read with the slot after the next head (`rd_n + 1`), so it always holds `q[rd_ptr + 1]`, the word the head loads on a pop. The same old-data bypass as in the plain RAM option covers a write into that slot.
- A write into the slot that becomes the head goes straight into `head_q`.
- A reset loads the stale slot 0 from a small shadow register (`slot0_q`, 4 bits per lane). So `out` is bit-identical to the register FIFO in every cycle, even while empty after a reset.
- The pointers, the flags and the write rule are unchanged. The storage still infers as M9K.
- The existing RAM code (`g_ram`) is untouched, so without the new option today's all-RAM netlist is unchanged.

Names:
- Parameters: `fifo_depth64` `ram_head`, `l0` / `ififo` `ram_head`, `corelet` `infifo_ram_head`, all 0 by default. No port or module name changes; the OFIFO is unchanged.
- Define: `WELSI_INFIFO_RAM_HEAD`, used together with `WELSI_INFIFO_RAM`, and with `WELSI_OFIFO_RAM` for all three FIFOs.
- Quartus: `set_global_assignment -name VERILOG_MACRO "WELSI_INFIFO_RAM_HEAD=1"` in the `.qsf`. Not committed.
- Makefile: `INFIFO_RAM_HEAD=1` (with `INFIFO_RAM=1`).

**Equivalence.** `tb/unit/fifo_ramhead_eq_tb.v`, in `make units` at 50,000 cycles, compares the register FIFO with registered head and flags (as L0 and IFIFO use it) against the RAM with this head.
- Stimulus: random `wr` / `rd` / `in` in phases (random, fill, drain, back-to-back pops with writes, `wr` held while full), plus one- to three-cycle resets.
- Checks: the flags every cycle; `out` on every non-empty cycle; `out` differences while empty counted separately.
- Results: seed 1 at 200,000 cycles, seeds 2 and 3, and eight seeds at 1,000,000 cycles all give 0 flag mismatches, 0 `out` mismatches while not empty, and 0 `out` differences while empty.
- Coverage per 200,000 cycles: about 44k back-to-back pops, 12.9k writes into the next head during a pop, 2.4k writes into the prefetched slot, 43k writes while full and 1.2k reset cycles.
- Fault injection catches broken variants. Without the prefetch bypass: 2,190 non-empty mismatches (fail). Without the head bypass: 67,854 (fail). Loading the head from the RAM at reset instead of the shadow: 2,325 differences, all while empty, which is the case the shadow exists for.

`regress`, `regress-static` and `limits` give identical cycle counts with `INFIFO_RAM=1 INFIFO_RAM_HEAD=1` and with all three FIFOs in RAM plus the head, against the default.

**Fit.** One full 24-bit `core` (`ncore_timed.v`, N = 1: corelet, xmem 2048×32, pmem 2048×192, psum_bw 24, every input and output registered), all three FIFOs in RAM, with the SFU constant-store multicycle (`sfu_store_mcp.sdc`), 12.5 ns. Reports: [`reports/infifo-ram-head/`](reports/infifo-ram-head/) (`SOURCE.txt` lists the runs).

| Item | All three in RAM (`allram_125`) | **All three in RAM + registered head** (`allram_head_125`) |
|---|---|---|
| Fmax, Slow 1200mV 100C | 78.63 MHz (missed 12.5 ns by 0.217 ns) | **82.82 MHz** (met, +0.426 ns) |
| Fmax, Slow 1200mV −40C | 89.66 MHz | 94.65 MHz |
| Hold, Slow 100C / Fast −40C | +0.292 / +0.103 ns | +0.313 / +0.115 ns |
| Limiting path | L0 RAM → PE `psum_q` (rows 1 / 0 / 7: −0.217 / −0.172 / −0.141 ns) | `sfu_op` → requant multiply-add → `rq_v_q` (+0.426 ns) |
| Logic elements / registers | 14,048 / 4,584 | 14,286 / 4,712 (+238 / +128) |
| M9K blocks / memory bits | 80 / 475,136 | 80 / 475,136 |
| Total power at 80 MHz | 369.93 mW | 369.91 mW |

**Seeds.** 12.5 ns does not hold on every seed. 13.0 ns does:

| Run | Seed | Period | Slack, Slow 100C | Fmax 100C / −40C | Limiting path |
|---|---|---|---|---|---|
| `allram_head_125` | 1 (default) | 12.5 ns | +0.426 ns (met) | 82.82 / 94.65 MHz | `sfu_op` → `rq_v_q` |
| `allram_head_125_s2` | 2 | 12.5 ns | −0.038 ns (missed) | 79.76 / 90.93 MHz | `sfu_op` → `rq_v_q` |
| `allram_head_125_s3` | 3 | 12.5 ns | −0.405 ns (missed) | 77.49 / 88.47 MHz | `sfu_op` → `rq_v_q` |
| `allram_head_130_s1` | 1 | 13.0 ns | +0.804 ns (met) | 81.99 / 91.26 MHz | `sfu_op` → `rq_v_q` |
| `allram_head_130_s2` | 2 | 13.0 ns | +0.090 ns (met) | 77.46 / 88.85 MHz | `sfu_op` → `rq_v_q` |
| `allram_head_130_s3` | 3 | 13.0 ns | +0.239 ns (met) | 78.36 / 89.34 MHz | `sfu_op` → `rq_v_q` |

What holds on 3 of 3 seeds with the registered head is **13.0 ns (76.9 MHz)**; 82.82 MHz is one seed. In every seed the limit is the SFU's `sfu_op` → `rq_v_q` path, not the FIFOs: no FIFO-RAM → PE group appears at the top of any of the six path listings. The "before" build (no head) was fitted on the default seed only; its limit is the L0 RAM → PE path that the head removes.

With the head, every FIFO-RAM → PE group leaves the top of the path list. The next groups are:
- instruction bits → OFIFO RAM, +0.82 ns;
- `mode` → OFIFO RAM, +0.91 ns;
- `rq_v_q` → pmem data-in, +0.93 ns;
- instruction bits → PE accumulators, +1.10 to +1.36 ns.

## Build matrix and measurement notes

| Build | Top | Purpose |
|---|---|---|
| Baseline corelet | `corelet`, `psum_bw` = 16 | Step 5 frequency, resource, and power measurements |
| Timed I/O | `corelet_timed` | Timing for paths into and out of the corelet, including SRAM write data |
| Registered FIFO heads | `corelet`, `corelet_timed` | Removes the L0/IFIFO read mux from the PE cycle |
| Dual-mode corelet | `corelet` with WS/OS and full SFU | Measures the current dual-mode design against the baseline |
| Multiple corelets | `multicorelet` | Multicore fit without bulk SRAMs |
| Full cores | `ncore_timed`, `psum_bw` = 16 or 24 | Multicore fit including xmem and pmem |

Each table entry comes from an independent place-and-route build. Multicore resource counts are measured rather than scaled from a single core.

At 16 bits the corelet has 527 port bits, more than the F31 package's user I/O count, so every port except `clk` is a virtual pin. The default FIFOs use registers and mux trees; L0 and IFIFO register their heads and flags, while OFIFO retains the template's combinational read. Optional block-RAM configurations are reported separately.

The reported metrics are Slow 1200mV 100C Fmax, logic elements, registers, embedded multipliers, memory blocks, and total/dynamic/static power at a 20% input toggle rate. Builds containing simulation stubs are not valid hardware measurements.

## Results: weight re-arm option (2026-12-01)

`weight_rearm` = 1 is an optional core configuration (`rtl/array/mac_tile.v`, default 0; `hardware/docs/interfaces.md` §5): an execute token re-arms a PE's weight register, so weights reload without a reset. It was built from RTL snapshot `ba48613`, with registered FIFO heads and the committed 12.5 ns `corelet.sdc`. The parameter is set with `set_parameter -name weight_rearm 1` in a copy of `corelet.qsf` / `corelet_timed.qsf`; `corelet_timed.v` passes it to the corelet. The same tool, device and 20% toggle setup were used, and the fits were re-timed and power-analysed at 13.5 ns (`*_74MHz`) as for `fifo-heads`. Reports: [`reports/rearm/`](reports/rearm/). The later RTL adds only the default-off `ofifo_ram` parameter.

**Default unchanged.** The same RTL built with the default (`weight_rearm` = 0, `reports/rearm/default/`) gives fit, map, timing and power summaries identical to [`reports/fifo-heads/`](reports/fifo-heads/), apart from version and date lines: with 0 the added line in `mac_tile` is constant false and synthesis removes it.

| Item | Registered heads, plain (default) | **Re-arm, plain** | Registered heads, `corelet_timed` (default) | **Re-arm, `corelet_timed`** |
|---|---|---|---|---|
| Fmax, Slow 1200mV 100C (12.5 ns) | 84.09 MHz | **81.76 MHz** | 80.08 MHz | **81.32 MHz** |
| Fmax, Slow 1200mV −40C | 94.99 MHz | 92.32 MHz | 90.74 MHz | 90.96 MHz |
| Setup slack, Slow 100C | +0.608 ns (met) | **+0.269 ns (met)** | +0.013 ns (met) | **+0.203 ns (met)** |
| Hold slack, Slow 100C / Fast −40C | +0.395 / +0.166 ns | +0.395 / +0.167 ns | +0.395 / +0.166 ns | +0.395 / +0.152 ns |
| Critical path, Slow 100C | `mode_ctrl` `mode_q` → OFIFO write data | same | SFU shift parameter → `pmem_d` | same (`store[385]` → `pmem_d[33]`) |
| Logic elements | 27,807 | 27,811 (+4) | 27,889 | 27,977 (+88) |
| Registers | 15,382 | 15,382 | 15,882 | 15,882 |
| 9-bit multipliers / memory bits | 16 / 0 | 16 / 0 | 16 / 0 | 16 / 0 |
| Total power at the committed 80 MHz | 396.26 mW | **395.21 mW** | 364.93 mW | 374.90 mW |
| Core dynamic / static / I/O at 80 MHz | 265.92 / 120.22 / 10.12 | 264.89 / 120.20 / 10.12 | 234.72 / 120.09 / 10.12 | 244.64 / 120.13 / 10.12 |
| Total power at 74.07 MHz | 376.50 mW | 375.53 mW | 347.48 mW | 356.71 mW |

The logic is one AND term per PE on the clear of an existing register, so the differences are placement: both builds still meet 12.5 ns, the plain Fmax is 2.3 MHz lower and the timed one 1.2 MHz higher, and the critical paths are the default ones. Power moves by −1.0 mW (plain) and +10.0 mW (timed) at 80 MHz, within the spread of vectorless estimates between fits (estimation confidence Low, as before). Critical warnings as in the default builds: 169085 (`clk` pin location).

Flow, from a copy of this directory:

```bash
echo 'set_parameter -name weight_rearm 1' >> corelet.qsf          # (corelet_timed.qsf for the wrapper)
quartus_sh --flow compile corelet && quartus_pow corelet
# 13.5 ns re-timing of the same fit: change the period in corelet.sdc, then
quartus_sta corelet && quartus_pow corelet                        # -> *_74MHz files
```

## Multi-corelet fit (2026-12-01)

How many copies of the graded `corelet` fit the EP4CGX150 and at what clock and power. Wrapper: `multicorelet.v` (fit only, not in `rtl/`). It holds `ncore` unchanged `corelet` instances. They share one `inst` input, registered in the wrapper and fanned out to all cores; that fan-out is timed. Every other corelet input (`reset`, `D_xmem`, `xmem_q`, `pmem_q`) and every output is separate per core, and all of them are virtual pins, so synthesis cannot merge the cores. With `inst_per_core = 1` (default 0) each corelet gets its own `(* preserve, dont_merge *)` copy of the `inst` register, at the same latency. Corelet RTL snapshot: `1526285` (one corelet: 27,807 LEs, 84.09 MHz). These builds predate the REQUANT_MAXPOOL SFU in snapshot `32bda28`. Same tool, device and settings as `corelet.qsf`, 20% toggle on every input bit and `reset` held at 0. Reports: [`reports/multicore/`](reports/multicore/), one folder per build.

`multicorelet_gen.py` writes the `.qpf`/`.qsf`/`.sdc` for any N, defines and parameters. It generates the per-bit power lines, because that assignment takes no wildcards. `multicorelet_build.sh` generates the project and runs the build under `nohup`. From this directory:

```bash
./multicorelet_build.sh N BUILD_DIR [--define WELSI_OFIFO_RAM=1] [--param inst_per_core=1] [--period 12.500]
#   = multicorelet_gen.py ... ; quartus_sh --flow compile multicorelet && quartus_pow multicorelet
#   log BUILD_DIR/build.log, exit status BUILD_DIR/build.done, seconds BUILD_DIR/build.time
```

All builds use a 12.5 ns constraint (80 MHz), and power is computed at 80 MHz. Every row below fits and meets 12.5 ns at Slow 1200mV 100C. The only critical warning is 169085 (`clk` pin location).

| N | Defines / params | LEs (of 149,760) | Registers | Memory bits / M9K | Fmax, Slow 100C | Setup slack | Worst path, Slow 100C | Total power (dyn / static / I/O) | Build |
|---|---|---|---|---|---|---|---|---|---|
| 1 | (reference, `reports/fifo-heads/`) | 27,807 (19%) | 15,382 | 0 / 0 | 84.09 MHz | +0.608 | `mode_q` → OFIFO write data | 396.26 mW (265.92 / 120.22 / 10.12) | |
| 2 | – | 55,503 (37%) | 30,781 | 0 / 0 | 84.39 MHz | +0.650 | shared `inst_q[35]` → core 0 OFIFO | 654.43 mW (522.60 / 121.71 / 10.12) | 8:44 |
| 4 | – | 113,273 (76%) | 61,741 | 0 / 0 | **81.51 MHz** | +0.232 | shared `inst_q[35]` → core 0 OFIFO | 1099.48 mW (964.73 / 124.63 / 10.12) | 19:04 |
| 4 | `inst_per_core=1` | 113,534 (76%) | 61,792 | 0 / 0 | **84.93 MHz** | +0.726 | core 1 `mode_q` → core 1 PE `psum_q` | 1051.56 mW (917.01 / 124.43 / 10.12) | 17:14 |
| 6 | `WELSI_OFIFO_RAM=1` | 112,825 (75%) | 44,267 | 49,152 / 48 | 86.54 MHz | +0.945 | shared `inst_q[35]` → core 4 PE `psum_q` | 1126.47 mW (991.98 / 124.37 / 10.12) | 15:20 |
| 6 | `WELSI_OFIFO_RAM=1`, `inst_per_core=1` | 113,115 (76%) | 44,352 | 49,152 / 48 | 84.88 MHz | +0.718 | core 2 `inst_q[35]` → core 2 OFIFO M9K write port | 1111.08 mW (976.47 / 124.49 / 10.12) | 13:50 |
| 7 | `WELSI_OFIFO_RAM=1` (built on a second machine) | 130,844 (87%) | 51,642 | 57,344 / 56 | 81.89 MHz | +0.288 | shared `inst_q[35]` → core 0 PE `psum_q` | 1357.05 mW (1220.96 / 125.97 / 10.12) | 18:21 |

`n6-allram/` and `n8-allram/` hold builds with L0/IFIFO in RAM as well; see `SOURCE.txt` in each.

Observations:
- **Area scales linearly; nothing was merged.** LEs are within 2% of N × one corelet for the graded corelet (4 × 27,807 = 111,228) and within 3.5% for the OFIFO-in-RAM corelet (6 × 18,179 = 109,074). Registers are N × 15,382 (graded) or N × 7,326 (RAM), plus the `inst` register.
- **How many fit.** The graded corelet fits 4 at 76% of the device. A fifth would be about 139k LEs (93%) and was not built, and 6 cannot fit. With the OFIFO in block RAM, 6 fit at 75% and 7 at 87%, using only 48 or 56 of the 720 M9Ks. LEs run out first; memory blocks do not.
- **Shared `inst` fan-out.** With one shared `inst` register, its fan-out becomes the worst path from N=2 upward. Bit 35, the OS drain bit, drives every OFIFO column and PE of every core. At N=4 graded it costs 2.6 MHz against one corelet. One register per core (`inst_per_core=1`) gives the clock back: 84.93 MHz, slightly above one corelet. The worst path is then the corelet's own `mode_q` path again. The cost is +51 registers and +261 LEs. Only 17 of the 43 `inst` bits drive logic in a corelet, so each extra core adds 17 registers, not 43; the other 26 bits are removed as in the single-corelet build. At N=6 with the OFIFO in RAM the shared build already reaches 86.54 MHz, and the per-core build comes out 1.7 MHz lower. That build's worst path is a per-core `inst_q[35]` into an M9K write port. At that size the difference is placement, so per-core registers only pay off when the shared fan-out is the limit (N=4 graded).
- **Power.** Dynamic power grows close to linearly with N: about 220 to 260 mW per added graded core (N=1 → 2 → 4), and about 230 mW per added RAM core (N=6 → 7), at 80 MHz. Static power stays at 120 to 126 mW. These are vectorless estimates (confidence Low).
- Peak memory is 4.4 GB for N=4 and N=6 (fitter); wall time is 9 to 19 minutes per build on a 16-core machine.

## Multi-core fits with SRAMs (2026-12-01)

N full `core`s (corelet + its xmem 2048x32 and pmem SRAMs) use the `rtl/system/ncore_top.v` configuration. Wrapper: `ncore_timed.v` (fit and timing only, not in `rtl/`). It registers every input and output of the N-core top, as `corelet_timed.v` does for one corelet, so every path is register to register on one clock. With `inst_per_core = 1` (the default, used for every build below) each core gets its own `(* preserve, dont_merge *)` copy of the `inst` and `reset` registers, and the wrapper instantiates the N `core`s itself with `ncore_top`'s wiring (`ncore_top` is pure wiring). `inst_per_core = 0` instantiates `ncore_top` unchanged. `D_xmem` is one 32-bit word per core; `ofifo_valid` and `sfp_out` come out per core. All ports except `clk` are virtual pins, 20% toggle on every input bit, `reset` held at 0, same tool, device and settings as `corelet.qsf`.

```bash
./ncore_timed_build.sh N BUILD_DIR [--define WELSI_INFIFO_RAM=1 ...] [--param psum_bw=24] [--period 13.170] [--sfu-store-mcp] [--seed N]
#   = ncore_timed_gen.py ... ; quartus_sh --flow compile ncore_timed && quartus_pow ncore_timed
#   --sfu-store-mcp appends the four commands of sfu_store_mcp.sdc to the generated .sdc
#   --seed N adds SEED N to the .qsf (omitted: Quartus default 1)
```

The SRAM models infer as M9K block RAM (Simple Dual Port, with Quartus pass-through logic for the read-during-write behaviour, warning 276020): per core 8 M9K for xmem, 32 for pmem at `psum_bw` = 16 (2048x128) and 48 at `psum_bw` = 24 (2048x192). With all three FIFOs in RAM a core adds 24 M9K, so 8 cores use 512 (psum16) or 640 (psum24) of the 720 M9Ks: beyond 8 cores at 24 bits the M9Ks run out before the LEs.

**Exception checks** (`--sfu-store-mcp` rows, `ncore_timed.mcpcheck.txt` in each folder, from `quartus_sta -t mcpcheck.tcl`): both multicycles are listed Complete (not overridden), `store*` includes the fitter's `~_Duplicate` copies, store -> store keeps a one-period relationship, store -> other registers gets two, and hold is clean at all three corners.

Every table below uses Slow 1200mV 100C and power at the constraint frequency (vectorless, confidence Low). A missed constraint is listed with its Fmax but does not provide a usable clock. RTL sources: **A** = combined snapshots `23e9284`, `019817c`, and `c24fdf6`; **M** = `e425f95`; **H** = `cdc4b9f`; **C** = `1526285` (corelet-only sweep, zephyrka). `SOURCE.txt` in each folder has the details. Folders are under [`reports/multicore/`](reports/multicore/).

**Full cores with SRAMs (`ncore_timed`).** Defines: R = `WELSI_INFIFO_RAM=1` + `WELSI_OFIFO_RAM=1`, H = `WELSI_INFIFO_RAM_HEAD=1`; X = `--sfu-store-mcp`.

| Folder | N | psum_bw | Defines | Constraint | Status | Setup slack | Fmax | LEs (of 149,760) | M9K (of 720) | Total power | RTL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `n1-core-psum24` | 1 | 24 | – | 12.5 ns | miss | −1.657 | 70.64 MHz | 34,850 | 56 | 511.18 mW | A |
| `n1-core-psum24` | 1 | 24 | – | 14.2 ns | **meets** | +0.372 | 72.32 MHz | 34,870 (23%) | 56 | 465.31 mW | A |
| `n4-core-graded` | 4 | 16 | – | 12.5 / 13.15 ns | miss | −0.630 / −0.084 | 76.16 / 75.56 MHz | 114,488 | 160 | – | A |
| `n4-core-graded` | 4 | 16 | – | 13.4 ns | **meets** | +0.335 | 76.54 MHz | 114,580 (77%) | 160 | 1110.22 mW | A |
| `n4-core-graded-mcp` | 4 | 16 | X | 12.5 ns | **meets** | +0.234 | 81.53 MHz | 116,280 (78%) | 160 | 1218.23 mW | M |
| `n4-core-psum24` | 4 | 24 | – | 12.5 ns | did not finish (map 176k LEs, ~93% expected; stopped) | | | | | | A |
| `n4-core-psum24-mcp` | 4 | 24 | X | 13.2 ns | stopped in synthesis (not needed) | | | | | | M |
| `n8-core-allram` | 8 | 16 | R | 12.7 ns | miss | −0.269 | 77.11 MHz | 90,494 | 512 | – | A |
| `n8-core-allram` | 8 | 16 | R | 13.0 ns | **meets** | +0.027 | 77.08 MHz | 90,483 (60%) | 512 | 1425.63 mW | A |
| `n8-core-allram-mcp` | 8 | 16 | R, X | 12.7 ns | **meets** | +0.022 | 78.88 MHz | 93,530 (62%) | 512 | 1472.71 mW | M |
| `n8-core-allram-head-mcp` | 8 | 16 | R, H, X | 12.5 ns | **meets** | +0.912 | 86.3 MHz | 95,877 (64%) | 512 | 1533.91 mW | H |
| `n8-core-allram-psum24` | 8 | 24 | R | 12.7 / 13.46 ns | miss | −0.747 / −0.449 | 74.37 / 71.9 MHz | 109,019 | 640 | – | A |
| `n8-core-allram-psum24-mcp` | 8 | 24 | R, X | 13.2 ns | miss | −0.427 | 73.38 MHz | 113,445 | 640 | – | M |
| `n8-core-allram-psum24-mcp` | 8 | 24 | R, X | 13.65 ns | **meets** | +0.367 | 75.28 MHz | 113,471 (76%) | 640 | 1733.76 mW | M |
| `n8-core-allram-head-psum24-mcp` | 8 | 24 | R, H, X | 12.9 ns | miss | −0.255 | 76.02 MHz | 115,867 | 640 | – | H |
| `n8-core-allram-head-psum24-mcp` (seed 1) | 8 | 24 | R, H, X | 13.17 ns | **meets** | +0.247 | 77.38 MHz | 115,822 (77%) | 640 | 1816.41 mW | H |
| `…/seed2` | 8 | 24 | R, H, X | 13.17 ns | **meets** | +0.526 | 79.09 MHz | 115,851 | 640 | 1833.58 mW | H |
| `…/seed3` | 8 | 24 | R, H, X | 13.17 ns | **meets** | +0.188 | 77.03 MHz | 115,877 | 640 | 1827.14 mW | H |
| `…/main-ca058a5` | 8 | 24 | R, H, X | 13.17 ns | **meets** | +0.247 | 77.38 MHz | 115,822 (77%) | 640 | 1816.41 mW | `ca058a5` |

**Corelet only, no SRAMs (`multicorelet`, section above).** All at 12.5 ns.

| Folder | N | Defines | Status | Setup slack | Fmax | LEs | M9K | Total power | RTL |
|---|---|---|---|---|---|---|---|---|---|
| `n2` | 2 | – | **meets** | +0.650 | 84.39 MHz | 55,503 | 0 | 654.43 mW | C |
| `n4` | 4 | – | **meets** | +0.232 | 81.51 MHz | 113,273 | 0 | 1099.48 mW | C |
| `n4-inst-per-core` | 4 | `inst_per_core=1` | **meets** | +0.726 | 84.93 MHz | 113,534 | 0 | 1051.56 mW | C |
| `n6-ofifo-ram` | 6 | OFIFO_RAM | **meets** | +0.945 | 86.54 MHz | 112,825 | 48 | 1126.47 mW | C |
| `n6-ofifo-ram-inst-per-core` | 6 | OFIFO_RAM, `inst_per_core=1` | **meets** | +0.718 | 84.88 MHz | 113,115 | 48 | 1111.08 mW | C |
| `n7-ofifo-ram` | 7 | OFIFO_RAM | **meets** | +0.288 | 81.89 MHz | 130,844 | 56 | 1357.05 mW | C |
| `n8-ofifo-ram` | 8 | OFIFO_RAM | did not finish (map 169k LEs; fitter stopped in placement preparation) | | | | | | C |
| `n6-allram` | 6 | R | miss at 12.5 (−0.430, 77.34 MHz); **meets** 12.95 ns, +0.233, 78.63 MHz | | | 65,767 | 144 | 875.81 mW | A |
| `n8-allram` | 8 | R | miss at 12.5 (−0.177, 78.88 MHz); **meets** 12.7 ns, +0.070, 79.18 MHz | | | 88,343 | 192 | 1138.87 mW | A |

Observations:
- **8 cores with their SRAMs fit** at both widths once the three FIFOs are in block RAM; 4 graded cores (no RAM options) are the most that fit (77%).
- **The 8-core VGG16 clock is 75.93 MHz** (13.17 ns; `psum_bw` = 24, R, H, X), met on 3 of 3 fitter seeds (lowest Fmax 77.03 MHz), and reproduced on snapshot `ca058a5` (fit, timing and power summaries identical to seed 1). One 24-bit core with the exception meets 75.76 MHz (13.2 ns), so 8 cores run at the single-core clock.
- **What limits the clock**, in the order it was removed: the SFU constant store into the pmem write data (removed by the exception), the L0 block-RAM read into the PE accumulators (removed by the registered head), and now the SFU op bits of `inst` into the SFU multiply-add register, inside each core and launched from its own `inst` copy (no wrapper-to-core fan-out).
- **Power** at the 8-core VGG16 point is 1.82 W total (1.68 W core dynamic).

## Fused PE datapath (`PE_FUSED`, default off) (2026-12-03)

`mac_tile.v` parameter `fused` (`corelet` `pe_fused`, define `WELSI_PE_FUSED=<1|2>`, Quartus `VERILOG_MACRO`). Both modes multiply the registered operands `a_q * weight_q`; in OS the product is added one cycle later.
- **1:** drain-output mux.
- **2:** the weight operand is gated by the execute token.

Reports: [`reports/pe-fused/`](reports/pe-fused/). Its README has the full tables, worst paths, power at both points, the per-PE entity counts, path-group slacks and commands.

Fmax is at Slow 1200mV 100C; power is vectorless, total at 80 MHz.

**Plain `corelet`, 12.5 ns, seeds 1 / 2 / 3.**

| Variant | LEs | Fmax (MHz) | Slack (ns) | Power @80 MHz (mW) | `mac_array` LEs (seed 1) |
|---|---|---|---|---|---|
| off (base) | 28,327 / 28,257 / 28,250 | 87.34 / 82.87 / 84.68 | +1.050 / +0.433 / +0.691 | 397.29 / 396.63 / 395.07 | 6,316 |
| 1 | 28,889 / 28,791 / 28,751 | 85.68 / 85.91 / 82.99 | +0.828 / +0.860 / +0.450 | 395.52 / 394.02 / 392.08 | 6,847 |
| 2 | 28,296 / 28,250 / 28,254 | 85.04 / 85.22 / 86.94 | +0.741 / +0.765 / +0.998 | 395.65 / 397.63 / 392.38 | 6,310 |

**`corelet_timed`, 13.0 ns + `sfu_store_mcp.sdc`, seeds 1 / 2 / 3.**

| Variant | LEs | Fmax (MHz) | Slack (ns) |
|---|---|---|---|
| off (base) | 28,309 / 28,277 / 28,313 | 83.78 / 82.58 / 80.67 | +1.064 / +0.890 / +0.604 |
| 1 | 28,873 / 28,839 / 28,840 | 84.90 / 82.55 / 83.63 | +1.221 / +0.886 / +1.042 |
| 2 | 28,361 / 28,302 / 28,303 | 84.83 / 85.34 / 82.97 | +1.212 / +1.282 / +0.947 |

**8 cores with SRAMs** (`ncore_timed`, `psum_bw` = 24, all three FIFOs in block RAM, `--sfu-store-mcp`, 13.17 ns, 640 M9K). H = `WELSI_INFIFO_RAM_HEAD=1`.

| Build | Seeds | Meets 13.17 ns | Slack (ns) | Fmax (MHz) | LEs | Limit |
|---|---|---|---|---|---|---|
| fused 2, no H | 1 / 2 / 3 | 1 of 3 | −0.607 / +0.384 / −0.111 | 72.58 / 78.21 / 75.30 | 113,211 / 113,169 / 113,146 | SFU op → `rq_v_q` |
| fused 2, no H, seed 1 at 14.03 ns | 1 | meets 14.03 ns | +0.893 | 76.12 | 113,141 | SFU op → `rq_v_q` |
| fused 2 + H | 1 | 1 of 1 | +0.042 | 76.17 | 115,822 | SFU op → `rq_v_q` |
| reference H, not fused (`multicore/n8-core-allram-head-psum24-mcp`) | 1 / 2 / 3 | 3 of 3 | +0.247 / +0.526 / +0.188 | 77.38 / 79.09 / 77.03 | 115,822 / 115,851 / 115,877 | SFU op → `rq_v_q` |
| reference, no H, not fused (`multicore/n8-core-allram-psum24-mcp`) | 1 | miss at 13.2 ns | −0.427 | 73.38 | 113,445 | L0 M9K → PE `psum_q` |

What the numbers say:
- **Default off reproduces the reference exactly.** With the option off, the fit, timing and power summaries are identical to the committed reference: `pe-fused` with no define, seed 1, gives 28,327 LEs, 87.34 MHz, 397.29 mW.
- **Step 5 corelet, 3 seeds: variant 2 costs nothing but gains no clock.**
  - Area is the same: `mac_array` −6 LEs, about −11 across the 64 `mac_tile`s.
  - Power is the same, within the ~2 mW seed spread.
  - Fmax is not lower on the median or the worst seed, but the differences are within the 4.5 MHz seed spread, so no clock gain is claimed.
  - Variant 1 costs about 530 LEs and has no advantage.
- **Why it does not move the clock:**
  - The limiting path of the plain corelet is mode_ctrl `mode_q` → OFIFO data in 8 of 9 builds; the ninth, fused 2 seed 2, is IFIFO flag → head.
  - `corelet_timed` is limited by the wrapper's `inst_r` or `mode_q` into the OFIFO, by an IFIFO pointer → head path, or by the SFU, never by a path ending inside a PE.
  - In the fused PE, `mode` still reaches the multiplier (it selects the multiplier's signedness, `mac_signed`, and in variant 2 gates its weight operand).
  - One multiplier-adder per PE was already shared by both modes before this change.
- **8 cores, 24-bit, FIFOs in block RAM: the fused PE without the head clears the RAM → PE path but does not hold 13.17 ns.**
  - The FIFO-RAM → PE paths have at least +1.5 ns of slack. The same configuration without the fused PE missed 13.2 ns by 0.427 ns on that path.
  - It is about 2,600 LEs smaller than the head-register build.
  - But it meets 13.17 ns on only 1 of 3 seeds (−0.607 / +0.384 / −0.111 ns), limited each time by the SFU op bits of `inst` → `rq_v_q`. The head-register build meets on 3 of 3.
  - Combining the head and the fused PE meets on seed 1 with less slack (+0.042) than the head alone (+0.247), for the same LEs.
  - **The committed 8-core reference (head register, 13.17 ns, 75.93 MHz) stays the configuration to quote; the fused PE is not shown to be better there.**
- **Not verified:** one fitter run per seed, vectorless power, no board.
