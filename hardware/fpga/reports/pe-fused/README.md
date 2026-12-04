# Fused WS/OS PE (`WELSI_PE_FUSED`): fitter-seed sweep (2026-12-03)

Does the fused processing element change the Step 5 FPGA result? The fused PE is `mac_tile.v` parameter `fused`, set with
`WELSI_PE_FUSED`: 1 = drain-output mux, 2 = token-gated weight operand. Each build is fitted on 3 seeds, because
placement noise on this design is ±2 MHz or more.

Tool and device are the same as `corelet.qsf`: Quartus Prime 19.1 Lite, EP4CGX150DF31I7AD.
Every number below was read from the summaries in these folders. Fmax and slack are at Slow 1200mV 100C.
Power is vectorless (confidence Low), in mW, as total / core dynamic / core static / I/O.

## Sources
- **base**: `main` @ e99d21a.
- **fused0-default, fused1, fused2**: `pe-fused` @ 0e96f1d.
  - `pe-fused` @ 911f683 differs from 0e96f1d only by a merge of `main` that drops a generated doc. `hardware/rtl` and `hardware/fpga` are identical.

## Folders
- **Naming:** `<variant>-<project>-seed<N>`. Each folder holds `*.fit / map / sta / pow .summary`.
- **`*_74MHz.summary`**: the same fit, re-timed and power-analysed with the SDC period set to 13.5 ns (74.07 MHz).
- **`fused0-default-corelet-seed1`**: the branch with no define, which must reproduce the base. It does: 28,327 LEs, 87.34 MHz, 397.29 mW, identical to `base-corelet-seed1` and to `reports/sfu-rqpool/`.

## Plain `corelet` (`corelet.sdc`, 12.5 ns)

| Variant | Seed | LEs | Regs | Fmax (MHz) | Slack (ns) | Worst path | Power @80 MHz | Power @74.07 MHz |
|---|---|---|---|---|---|---|---|---|
| base | 1 | 28,327 | 15,510 | 87.34 | +1.050 | mode_q → ofifo col0 | 397.29 / 266.99 / 120.18 / 10.12 | 377.45 / 247.21 / 120.13 / 10.10 |
| base | 2 | 28,257 | 15,510 | 82.87 | +0.433 | mode_q → ofifo col1 | 396.63 / 266.33 / 120.18 / 10.12 | 376.84 / 246.60 / 120.13 / 10.10 |
| base | 3 | 28,250 | 15,510 | 84.68 | +0.691 | mode_q → ofifo col2 | 395.07 / 264.78 / 120.17 / 10.12 | 375.39 / 245.16 / 120.12 / 10.10 |
| fused1 | 1 | 28,889 | 15,581 | 85.68 | +0.828 | mode_q → ofifo col1 | 395.52 / 265.19 / 120.21 / 10.12 | 375.81 / 245.54 / 120.17 / 10.10 |
| fused1 | 2 | 28,791 | 15,581 | 85.91 | +0.860 | mode_q → ofifo col7 | 394.02 / 263.69 / 120.20 / 10.12 | 374.42 / 244.16 / 120.16 / 10.10 |
| fused1 | 3 | 28,751 | 15,581 | 82.99 | +0.450 | mode_q → ofifo col6 | 392.08 / 261.76 / 120.20 / 10.12 | 372.63 / 242.37 / 120.16 / 10.10 |
| fused2 | 1 | 28,296 | 15,581 | 85.04 | +0.741 | mode_q → ofifo col4 | 395.65 / 265.33 / 120.19 / 10.12 | 375.93 / 245.68 / 120.14 / 10.10 |
| fused2 | 2 | 28,250 | 15,581 | 85.22 | +0.765 | ififo col7 empty_q → head_q[1] | 397.63 / 267.33 / 120.18 / 10.12 | 377.77 / 247.53 / 120.13 / 10.10 |
| fused2 | 3 | 28,254 | 15,581 | 86.94 | +0.998 | mode_q → ofifo col3 | 392.38 / 262.08 / 120.18 / 10.12 | 372.90 / 242.66 / 120.13 / 10.10 |

`mode_q` is `mode_ctrl:mode_ctrl_instance|mode_q`. The OFIFO endpoints are `fifo_depth64` data registers.

## `corelet_timed` (`corelet_timed.sdc` 13.0 ns + `sfu_store_mcp.sdc`)

| Variant | Seed | LEs | Regs | Fmax (MHz) | Slack (ns) | Worst path |
|---|---|---|---|---|---|---|
| base | 1 | 28,309 | 16,010 | 83.78 | +1.064 | inst_r[35] → ofifo col2 |
| base | 2 | 28,277 | 16,010 | 82.58 | +0.890 | sfu lane3 rq_v_q → pmem_d |
| base | 3 | 28,313 | 16,010 | 80.67 | +0.604 | inst_r[35] → ofifo col4 |
| fused1 | 1 | 28,873 | 16,081 | 84.90 | +1.221 | inst_r[39] → sfu lane4 rq_v_q |
| fused1 | 2 | 28,839 | 16,081 | 82.55 | +0.886 | ififo col0 rd_ptr → head_q |
| fused1 | 3 | 28,840 | 16,081 | 83.63 | +1.042 | inst_r[36] → ofifo col1 |
| fused2 | 1 | 28,361 | 16,081 | 84.83 | +1.212 | mode_q → ofifo col0 |
| fused2 | 2 | 28,302 | 16,081 | 85.34 | +1.282 | mode_q → ofifo col3 |
| fused2 | 3 | 28,303 | 16,081 | 82.97 | +0.947 | inst_r[38] → sfu lane6 rq_v_q |

## Per PE (fitter resource-by-entity, plain `corelet`, seed 1)

Seeds 2 and 3 agree within ±9 `mac_array` LEs. The full `.fit.rpt` files are not committed; these numbers come from them.

| Variant | `mac_array` LEs / regs | Sum of 64 `mac_tile` LEs | `mac_tile` r0c0: LEs (own) / regs | its `mac` LEs |
|---|---|---|---|---|
| base | 6,316 / 1,730 | 6,305 | 97 (46) / 28 | 51 |
| fused1 | 6,847 / 1,801 | 6,831 | 96 (45) / 29 | 51 |
| fused2 | 6,310 / 1,801 | 6,294 | 97 (41) / 29 | 56 |

## Define check
- **Map report:** every fused build lists 74 instances with `fused` / `pe_fused` = 1 (or 2): corelet, mac_array, 8 mac_row and 64 mac_tile. The base builds list none.
- **Fitted netlist** (`quartus_sta`, `get_registers *|g_fused.as_q`): 64 registers in fused1 and fused2, 0 in base. `g_outmux` and `g_gate` hold no registers.
- **Registers are +71 over base, not +64:** the 64 `as_q`, plus one more register in the column-7 tile of rows 0–6. That tile goes from 25 to 27 registers, where every other tile goes up by one. The count is the same in fused1 and fused2.

## Reading
- **Median and worst Fmax of 3 seeds:**

  | Variant | Plain median / worst (MHz) | Timed median / worst (MHz) |
  |---|---|---|
  | base | 84.68 / 82.87 | 82.58 / 80.67 |
  | fused1 | 85.68 / 82.99 | 83.63 / 82.55 |
  | fused2 | 85.22 / 85.04 | 84.83 / 82.97 |

- **The Fmax differences are within seed noise.** The base spread is 4.5 MHz. No worst path in any base or fused build ends inside a PE, and the plain build's limit stays mode_q → OFIFO.
- **fused2 costs nothing:** area equals base (PE LEs −11) and power is within the ~2 mW seed spread.
- **fused1 costs about 530 LEs (+1.9%)** for no clock gain.

## Commands
Each build ran in its own directory outside git. The directory held a copy of the project's `.qpf` / `.qsf` / `.sdc` files (and `corelet_timed.v`), with `../rtl` symlinked to the source tree's `hardware/rtl`.

```bash
# extra lines appended to the copied .qsf only (seed 1 = no SEED line):
set_global_assignment -name SEED <2|3>
set_global_assignment -name VERILOG_MACRO "WELSI_PE_FUSED=<1|2>"
export PATH=~/intelFPGA_lite/19.1/quartus/bin:$PATH
quartus_sh --flow compile corelet && quartus_pow corelet          # 80 MHz power
sed -i 's/-period 12.500/-period 13.500/' corelet.sdc             # copied SDC only
quartus_sta corelet && quartus_pow corelet                        # *_74MHz.summary
quartus_sh --flow compile corelet_timed                           # timed project: no power run
```

## 8 cores with SRAMs, FIFOs in block RAM (`ncore_timed`, 2026-12-03)

This is where the fused PE could matter. The no-head build is limited by L0 M9K → PE `psum_q`. The fused PE registers the operands inside the PE, so it may not need the registered head (`WELSI_INFIFO_RAM_HEAD`).

All builds share these settings:
- N = 8 full cores, `psum_bw` = 24, `inst_per_core` = 1.
- R = `WELSI_INFIFO_RAM=1` + `WELSI_OFIFO_RAM=1`; H = `WELSI_INFIFO_RAM_HEAD=1`; F2 = `WELSI_PE_FUSED=2`.
- `--sfu-store-mcp`, 13.170 ns unless stated.
- Every build uses 640 M9K of 720 (3,801,088 memory bits).

Fmax and slack are at Slow 1200mV 100C. Power is total, at the constraint clock. Kind of worst path:
- **SFU** = `inst_q` (SFU op bits) → `sfu` lane `rq_v_q[40]`.
- **RAM → PE** = L0 M9K → PE `psum_q`.

| Folder | Defines | Seed | Period | Status | Slack | Fmax | LEs | Regs | Worst path | Power | Built on |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `n8-allram-fused2-seed1` | R, F2 | 1 | 13.17 | miss | −0.607 | 72.58 | 113,211 | 37,632 | SFU (core7) | 1806.77 mW | zephyrka |
| `n8-allram-fused2-seed1-14p03ns` | R, F2 | 1 | 14.03 | **meets** | +0.893 | 76.12 | 113,141 | 37,632 | SFU (core7) | 1686.54 mW | zephyrka |
| `n8-allram-fused2-seed2` | R, F2 | 2 | 13.17 | **meets** | +0.384 | 78.21 | 113,169 | 37,632 | SFU (core3) | 1812.77 mW | zephyrka |
| `n8-allram-fused2-seed3` | R, F2 | 3 | 13.17 | miss | −0.111 | 75.30 | 113,146 | 37,632 | SFU (core6) | 1812.23 mW | fwork |
| `n8-allram-head-fused2-seed1` | R, H, F2 | 1 | 13.17 | **meets** | +0.042 | 76.17 | 115,822 | 38,656 | SFU | 1841.00 mW | fwork |
| ref `multicore/n8-core-allram-psum24-mcp` | R | 1 | 13.2 | miss | −0.427 | 73.38 | 113,445 | 37,064 | RAM → PE | – | |
| ref same | R | 1 | 13.65 | **meets** | +0.367 | 75.28 | 113,471 | 37,064 | | 1733.76 mW | |
| ref `multicore/n8-core-allram-head-psum24-mcp` | R, H | 1 / 2 / 3 | 13.17 | **meets** ×3 | +0.247 / +0.526 / +0.188 | 77.38 / 79.09 / 77.03 | 115,822 / 115,851 / 115,877 | 38,088 | SFU | 1816.41 / 1833.58 / 1827.14 mW | |

**Reproducibility.** `n8-allram-fused2-seed3` and `n8-allram-head-fused2-seed1` were also built on zephyrka with the same RTL, seed and settings. Their fit, map, sta and pow summaries are identical to fwork's line for line, except the date in the Status line, so only fwork's copies are committed.

**Define check.** Each map report lists `fused` = 2 on all 584 mac_array / mac_row / mac_tile instances and `pe_fused` = 2 on the 8 corelets. Registers are +568 over the same configuration without F2, which is 8 × 71, the per-corelet increase seen above.

**Path groups** (`ncore_timed.groups.txt`, from `quartus_sta -t groups.tcl` in each folder). Worst setup slack per group, at Slow 100C, 13.17 ns:

| Group | seed 1 | seed 2 |
|---|---|---|
| into PE `psum_q` | +1.531 (from mode_ctrl `mode_q`) | +1.754 (from mode_ctrl `mode_q`) |
| into PE `a_q` / `weight_q` | +3.044 | +3.409 |
| from IFIFO RAM | +4.272 | +4.391 |
| into SFU `rq_v_q` | −0.607 | +0.384 |
| worst path not ending in the SFU | +0.777 (sfu `rq_v_q` → pmem write data) | +0.858 (sfu `rq_v_q` → xmem write data) |

fwork measured the worst path into a `mac_tile` as +1.753 ns (seed 3) and +1.818 ns (head + F2, seed 1).

**Exception checks** (`ncore_timed.mcpcheck.*`, from `quartus_sta -t ../../multicore/n8-core-allram-mcp/mcpcheck.tcl`, Slow 100C model only):
- Both multicycles are Complete (not overridden).
- store → store keeps a one-period setup relationship (13.17 ns); store → other registers gets two (26.34 ns).
- Hold is positive.

**Reading.**
- **Fused PE without head vs head without fused PE.** The FIFO-RAM → PE paths have at least +1.5 ns of slack, and the build is about 2,600 LEs smaller. But it meets 13.17 ns on only 1 of 3 seeds: the worst seed is −0.607 ns (72.58 MHz), against +0.188 ns (77.03 MHz) for the head build. Every miss is on the SFU op → `rq_v_q` path.
- **Head + fused PE (B)** meets on seed 1 with less slack (+0.042) than the head-only seed 1 (+0.247), for the same LEs. It does not beat either.

**Commands** (from `hardware/fpga` of `pe-fused` @ 911f683, each build in its own directory outside git):
```bash
./ncore_timed_build.sh 8 BUILD_DIR --define WELSI_INFIFO_RAM=1 --define WELSI_OFIFO_RAM=1 --define WELSI_PE_FUSED=2 \
    [--define WELSI_INFIFO_RAM_HEAD=1] --param psum_bw=24 --period 13.170 --sfu-store-mcp --seed <1|2|3>
cd BUILD_DIR && quartus_sta -t <path>/reports/multicore/n8-core-allram-mcp/mcpcheck.tcl ncore_timed ncore_timed.mcpcheck.txt
quartus_sta -t <path>/reports/pe-fused/groups.tcl    # writes GROUP lines to stdout
```
