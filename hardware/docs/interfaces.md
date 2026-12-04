# Interface contract

This document defines the hardware interfaces, numeric formats, memory maps, and cycle-level timing. The stubs in `rtl/` implement the same port lists; `make compile` checks that they fit together.

## 1. Design invariants

1. **`tb/core_tb.v` keeps the course template.** `core` keeps the exact ports the course testbench instantiates, and the template's 34-bit word (bits 0 to 33), stages and verification loop stay as given. The completed testbench adds the stage checks and instantiates `core` with `inst_bw` = 43 so Part 1 Step 3's stage 6 can select ACC_RAW. Every bit above 33 is 0 except `sfu_op`, which is ACC_RELU (the template behaviour) outside stage 6.
2. **The control word is the instruction set.** Every block reads its own bits of `inst` directly. There is no decoder, sequencer, command queue or descriptor format in hardware.
3. **The testbench is the controller.** The compiler emits one control word per clock, and a testbench plays it. Schedules are static, so there is no valid/ready handshake and no stalling. A FIFO that fills, or a mode change while data is in flight, is a bug in the program; the `o_full` flags and `mode_err` exist so testbenches can catch it.
4. **Template defaults mean template behaviour.** Every extension is reached through a parameter or a control bit whose default (0) gives the plain weight-stationary core. A 34-bit program is therefore a valid program for the full design.
5. **Course module names and port conventions are kept.** `mac`, `mac_tile`, `mac_row`, `mac_array`, `l0`, `ofifo`, `fifo_depth64`, the SRAM models. Extensions are extra ports marked `[ext]`, appended after the template ports.
6. **Verilog-2001, one clock, synchronous active-high reset**, as in the course files.

## 2. Core boundary

```verilog
core #(.bw(4), .col(8), .row(8)) core_instance (
    .clk, .reset,
    .inst(inst_q),          // [33:0] in core_tb.v
    .D_xmem(D_xmem_q),      // [31:0]  external load bus
    .ofifo_valid,           // a full result vector is waiting in the OFIFO
    .sfp_out);              // [127:0] SFU output, 8 lanes of psum_bw
```

| Parameter | Default | Other value | Effect |
|---|---|---|---|
| `inst_bw` | 34 | 43 (`` `INST_EXT_BW ``) | Width of the `inst` port. Narrower words are zero-extended inside `core`. |
| `psum_bw` | 16 | 24 | Partial-sum width everywhere. 16 uses the course 128-bit SRAM; 24 uses `sram_w2048`. |

`corelet` adds the SRAM-facing ports (`xmem_q`, `pmem_q`, `xmem_d`, `pmem_d`) and `mode_err`. It always takes the full 43-bit word.

## 3. Control word

Bits 0 to 33 are the course layout. Bits 34 to 42 are ours.

| Bits | Name | Read by | Meaning |
|---|---|---|---|
| 0 | `load` | array | WS kernel loading into PE weight registers |
| 1 | `execute` | array | MAC execute |
| 2 | `l0_wr` | L0 | push the xmem read word into L0 |
| 3 | `l0_rd` | L0 | pop L0 into the array west edge |
| 4 | `ififo_rd` | IFIFO | pop IFIFO into the array north edge (OS) |
| 5 | `ififo_wr` | IFIFO | push the xmem read word into IFIFO (OS) |
| 6 | `ofifo_rd` | OFIFO | pop one result vector toward pmem |
| 17:7 | `A_xmem` | xmem | address |
| 18 | `WEN_xmem` | xmem | 0 = write |
| 19 | `CEN_xmem` | xmem | 0 = enabled |
| 30:20 | `A_pmem` | pmem | address |
| 31 | `WEN_pmem` | pmem | 0 = write |
| 32 | `CEN_pmem` | pmem | 0 = enabled |
| 33 | `acc` | SFU | accumulate |
| 34 | `mode` | mode_ctrl | 0 = WS, 1 = OS (request; applied only when idle) |
| 35 | `os_drain` | array | shift OS accumulators south into the OFIFO |
| 36 | `act_signed` | array | 0 = unsigned activation codes, 1 = signed codes for the first VGG layer or video deltas |
| 39:37 | `sfu_op` | SFU | 0 ACC_RELU, 1 ACC_RAW, 2 REQUANT, 3 MAXPOOL, 4 ACC_SHL4 (Part 2) |
| 40 | `x_src` | corelet | xmem write data: 0 = `D_xmem`, 1 = SFU `code_out` |
| 41 | `sfu_param_wr` | SFU | shift the `D_xmem` word into the SFU constants |
| 42 | `l0_tr` | L0 | transposed write: one xmem word into one row |

`mac_array`, `mac_row`, and `mac_tile` pass `act_signed` to the appended `[ext]` input on `mac`. It controls activation sign extension. Weights are always signed. Hold this bit stable from the first execute issue through the last result capture by OFIFO. Both 8-bit reference-frame nibbles use unsigned mode, and clipped 4-bit video deltas use signed mode.

## 4. Blocks and connections

```text
                     D_xmem (external load bus)
                        |
              +---------v---------+        xmem_q
   xmem_d <---+ x_src mux         |   +------------------+-----------------+
              +---------^---------+   |                  |                 |
                        |          +--v--+           +---v---+             |
                 sfu_code          | L0  |           | IFIFO |             |
                        |          +--+--+           +---+---+             |
                        |             | west             | north           |
                        |          +--v-------------------v--+             |
                        |          |      mac_array 8x8      |<- mode      |
                        |          +------------+------------+             |
                        |                       | south: out_s, valid      |
                        |                    +--v---+                      |
                        |                    | OFIFO|                      |
                        |                    +--+---+                      |
                        |                       +----> pmem_d              |
                   +----+-----------------+                                |
   sfp_out <-------+        SFU           |<--- pmem_q                     |
                   |                      |<--- xmem_q (max-pool) ---------+
                   +----------------------+<--- D_xmem (constants)
```

| Signal | Width | From | To | Contract |
|---|---|---|---|---|
| `l0_out` | `row*bw` | L0 | array | Lane r feeds array row r. Row r is delayed r cycles relative to row 0. |
| `ififo_out` | `col*bw` | IFIFO | array | Lane c feeds column c, delayed c cycles. Reads 0 when the FIFO has never been written. |
| `array_in_n` | `col*psum_bw` | corelet | array | IFIFO lane c in the low `bw` bits of psum lane c, upper bits 0. |
| `array_out_s`, `array_valid` | `col*psum_bw`, `col` | array | OFIFO | `valid[c]` marks lane c as a result this cycle. WS: staggered by column. OS: all lanes during drain. |
| `ofifo_out` | `col*psum_bw` | OFIFO | `pmem_d` | One whole result vector per `ofifo_rd`. |
| `ofifo_valid` | 1 | OFIFO | core port | Every column holds at least one entry. |
| `sfp_out` | `col*psum_bw` | SFU | core port, `pmem_d` | See section 7. |
| `sfu_code` | `col*bw` | SFU | `xmem_d` | 4-bit result of REQUANT or MAXPOOL. |
| `*_empty` | 1 each | FIFOs | mode guard | All lanes of that FIFO empty. |
| `mode` | 1 | mode_ctrl | array | Registered, changes only while idle. |

**Lane convention, everywhere:** lane i occupies bits `[w*(i+1)-1 : w*i]`. Lane 0 is the least significant.

## 5. Weight-stationary sequence (the course flow)

Array row r = input channel r. Array column c = output channel c. One pass handles one kernel position `kij`.

| Stage | Control bits | What must happen |
|---|---|---|
| 1. Load xmem | xmem write | Activations at address 0 upward (one word per padded pixel, lane r = channel r). The 8 weight words of this `kij` at 0x400 upward. |
| 3a. Weights to L0 | xmem read, `l0_wr` | Eight words. Word t holds the weights of output channel t (lane r = input channel r). |
| 2. Kernel load | `l0_rd`, `load` | Send words in ascending output-channel order. Each PE consumes its first load token and forwards subsequent ones east, so word t lands in column t. |
| 3b. Activations to L0 | xmem read, `l0_wr` | One word per padded pixel. |
| 4. Execute | `l0_rd`, `execute` | `out_s[c] = sum over r of act[r] * w[r][c]` for each pixel, pushed into the OFIFO as each column's `valid` rises. |
| 5. Psum store | `ofifo_rd`, pmem write | One vector per pixel into pmem. |
| 6. Accumulate, store back | pmem read, `acc` with `sfu_op` = ACC_RAW, then a pmem write | Nine pmem words per output pixel; the sum is written to pmem (§13.3). |
| 7. ReLU, store back | reset, one pmem read of the stored sum with `acc` and `sfu_op` = ACC_RELU, then a pmem write | `sfp_out = ReLU(sum)` is written to pmem (§13.3). |

Part 1 Step 3 lists accumulation and ReLU as two stages, each storing back to psum SRAM, so stage 6 stores the raw sum and stage 7 stores its ReLU. Both use existing SFU operations.

The course testbench resets the core between kernel positions. Reset clears PE weights, FIFOs and SFU accumulators, and never touches SRAM contents.

**Optional: weight re-arm (`weight_rearm`, default 0).** In the course `mac_tile` a PE takes only the first load token after a reset (or a mode change) and forwards the rest, so new weights need a reset, and the reset needs the previous pass's last result captured and stored first (a 16-cycle array tail per kernel position). With the parameter `weight_rearm` = 1 (`mac_tile` → `mac_row` → `mac_array` → `corelet` → `core` → `multicore_top`, default 0 at every level, so the default design is the course one), an execute token passing a PE re-arms its weight register: the next load tokens, which in every row follow all execute tokens of the previous pass, load the next kernel position's weights with no reset, and the previous results stay in the OFIFO in order until they are stored. `assemble_prog.py --static --rearm` drops each mid-program RESET whose next array command is a PRELOAD_W and marks the program `#! rearm`; `core_prog_tb` built with `-DWEIGHT_REARM=0` (the default) refuses such a program, and played anyway (`+ignore_rearm`) it fails its output checks (`make limits`). `act_signed` keeps its own rule (§15.1): without a reset between kernel positions a sign change still needs the E + 17 gap.

**Optional: fused PE datapath (`fused`, default 0).** In the default PE an OS execute multiplies the incoming `in_w` and `in_n` (a mux in front of the multiplier) and accumulates in the same cycle. With `fused` = 1 or 2 (`mac_tile` → `mac_row` → `mac_array` → `corelet.pe_fused`; `` `define WELSI_PE_FUSED=<1|2> ``, `make … PE_FUSED=<1|2>`) both modes multiply the registered `a_q * weight_q`: an OS execute registers its operands and its `act_signed` (`as_q`), and the product is added one cycle later, gated by the execute token `inst_q[1]`. With the pending product `P = inst_q[1] ? a_q * weight_q : 0`, the invariant is `psum_q(fused = 0) = psum_q(fused) + P` in every cycle, and a drain sends `psum_q + P` south (a drain may start the cycle after the last execute). Variant 1 selects `mac_out` for the drain output while a product is pending; variant 2 gates the weight operand to 0 in OS unless a product is pending, so `mac_out = psum_q + P` serves both the accumulate and the drain. WS is the default logic. Every port is cycle-identical to `fused` = 0 provided `mode` changes only while no execute token is in a PE (the existing rule: change mode only when idle); resets, drains (also with an execute), `act_signed` changes and token orders are otherwise free. `tb/unit/pe_fused_eq_tb.v` (`make units`) checks this on random stimulus for psum_bw 16 and 24 and `weight_rearm` 0 and 1, and every `make` target accepts `PE_FUSED`.

At the rising edge `E` that samples a load or execute token at `mac_array.inst_w`, the array registers the token. Row `r` samples the west operand at `E + r + 1`. Column `c` has a WS result valid just after `E + row + c`, and OFIFO captures it at `E + row + c + 1`. On the 8×8 mesh, the final column is valid 15 clocks after the last execute issue and OFIFO captures it on clock 16.

**Cost of one kernel load (measured, `make limits`).** The RTL needs 8 xmem reads per kernel position; the 8 `l0_rd` + `load` tokens ride one cycle behind them (a token may be issued in the cycle its L0 entry is written), and the first execute may follow the last load token directly, because tokens stay in order in every row. What the RTL does impose is the reset before the load (a PE takes a new weight only after a reset clears `weight_loaded`): the previous pass's last vector must be captured (execute + 16) and stored before it, so each weight change costs the 16-cycle array tail. The sequential static schedule (`assemble_prog.py --static --placement seq`) spent 35 lines per pass on the weight load (a quiet word, 9 fill words, 8 load words, a 17-word quiet wait); the tight placement (§10.1) spends the 8 reads.

## 6. Output-stationary sequence

Array row m = output position. Array column n = output channel. PE(m,n) keeps the running sum for output (m,n). One tile is up to 8 positions by 8 channels and runs the whole reduction (K = input channels x 9) before draining.

| Step | Control bits | What must happen |
|---|---|---|
| Mode | `mode` = 1 | Requested while idle; `mode_ctrl` applies it. |
| Clear | reset, mode transition, or completed drain | A reset or mode transition clears PE state. A full drain shifts zeros in for the next OS tile. |
| Weights to IFIFO | xmem read, `ififo_wr` | One word per reduction index k. Lane n = weight of output channel n. The compiler stores weights in this order for OS layers. |
| Activations to L0 | xmem read, `l0_wr`, optionally `l0_tr` | Row m must receive `A[m, k]` for k in order. Plain write: the word already holds 8 positions for one k (host-packed). Transposed write: one pixel's 8 channels go into one row as 8 entries. |
| Execute | `l0_rd`, `ififo_rd`, `execute` | PE(m,n) adds `A[m,k] * W[k,n]`. Activations move east, weights move south. |
| More chunks | repeat the three steps above | Needed when K > 64 (FIFO depth). PE sums are held between chunks. No reset. |
| Drain | `os_drain` for 8 cycles | One row of sums per cycle leaves the south edge into the OFIFO, bottom row first. All columns are valid together. |
| Psum store, SFU | as in WS | The sums are already complete, so the SFU accumulates a single word per output. |

xmem has one port, so filling L0 and the IFIFO cannot overlap. That cost is real and belongs in the compiler's cycle model.

For an OS execute issued at edge `E`, the north operand for column `c` is sampled at `E + c + 1`, and PE `(r,c)` accumulates at `E + r + c + 1`. Start drain after the last MAC edge at `E + row + col − 1`. The mode guard must cover pending instructions, incomplete OS tiles across refill pauses, and outstanding drain results in OFIFO. The first `os_drain` word may therefore be the one at `E + row + col` (`E + 16` on the 8×8 mesh; one cycle earlier loses PE (7,7)'s last MAC, `make limits`), and the next tile's first execute may share the last of the 8 drain words: it reaches PE (0,0) after the drain has shifted zeros into every row. The sequential static schedule waited for corelet `quiet` (`E + 17`) and drained from `E + 18`.

## 7. SFU

`acc` and the pmem (or xmem) read data line up as in the course testbench: the word addressed in cycle t is on the SRAM output in cycle t+1, and `acc` is high in cycle t+1.

| `sfu_op` | While `acc` = 1 | Result |
|---|---|---|
| 0 ACC_RELU | lane sum += `p_q` lane (signed) | `sfp_out` = ReLU(sum), valid in the first cycle after the last accumulate |
| 1 ACC_RAW | same | `sfp_out` = sum |
| 2 REQUANT | same | `code_out` lane = `clamp(round_half_even((M_c*sum + B_c) >> S), 0, 15)`, valid in the **second** cycle after the last accumulate (see below) |
| 3 MAXPOOL | lane max = max(lane max, `x_q` lane), unsigned 4-bit | `code_out` lane = max |
| 4 ACC_SHL4 (Part 2) | lane sum += (`p_q` lane << 4), signed | `sfp_out` = sum, as ACC_RAW |
| 5 REQUANT_MAXPOOL | set per read inside a REQUANT window: an accumulate under op 5 starts the next pixel (`best` = max(`best`, sum), sum = the `p_q` lane), a cycle under op 5 without `acc` folds the last pixel (`best` = max(`best`, sum)); `best` is signed and reset to the most negative value | `code_out` = REQUANT(`best`), valid in the **third** cycle after the last accumulate (fold, then the REQUANT pipeline). Requantize + 2×2 max-pool in one window; it equals the max of the four codes only when every `M_c` ≥ 0 (the compiler checks, `software/compiler/README.md`) |

`sfu_op` may change between accumulate cycles without clearing the sums; only reset clears them. Part 2 relies on this to add the high-nibble passes shifted and the low-nibble passes unshifted into one Y0 (§15).

For REQUANT, REQUANT_MAXPOOL and MAXPOOL, `sfp_out` carries the same code zero-extended in each lane. The program leaves the documented number of cycles between the last accumulate and the xmem write. Latencies, counted from the last accumulate: MAXPOOL: `code_out` is valid in the first cycle after it, as `sfp_out` is for ACC_RELU, ACC_RAW and ACC_SHL4, and holds until reset, so reset between windows. **REQUANT: valid in the second cycle after it.** Each lane registers `M_c*sum + B_c` before the shift, round and clamp, so the multiplier sits in a clocked path rather than in front of the SRAM write data (the earlier combinational path measured about 25 ns at the slow corner, about 40 MHz). In the first cycle after the last accumulate `code_out` still shows the code of the previous sum. So the x_src = 1 xmem write (or a pmem write of `sfp_out`) goes in the second word after the last `acc`, with `sfu_op` still REQUANT; one idle word sits between them. Finish loading the constants before the first accumulate of the tile.

**REQUANT constants.** The bit-exact reference is `software/qvgg/requant.py` (`requant_code`); `hardware/tb/unit/sfu_requant_vectors.txt` holds test vectors from it (`acc mult bias shift expected`, decimal).

| Item | Value | Evidence (`software/final/requant_sweep.txt`, 10,000 test images) |
|---|---|---|
| `M_c` | 16 bits, signed | Test accuracy 95.68% against 95.71% for the float model; 99.36% of predictions identical; worst layer, in isolation, 0.069% of codes differ (all near rounding ties). 8 to 20 bits all land within ±0.1% |
| `B_c` | 32 bits, signed | Largest \|B_c\| at 16-bit `M_c` is 105,851,923 (28 bits) |
| `S` | 6 bits, one per 8-channel tile (as in `sfu_params.v`) | The model uses shifts 10 to 24. A per-channel `S` (+42 bits per tile) cuts the worst-layer mismatch to 0.009% but does not change accuracy (95.69%) |
| Internal width | max(`psum_bw` + 16, 32) + 1 bits before the shift (41 at `psum_bw` = 24); no truncation | — |

The compiler computes `M_c = round(m_c·2^S)`, `B_c = round(b_c·2^S)` from the float scales and batch norm (`requant.py` header), with S the largest shift for which every constant of the tile fits. Channels that only ever produce 0 or 15 (one first-layer channel has m_c ≈ 133) get their `m_c` reduced to the smallest value that gives identical codes, so they do not force a small tile shift. Max-pool on the codes is exact, because the code is non-decreasing in the real value.

**Loading the constants (`sfu_params.v`).** Each word with `sfu_param_wr` = 1 shifts the 32-bit `D_xmem` word in. A tile is 13 words, sent in order 0 to 12. Laid end to end with word 0 in the least significant bits, they hold:

| Word | Bits | Contents |
|---|---|---|
| 0 to 3 | `[15:0]`, `[31:16]` | `M_c` for channels 2w and 2w+1 (word w), signed |
| 4 to 11 | `[31:0]` | `B_c` for channel w − 4, signed |
| 12 | `[5:0]` | S; bits `[31:6]` are 0 |

Send exactly 13 words per tile: the store is a shift register, so a 14th word pushes word 0 out. Reset does not clear the constants, so a tile survives the resets between output pixels; reload only when the output-channel tile changes. `sfu_param_wr` touches nothing else, so it can share a word with any other control except an xmem write that needs `D_xmem` for data.

**Constants stable around a requant result (timing contract).** The constants in `sfu_params` `store` (M_c, B_c, S) reach two registers that matter: `rq_v_q` (M_c·sum + B_c, captured at every edge) and, through the shift, round and clamp, whatever captures the code. For a REQUANT or REQUANT_MAXPOOL code consumed in cycle W (a word with that `sfu_op` and an `x_src` xmem write, a pmem write of `sfp_out`, or a check of `sfp_out`), no `sfu_param_wr` may occur in cycle W − 2 or W − 1. Then `rq_v_q` at the edge ending W − 1 and the code at the edge ending W see constants that have been stable for two edges. Because programs keep this rule, the SDC may declare the paths from `store` to every other register (not `store` → `store`) a 2-cycle multicycle path, `set_multicycle_path -setup 2` / `-hold 1`; the lines are in `hardware/fpga/sfu_store_mcp.sdc` (not part of the plain build's `corelet.sdc`). The schedules keep it with margin. The constants of a tile are loaded before its windows, the window's reset follows the last constant word, and the next tile's constants come only after the previous result is used. That gives last acc A ≥ P + 2 with the tight placement and A ≥ P + 3 with the sequential and WAIT-bit programs (P = the last constant word), and W ≥ A + 2 (REQUANT) or A + 3 (REQUANT_MAXPOOL). `core_prog_tb` enforces it with a monitor (under `+static`, or `+phys` for WAIT-bit programs). Breaking it does not change the simulated data, so only that monitor can catch it; `make limits` (`param_hold`) moves the last constant word to W − 2 and expects the monitor alone to fail. Offline, without the RTL: `tools/check_sfu_params.py <program.txt | run dir> [...]` applies the same rule to static programs. It exits 1 with the first offending cycle, 2 for a program with WAIT bits, and prints the consumptions checked and the minimum gap W − P. Programs placed as arrays use `check_arrays(words, flags)` or `check_columns(...)` from the same module, vectorised with numpy (20 M cycles in under a second). The SDC exception itself is `hardware/fpga/sfu_store_mcp.sdc`, not referenced by the plain build's `corelet.sdc`.

## 8. Memories and capacities

| Resource | Size | Limit it puts on a program |
|---|---|---|
| xmem | 2048 words x 32 bits, one port | 0x000 to 0x3FF activations, 0x400 to 0x7FF weights. |
| pmem | 2048 words x `col*psum_bw` bits, one port | A cycle is one read or one write. |
| L0, IFIFO | 64 entries per lane | At most 64 steps per fill. |
| OFIFO | 64 vectors | A WS execute burst of more than 64 pixels needs interleaved reads. |

The first VGG layer has 34 x 34 = 1156 padded pixels, more than the activation region holds, so the compiler tiles it spatially.

## 9. Numbers

Taken from the trained model (`software/qvgg/quant.py`, `models.py`), not from the original plan.

| Item | Contract |
|---|---|
| Activations | Unsigned codes 0 to 15 by default. The first layer's input and clipped video deltas use signed codes -8 to 7 (`act_signed`). |
| Weights | Signed two's complement, -8 to 7. |
| Zero points | 0 everywhere. No zero-point correction anywhere in hardware. |
| Bias | Convolutions have none. The classifier bias is folded into `B_c` or applied by the host on the raw logits. |
| Partial sums | Signed. One WS pass is at most 8 x 15 x 8 = 960. The squeezed layer total is at most 8640, so 16 bits. A full layer is at most 4608 x 15 x 8 = 552,960, so 21 bits; use `psum_bw` = 24. |
| Part 2 sums | A nibble pass is at most 960 and a delta pass (codes -8 to 7) at most 512. Y0 = 16 x high + low is at most 72 x 255 x 8 = 146,880 and Yi at most 151,488: 19 signed bits, so Part 2 runs at `psum_bw` = 24. |
| Batch norm | Folded into the SFU constants `M_c`, `B_c`. Never into the weights. |
| Rounding | Round half to even, matching `torch.round`. |
| Max-pool | On 4-bit codes after requantization. 2 x 2, stride 2, no padding. |

## 10. Program files

Defined in the headers of `tb/core_prog_tb.v` and `tb/multicore_tb.v`. One line per clock: flags (2 hex digits), control word(s), bus word. `expect.txt` holds one expected value per check that needs one, in order. Bits 0 and 1 are unchanged from the original format, so a program that uses only them plays as before.

| Bit | Name | Meaning | Needs an `expect.txt` line |
|---|---|---|---|
| 0 | RESET | drive reset during this cycle | no |
| 1 | CHECK_SFP | compare `sfp_out` | yes |
| 2 | WAIT_QUIET | **test-only.** Before this line, play idle words until L0 and IFIFO are empty and nothing is in flight in the array | no |
| 3 | WAIT_OFIFO | **test-only.** Before this line, play idle words until `ofifo_valid` shows a vector not already popped | no |
| 4 | CHECK_MODE_ERR | compare `mode_err` with 0 or 1 | yes |
| 5 | CHECK_PMEM | compare the pmem word at this line's `A_pmem` | yes |
| 6 | CHECK_XMEM | compare the xmem word at this line's `A_xmem` | yes |
| 7 | CHECK_XSRC | on an `x_src` = 1 xmem write: the word written must equal the SFU `code_out` of this cycle (checked at the next line) | no |

The WAIT bits are conveniences for hand-written and regression programs, so they need not hard-code other parts' latencies. **Programs emitted by the compiler use the static schedule: no WAIT bits, so the cycle count equals the line count.** Its placement is §10.1. The player also checks that the OFIFO is empty at every word that changes the mode bit, and fails the run if `mode_err` rises without a CHECK_MODE_ERR line expecting it. `tools/assemble_prog.py` produces these files from a command file (CONFIG, LOAD, PRELOAD_W, CLEAR_OS_ACC, GEMM_TILE, DRAIN_OS, STORE_PSUM, SFU, STORE, END). Its header documents the commands.

### 10.1 Static placement

`tools/assemble_prog.py --static` places each command's operations with `tools/static_sched.py` (the default, "tight"): every operation at the earliest cycle the RTL allows, one in-order cursor per resource (xmem port, pmem port, array tokens, OFIFO reads), so commands overlap. The data words, the expected values and the order of everything a command does are those of the sequential schedule (`--placement seq`, each command after the previous one with the WAIT-bit program's idle words), which stays available. The rules:

| Rule | Limit | Proven by |
|---|---|---|
| FIFO entry | an xmem read at `t` is written into L0 / IFIFO at `t + 1`; the token that pops it may be issued at `t + 1` | `make limits` (fill) |
| WS result | complete in the OFIFO after edge `e + 16` (§5); `ofifo_rd` may be issued in cycle `e + 16`, the pmem write follows at `e + 17`; `ofifo_rd` may be issued every cycle (§13.2) | `make limits` (ofrd) |
| OS drain | first `os_drain` at `E + 16`, next tile's first execute in the last drain word (§6) | `make limits` (drain, after_drain) |
| Reset | after every capture (`e + 17`), every store write at or before it (it may share the reset word), every SFU result used at or before it; FIFO writes and tokens after it | `make limits` (reset) |
| SFU window | its reset is global, so it waits for the array; pmem reads at `a_i`, acc at `a_i + 1`; the result word may also hold the check, the write-back and the next window's reset; the next window's first read may sit in this window's last acc cycle | `make limits` (sfu_reset) |
| OS mode after a reset | a reset returns `mode_ctrl` to WS. While the program is in OS (mode bit 1), the word after every reset (an SFU window's included) carries no load / execute / os_drain / acc, so `busy` = 0 and the OS request re-applies with `mode_err` = 0; OS executes and accs from `R + 2` | `make limits` (os_reapply: one cycle earlier gives `mode_err`) |
| `act_signed` | unchanged: the new bit from the word at last old execute + 17 (§15.1); the first execute under it from that word − 2 | `make limits` (sign_exec) for the second part; the 17 is kept as documented (a test one cycle earlier is not sensitive) |
| Mode change (`CONFIG mode=`) | unchanged: a word where corelet `quiet` holds (marked `#! quiet` and checked by `+static`), the word with the new bit, 2 idle words, nothing of the next command earlier | kept as documented, not tightened |
| SFU constants | the last `sfu_param_wr` before a requant result at least 3 cycles before the cycle that consumes it (§7); the placement keeps 4 or more (constants before the window's reset) | `make limits` (param_hold, monitor only: a timing rule, the data does not change) |
| Capacity | a FIFO write after the row-7 / column-7 pop of the entry 64 places back; a WS execute after the pop of the OFIFO vector 64 places back | the `+static` monitors |
| Checks | `PSUM_CHECK` / `XMEM_CHECK` / the write-back's `CHECK_PMEM` use only an address field, so they go into an idle cycle of that port (or onto the next write of the same address, which they read before the edge) | — |

Programs with an `EXPECT_MODE_ERR 1` line (tests of the mode guard) and `--bubbles` runs keep the sequential placement. `make limits` assembles a program for each limit with that limit one cycle tighter (`--slack NAME=-1`) and requires the RTL run to fail, and the normal run to pass.

Bits 0 to 7 have the assignments above, flags occupy two hex digits, and a check on line n sees the state after the rising edge that ended cycle n−1. Compiler-emitted programs set no WAIT bits. `tb/multicore_tb.v` accepts bits 0 and 1 only and rejects any other bit, so two-core programs check results with CHECK_SFP; extend its parser first if a two-core run needs CHECK_PMEM.

## 11. Two cores

`multicore_top` holds `ncore` cores, each with its own control word, on a single shared 32-bit bus. One word per cycle is the total memory bandwidth for every 1-core versus 2-core comparison. `bus_sel` = 0 puts the external word on the bus; `bus_sel` = 1+i puts core i's output codes on it. Any core whose control word writes xmem in that cycle latches the word. See also §16 (`ncore_top`).

## 12. Configuration summary

- OFIFO uses the course template's registered read enable: a vector pops one edge after `ofifo_rd`, and the pmem write follows by one cycle (§§13.1–13.2).
- Requantization uses 16-bit `M_c`, 32-bit `B_c`, 6-bit `S`, one shift per tile, and the 13-word constant order. REQUANT latency is two cycles (§7).
- A transposed L0 write occupies a 9-cycle slot: xmem read, `l0_wr` + `l0_tr`, then eight cycles pushing the lanes. An IFIFO weight word can be loaded in the free cycles.
- Program flags are defined in §10, the baseline pmem map in §13.3, and the differential-video configuration in §15.

## 13. Core integration

`corelet`, `tb/core_tb.v`, and `tb/core_prog_tb.v` use the following behavior. Simulation stand-ins in `sim/stubs/` implement the same assumptions (`make ... STUBS=all`). The real RTL is selected with `STUBS=none`.

### 13.1 Ports and flags

| Block | Ports | Behavior |
|---|---|---|
| `l0` | `wr`, `rd`, `in`, `out`, `o_empty` | Course template version 2: `rd_en` is registered, so row 0 pops one edge after `rd` is seen and row r pops r edges later. `out` is the head of each row, `q[rd_ptr]`. It comes from a register (`fifo_depth64` with `reg_head` and `reg_flags`), but its value in every cycle is the same as the template's combinational read, so the timing seen by the program is unchanged. `o_empty` = every row empty. |
| `ififo` | `wr`, `rd`, `in`, `out`, `o_empty` | Column twin of L0: registered, staggered `rd_en`, and the same registered head and flags. |
| `ofifo` | `wr[col]`, `rd`, `out`, `o_valid`, `o_empty` | Course template: `rd_en` is registered, so a vector pops one edge **after** the cycle that carries `ofifo_rd`. `out` is the combinational head. `o_valid` = every column holds an entry. |
| `sfu` | `acc`, `sfu_op`, `p_q`, `sfp_out`, `code_out`, `reset` | §7. Reset clears the lane accumulators. For ACC_RELU, ACC_RAW, ACC_SHL4 and MAXPOOL, `sfp_out` is combinational from the accumulator, so it is valid in the cycle after the last `acc`. For REQUANT it is valid one cycle later (latency 2: one pipeline register per lane). |
| `mac_array` | §5 and §6 timing | Last WS result reaches the OFIFO 16 clocks after the last execute; a mode change clears every PE. |

### 13.2 Psum store and SFU write-back (pmem write data)

- `pmem_d` = `ofifo_out` in the cycle **after** a cycle with `ofifo_rd` = 1, else `sfp_out`. `corelet` registers `ofifo_rd` for this select, so no control bit is added.
- Psum store: the word in cycle n carries `ofifo_rd`; the word in cycle n+1 carries the pmem write (`CEN_pmem` = 0, `WEN_pmem` = 0). This is the same one-cycle lag as an xmem read → `l0_wr`. The OFIFO pops one vector per cycle, so `ofifo_rd` may be issued every cycle (the word in cycle n+1 then carries the next `ofifo_rd` and this vector's pmem write), and already in the cycle whose edge captures the vector's last column. A controller that polls `ofifo_valid` issues the next `ofifo_rd` only once `ofifo_valid` reflects the previous pop: 2 cycles apart in `core_prog_tb`'s WAIT_OFIFO (controls applied directly), 3 apart in `core_tb` (controls registered once more). That spacing is a handshake convention of those players, not an RTL limit; the static schedule (§10.1) does not use it, and `core_prog_tb +static` checks the pop itself (no pop of an incomplete vector).
- SFU write-back (Part 1 Step 3, stages 6 and 7): a pmem write in a cycle with no pending OFIFO read stores `sfp_out`. The course template never does this; `core_tb.v` adds both store-backs after the template's own comparisons (§5): stage 6 stores the raw sum (ACC_RAW) at `0x610 + onij`, stage 7 reads it back once under ACC_RELU and stores the result at `0x600 + onij`.

### 13.3 pmem address map and vector files

| Region | Addresses | Contents |
|---|---|---|
| Pass psums | `kij*36 + nij`, 0 to 323 | Raw OFIFO vector of padded pixel `nij` for kernel position `kij` |
| SFU write-back, stage 7 | `0x600 + onij`, 1536 to 1551 | ReLU result of output pixel `onij` |
| Accumulated sum, stage 6 | `0x610 + onij`, 1552 to 1567 | Raw sum of output pixel `onij` before ReLU. Stage 6 writes it; stage 7 reads it back under ACC_RELU and writes the result at `0x600 + onij` (Part 1 Step 3 needs both store-backs) |

Programs for other layers get their own map from the compiler. The Part 2 program (§15.2) is a separate run with its own map: its pass psums (0 to 1619) cover 0x600 to 0x61F, which it does not use.

| File (in `vectors/`) | Lines | Format |
|---|---|---|
| `acc_address.txt` | 3 headers + 16 x 9 | 11-bit binary pmem address. For output (y, x): the nine `kij*36 + (y+kh)*6 + (x+kw)`, `kij = kh*3 + kw` |
| `psum_kij0..8.txt` | 3 headers + 36 | 128-bit binary expected pass psums, lane 7 first (checked after OFIFO READ in each pass) |
| `writeback.txt` | 3 headers + 16 | `<11-bit address> <128-bit value>` expected stage 7 contents (ReLU result at `0x600 + onij`) |
| `accsum.txt` | 3 headers + 16 | `<11-bit address> <128-bit value>` expected stage 6 contents (raw sum at `0x610 + onij`, before ReLU) |

`tools/gen_vectors.py` writes these alongside the template's files.

### 13.5 Channel-tiled layer (alpha 3, `vectors_c16/`)

The 16 in / 16 out version of the squeezed layer (`model_export_c16/`) runs as 2 input tiles × 2 output tiles of 8×8 channels in `tb/core_tiled_tb.v` (`make core-tiled`, `psum_bw` = 16). Its map is separate from §13.3 and leaves the 8-channel files alone:

| Memory | Address | Contents |
|---|---|---|
| xmem | `36·i + nij` (0 to 71) | Activation tile i (input channels 8i..8i+7) |
| xmem | `0x400`..`0x407` | The 8 weight words of the current pass, rewritten every pass |
| pmem | `((2o + i)·9 + kij)·36 + nij` (0 to 1295, no reuse) | Pass psums of output tile o, input tile i, kernel position kij |
| pmem | `0x600 + 16o + onij` | Stage 7 ReLU write-back |
| pmem | `0x620 + 16o + onij` | Stage 6 raw sum (18 pass words per output) |

File names follow the course template's `itile`/`otile` pattern (`activation_tile{i}`, `weight_itile{i}_otile{o}_kij{k}`, `psum_itile{i}_otile{o}_kij{k}`, `acc_address_otile{o}`, `out_otile{o}`, `raw_otile{o}`, `accsum_otile{o}`, `writeback_otile{o}`); formats are in `vectors_c16/README.md`. The compiled programs (`compiled/examples/c16_*.cmd`) use the compiler's own maps.

### 13.4 Mode guard and busy

`corelet` builds `busy` from its own state and the FIFO flags:

| Term | Covers |
|---|---|
| any of L0, IFIFO, OFIFO not empty | queued operands, unstored results |
| `inflight` != 0: reloaded to `row + col` by load, execute or drain, then counts down | instructions still moving through the skewed array |
| `os_tile_open`: set by execute in OS, cleared after `row` drain cycles | an OS tile paused between K chunks with every FIFO empty |
| `acc_pending`: `acc` of the previous cycle | the SFU update of the last accumulate |
| `load`, `execute`, `os_drain`, `acc` in the current word | work issued this cycle |

`mode_ctrl` applies a mode request only while `busy` = 0. Otherwise it keeps the current mode, so no PE state is cleared, and sets the sticky `mode_err`, which only reset clears. The corelet also exposes `quiet` (L0 and IFIFO empty, nothing in flight) and `idle` (`busy` without the current word), which testbenches read hierarchically to wait without fixed latencies.

## 14. Testbench conventions

- Every wait in a testbench polls a flag (`ofifo_valid`, corelet `quiet`) and has a bounded timeout, after which the testbench reports an error. Waits are test-only; compiled programs are statically scheduled (§10).
- With any stand-in in the build, testbenches print `RESULT VALID AGAINST STUBS: <list>` at start and end.
- `tb/core_tb.v` prints the template's "No error detected" only after every check has passed: the template's own comparisons, the per-pass psum checks, and the stage 6 and stage 7 store-back checks.

## 15. Part 2: differential video

This section defines the differential-video data layout, pass sequence, and checks. Measured results are in [`../../docs/results.md`](../../docs/results.md).

### 15.0 Frames and layer

| Item | Setting |
|---|---|
| Frames | `hardware/video/X0.txt` to `X3.txt` from the course (its `README.txt`): 2048 decimal values each, shape [8, 16, 16] (C, H, W), channel-first row-major, unsigned 8-bit. Values 26 to 231 |
| W | The course supplies none, so Part 2 uses the squeezed layer's trained weights (`hardware/model_export/w_int.npy`, 8 × 8 × 3 × 3, signed 4-bit) |
| Convolution | 3×3, stride 1, zero padding 1: each Y is [8, 16, 16] |
| Deltas | ΔXi = clip(Xi − X0, −8, 7), computed by the host. For these frames every Xi − X0 is already in −7..7, so nothing saturates and Yi equals W × Xi exactly |
| Tiling | 16 tiles of 4×4 outputs; tile t = 4·ty + tx reads the 6×6 window of the zero-padded 18×18 frame at rows 4·ty.., cols 4·tx... Each tile has the squeezed-layer shape, so §15.1 and §15.2 apply to every tile unchanged; the host reloads the five planes (180 words) per tile |
| Width | Largest output magnitude 12,761 (15 bits); the worst-case bound in §9 still sets `psum_bw` = 24 |
| Stimulus and golden files | `tools/gen_video.py` → `hardware/video/gen/` (format in its header); `regress/video_passes.cmd` checks every pass psum of tile 5 on the RTL |

### 15.1 Pass sequence

Build: `psum_bw` = 24, played by `tb/core_prog_tb.v` (the course `core_tb.v` is 16-bit and stays the Part 1 testbench).

For each of the 16 tiles (§15.0), and in it for each kernel position `kij` = 0..8:

1. Reset, then load the W tile of `kij` once (stage 2 of §5). Loading new weights needs the reset first (as in the course flow); `regress/video_passes` fails without it. Do not reset again until all five passes of this `kij` are stored, because reset clears the PE weights. On a weight re-arm core (§5, optional) the reset can go: the next `kij`'s load follows the previous pass's executes directly. Then each kernel position whose sign order differs from the previous one's end adds an `act_signed` switch; `gen_video.py --alt-sign` runs odd kernel positions as ΔX1, ΔX2, ΔX3, X0 high, X0 low, so there is one switch per position, as with resets.
2. Run five passes over the same tile, each with the activation stream of one plane, then store its OFIFO vectors to pmem:

| Pass `p` | Plane | `act_signed` |
|---|---|---|
| 0 | X0 high nibble | 0 |
| 1 | X0 low nibble | 0 |
| 2, 3, 4 | ΔX1, ΔX2, ΔX3, clipped to −8..7 | 1 |

**Signedness switch.** Let `E` be the rising edge that samples the last `execute` of the old WS pass. OFIFO captures the final column at `E + row + col` (§5). Keep the old `act_signed` through that capture edge, including all 16 cycles after the last execute on the 8×8 core. Apply the new bit after `E + 16`, starting with the control word sampled at `E + 17`. The bit feeds each MAC directly, so changing it before the final capture can alter that result.

For a test program, wait for corelet `quiet` (L0 and IFIFO empty and `inflight` zero) with the old bit still driven, then apply the new bit. `CONFIG act_signed=…` in `tools/assemble_prog.py` emits that sequence by default; the static placement (§10.1) applies the rule itself: the new bit from the word at `E + 17`, the next execute no earlier than 2 words before it, no idle words. Captured results can still be in OFIFO when the bit changes. Keep the core in WS and reset deasserted to reuse the resident weights. `regress/video_passes` follows this rule, switching after it stores the previous pass and checking all 1,620 psum vectors.

Then, per output pixel `onij`, with a reset before each:

| Result | SFU reads, in order | `sfu_op` | Written to |
|---|---|---|---|
| Y0 | the 9 pass-0 words, then the 9 pass-1 words | ACC_SHL4, then ACC_RAW | Y0 region |
| Yi, i = 1..3 | the 9 pass-(i+1) words, then the stored Y0 word | ACC_RAW | Yi region |

No ReLU anywhere: Part 2 reconstructs the raw convolution outputs.

### 15.2 Memory map (per tile: 8 channels, 6×6 padded window, 16 outputs)

| Memory | Region | Addresses | Contents |
|---|---|---|---|
| xmem | Activation planes | `p*36 + nij`, 0 to 179 | Planes X0_high, X0_low, ΔX1, ΔX2, ΔX3; lane r = channel r |
| xmem | Weights | 0x400 upward | The 9 W tiles, as in §5 |
| pmem | Pass psums | `(kij*5 + p)*36 + nij`, 0 to 1619 | Raw OFIFO vectors |
| pmem | Y0 | `0x700 + onij`, 1792 to 1807 | Kept for all three frames |
| pmem | Yi | `0x710 + 16*(i-1) + onij`, 1808 to 1855 | Reconstructed outputs |

This fits the single 2048-word pmem, so no second bank is needed. Every tile reuses the same addresses: the program checks (or reads out) the tile's Y0 and Yi words before the next tile overwrites them. The Part 1 write-back regions at 0x600 are not used by this program.

### 15.3 Checks and counters

- Every Y0 word equals the golden Y0 exactly (CHECK_PMEM on the Y0 region).
- Every Yi word equals the golden reconstruction Y0 + W × clip(ΔXi) exactly. Accuracy against W × Xi with the full 8-bit Xi is computed in software, not checked here.
- The testbench counters report, for the run and for the conventional schedule (2 passes for each of the 4 frames), the array passes, the weight loads and the total cycles.

## 16. N cores, shared control

`ncore_top` holds `ncore` unchanged cores driven by ONE control word, each with its own 32-bit `D_xmem` word per cycle and its own `sfp_out` / `ofifo_valid`. It departs from the one-word rule of §11: its results are always stated as "N data words per cycle". `multicore_top` and this section's rule are unchanged.
