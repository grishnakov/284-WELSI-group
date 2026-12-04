# Array

The array is an 8×8 mesh of processing elements built from `mac.v`, `mac_tile.v`, `mac_row.v`, and `mac_array.v`. A runtime control selects weight-stationary (WS) or output-stationary (OS) execution. Signal timing is defined in [`interfaces.md`](interfaces.md) §§4–6.

## Weight-stationary execution

Each PE holds one signed 4-bit weight. Activations enter from the west and partial sums move south. A row contains eight PEs, and `mac_array` connects eight rows. During kernel loading, successive weight words move east until column `t` holds word `t`.

The instruction wavefront reaches PE `(r,c)` after the row and column forwarding delays. The last WS result of an 8×8 pass reaches OFIFO 16 clocks after the last execute issue. These delays are included in the static schedule.

## Output-stationary execution

In OS mode, each PE holds an output accumulator. Weights arrive from the north in the low 4 bits of `in_n` and move south; activations continue to move east. The top row receives `in_n` rather than the zero seed used by WS.

A reduction longer than the 64-entry input FIFOs is divided into chunks. PE accumulators retain their values while the FIFOs refill. During drain, MAC updates stop and accumulators shift south one row per cycle, with `valid` marking the OFIFO writes.

## Numeric behavior

- Activations are unsigned by default and signed when `act_signed` is set.
- Weights are signed 4-bit values across the full −8..7 range.
- `psum_bw` selects the partial-sum width; the full-model and video flows use 24 bits.
- The optional `weight_rearm` parameter allows an execute token to clear `weight_loaded`, permitting a new WS weight load without a reset. Its default value preserves the original behavior.

For differential video, `act_signed` distinguishes the unsigned X0 nibbles from the signed clipped deltas. Weights remain loaded across all five passes. The sign control changes only after the final result of the preceding pass has been captured; the exact cycle boundary is in [`interfaces.md`](interfaces.md) §15.1.

## Verification

`tb/unit/mac_tile_tb.v` and `tb/unit/mac_array_tb.v` cover WS and OS arithmetic, signed activations, drain, chunked reductions, and 16/24-bit configurations. The array-level video test runs 72 conventional and 45 differential passes and compares both schedules exactly.

```bash
cd hardware
make unit T=mac_tile_tb
make unit T=mac_array_tb
make unit T=mac_array_tb DEFS=-DPSUM_BW=16
```
