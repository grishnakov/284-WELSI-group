// ncore_top.v : `ncore` graded cores, one shared control word, one data word per core. OWNER: Part D
//
// The multi-core step (docs/multicore.md). Next to multicore_top.v, which it does not replace.
//
// Model
//   * Every core is the unchanged `core` (core = corelet + xmem + pmem). Cores that run
//     different output-channel tiles of one layer follow the same static schedule, so ONE
//     control word `inst` drives all of them in lockstep. There is no dispatcher or arbiter.
//   * Each core has its own 32-bit data word per cycle: D_xmem[32*i +: 32] feeds core i
//     (weights and SFU constants differ per core; activation words are the same word on
//     every core). This is N words per cycle, NOT the one-word bus of multicore_top.v /
//     interfaces.md 11: every result measured on this top says "N data words per cycle".
//   * Each core's outputs come out separately: ofifo_valid[i], sfp_out[psum_bw*col*i +: psum_bw*col].
//   * A core with no tile of its own (tile count not a multiple of ncore) runs the same
//     schedule on zero weights; its outputs are ignored by the host. No per-core enable.
//
// Pure wiring: no registers here, so nothing for Quartus to reject beyond the cores themselves.

`include "core_defs.vh"

module ncore_top (clk, reset, inst, D_xmem, ofifo_valid, sfp_out);

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;
  parameter row = 8;
  parameter ncore = 8;
  parameter inst_bw = `INST_EXT_BW;
  parameter weight_rearm = 0;         // [ext] passed to every core (mac_tile.v)

  input  clk;
  input  reset;
  input  [inst_bw-1:0] inst;                  // shared by every core
  input  [ncore*bw*row-1:0] D_xmem;           // core i: D_xmem[bw*row*i +: bw*row]
  output [ncore-1:0] ofifo_valid;
  output [ncore*psum_bw*col-1:0] sfp_out;     // core i: sfp_out[psum_bw*col*i +: psum_bw*col]

  genvar i;
  generate
    for (i=0; i<ncore; i=i+1) begin : core_num
      core #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row), .inst_bw(inst_bw), .weight_rearm(weight_rearm))
        core_instance (
          .clk(clk), .reset(reset),
          .inst(inst),
          .D_xmem(D_xmem[bw*row*i +: bw*row]),
          .ofifo_valid(ofifo_valid[i]),
          .sfp_out(sfp_out[psum_bw*col*i +: psum_bw*col]));
    end
  endgenerate

endmodule
