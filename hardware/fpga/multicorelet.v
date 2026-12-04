// multicorelet.v : fit-only wrapper, `ncore` copies of the graded corelet.  Part D
//
// Not part of the design (not in rtl/). It answers "how many corelets fit the
// EP4CGX150 and at what clock": N unchanged `corelet` instances side by side.
//   * One shared control word `inst`, registered once here and fanned out to every
//     corelet (that fan-out is part of what is timed). With inst_per_core = 1 each
//     corelet gets its own copy of that register instead (same latency).
//   * Every other corelet input (reset, D_xmem, xmem_q, pmem_q) and every corelet
//     output is separate per core, so synthesis cannot merge the cores. Core i uses
//     slice i of each bus. All ports except clk are virtual pins (multicorelet_gen.py).
// Build: multicorelet_build.sh (README.md, "Multi-corelet fit").

`include "core_defs.vh"

module multicorelet (clk, reset, inst, D_xmem, xmem_q, pmem_q,
                     xmem_d, pmem_d, ofifo_valid, sfp_out, mode_err);

  parameter ncore = 2;
  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;
  parameter row = 8;
  // 0: one inst register fanned out to all corelets. 1: one register per corelet.
  parameter inst_per_core = 0;

  input  clk;
  input  [ncore-1:0] reset;
  input  [`INST_EXT_BW-1:0] inst;
  input  [ncore*bw*row-1:0] D_xmem;
  input  [ncore*bw*row-1:0] xmem_q;
  input  [ncore*psum_bw*col-1:0] pmem_q;
  output [ncore*bw*row-1:0] xmem_d;
  output [ncore*psum_bw*col-1:0] pmem_d;
  output [ncore-1:0] ofifo_valid;
  output [ncore*psum_bw*col-1:0] sfp_out;
  output [ncore-1:0] mode_err;

  // Shared inst register (inst_per_core = 0); unused and removed otherwise.
  reg [`INST_EXT_BW-1:0] inst_q_shared;
  always @(posedge clk) inst_q_shared <= inst;

  genvar i;
  generate
    for (i = 0; i < ncore; i = i + 1) begin : core
      wire [`INST_EXT_BW-1:0] inst_core;
      if (inst_per_core) begin : own_inst
        // One copy of the inst register per corelet (same latency); kept apart so
        // synthesis does not merge the duplicates back into one register.
        (* preserve, dont_merge *) reg [`INST_EXT_BW-1:0] inst_q;
        always @(posedge clk) inst_q <= inst;
        assign inst_core = inst_q;
      end else begin : shared_inst
        assign inst_core = inst_q_shared;
      end
      corelet #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row)) corelet_instance (
        .clk(clk), .reset(reset[i]), .inst(inst_core),
        .D_xmem(D_xmem[bw*row*(i+1)-1:bw*row*i]),
        .xmem_q(xmem_q[bw*row*(i+1)-1:bw*row*i]),
        .pmem_q(pmem_q[psum_bw*col*(i+1)-1:psum_bw*col*i]),
        .xmem_d(xmem_d[bw*row*(i+1)-1:bw*row*i]),
        .pmem_d(pmem_d[psum_bw*col*(i+1)-1:psum_bw*col*i]),
        .ofifo_valid(ofifo_valid[i]),
        .sfp_out(sfp_out[psum_bw*col*(i+1)-1:psum_bw*col*i]),
        .mode_err(mode_err[i]));
    end
  endgenerate

endmodule
