// ncore_timed.v : fit and timing wrapper for N full cores with their SRAMs.  Part D
//
// Not part of the design (not in rtl/). It answers "do N cores, each with its xmem
// and pmem SRAMs, fit the EP4CGX150 and at what clock". Every input and output of
// the N-core top is registered here, as corelet_timed.v does for one corelet, so
// every path is register to register on one clock (no virtual-pin I/O paths).
//
//   * inst_per_core = 0: instantiates rtl/system/ncore_top.v unchanged, with one
//     inst register and one reset register fanned out to every core. ncore_top.v is
//     on branch multicore-8, not on main; this mode needs it in rtl/system/.
//   * inst_per_core = 1 (default): each core gets its own copy of the inst and reset
//     registers, like multicorelet.v inst_per_core = 1. ncore_top has a single
//     shared inst port, so this mode instantiates the N `core` modules here with
//     exactly ncore_top's wiring (ncore_top is pure wiring: no registers, no logic).
//   * D_xmem (one word per core), ofifo_valid and sfp_out are registered per core.
//   All ports except clk are virtual pins (ncore_timed_gen.py).
// Build: ncore_timed_build.sh N OUTDIR [--define ...] [--period NS] [--param ...]
//        [--sfu-store-mcp] [--seed N]   (--sfu-store-mcp = the text of sfu_store_mcp.sdc)

`include "core_defs.vh"

module ncore_timed (clk, reset, inst, D_xmem, ofifo_valid, sfp_out);

  parameter ncore = 8;
  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;
  parameter row = 8;
  parameter inst_per_core = 1;

  input  clk;
  input  reset;
  input  [`INST_EXT_BW-1:0] inst;
  input  [ncore*bw*row-1:0] D_xmem;
  output reg [ncore-1:0] ofifo_valid;
  output reg [ncore*psum_bw*col-1:0] sfp_out;

  reg  [ncore*bw*row-1:0] D_xmem_q;
  wire [ncore-1:0] ofifo_valid_w;
  wire [ncore*psum_bw*col-1:0] sfp_out_w;

  always @(posedge clk) begin
    D_xmem_q    <= D_xmem;
    ofifo_valid <= ofifo_valid_w;
    sfp_out     <= sfp_out_w;
  end

  genvar i;
  generate
    if (inst_per_core) begin : per_core
      for (i = 0; i < ncore; i = i + 1) begin : core_num
        // Own copy of the inst and reset registers; kept apart so synthesis does
        // not merge the duplicates back into one register.
        (* preserve, dont_merge *) reg [`INST_EXT_BW-1:0] inst_q;
        (* preserve, dont_merge *) reg reset_q;
        always @(posedge clk) begin
          inst_q  <= inst;
          reset_q <= reset;
        end
        core #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row),
               .inst_bw(`INST_EXT_BW), .weight_rearm(0)) core_instance (
          .clk(clk), .reset(reset_q), .inst(inst_q),
          .D_xmem(D_xmem_q[bw*row*i +: bw*row]),
          .ofifo_valid(ofifo_valid_w[i]),
          .sfp_out(sfp_out_w[psum_bw*col*i +: psum_bw*col]));
      end
    end else begin : shared
      reg [`INST_EXT_BW-1:0] inst_q;
      reg reset_q;
      always @(posedge clk) begin
        inst_q  <= inst;
        reset_q <= reset;
      end
      ncore_top #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row), .ncore(ncore))
        ncore_top_instance (
          .clk(clk), .reset(reset_q), .inst(inst_q), .D_xmem(D_xmem_q),
          .ofifo_valid(ofifo_valid_w), .sfp_out(sfp_out_w));
    end
  endgenerate

endmodule
