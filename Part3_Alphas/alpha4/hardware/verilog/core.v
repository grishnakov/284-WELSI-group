// core.v : corelet + scratchpad SRAMs.                                OWNER: Part C
//
// The first six ports and the bw / col / row parameters are exactly what the
// course testbench (tb/core_tb.v) instantiates. Do not rename, reorder or resize
// them. Everything we add is reached through parameters with template defaults:
//
//   inst_bw = 34 : the course control word. Our own testbenches pass
//                  .inst_bw(`INST_EXT_BW) to reach the extension bits. A 34-bit
//                  word is zero-extended, which selects weight stationary and the
//                  template SFU behaviour, so there is no translation layer.
//   psum_bw = 16 : the course width (128-bit psum SRAM). Full-model runs use 24.
//
// SKELETON: connections are final, submodules are stubs.
//
// Memory map of xmem (set by the course testbench, keep it):
//   0x000 .. 0x3FF  activations      0x400 .. 0x7FF  weights
// The SRAMs are single port: one read or one write per cycle each.

`include "core_defs.vh"

module core (clk, inst, ofifo_valid, D_xmem, sfp_out, reset);

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;
  parameter row = 8;
  parameter inst_bw = `INST_BW;
  parameter weight_rearm = 0;     // [ext] 1: weights reload without a reset (mac_tile.v)

  input  clk;
  input  reset;
  input  [inst_bw-1:0] inst;
  input  [bw*row-1:0] D_xmem;
  output ofifo_valid;
  output [psum_bw*col-1:0] sfp_out;

  wire [`INST_EXT_BW-1:0] inst_x;
  wire [bw*row-1:0]       xmem_d, xmem_q;
  wire [psum_bw*col-1:0]  pmem_d, pmem_q;
  wire mode_err;   // not a core port; testbenches read it hierarchically

  assign inst_x = inst;   // zero-extends the 34-bit template word

  corelet #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row), .weight_rearm(weight_rearm)) corelet_instance (
        .clk(clk), .reset(reset),
        .inst(inst_x),
        .D_xmem(D_xmem),
        .xmem_q(xmem_q), .pmem_q(pmem_q),
        .xmem_d(xmem_d), .pmem_d(pmem_d),
        .ofifo_valid(ofifo_valid),
        .sfp_out(sfp_out),
        .mode_err(mode_err));

  // Activation / weight SRAM (course model, 32 bits = 8 lanes x 4 bits).
  sram_32b_w2048 xmem_instance (
        .CLK(clk), .D(xmem_d), .Q(xmem_q),
        .CEN(inst_x[`INST_CEN_XMEM]), .WEN(inst_x[`INST_WEN_XMEM]),
        .A(inst_x[`INST_A_XMEM]));

  // Psum SRAM. The course model is fixed at 128 bits, so other widths use the
  // parameterized twin owned by Part D.
  generate
    if (psum_bw*col == 128) begin : pmem_course
      sram_128b_w2048 pmem_instance (
            .CLK(clk), .D(pmem_d), .Q(pmem_q),
            .CEN(inst_x[`INST_CEN_PMEM]), .WEN(inst_x[`INST_WEN_PMEM]),
            .A(inst_x[`INST_A_PMEM]));
    end else begin : pmem_wide
      sram_w2048 #(.width(psum_bw*col)) pmem_instance (
            .CLK(clk), .D(pmem_d), .Q(pmem_q),
            .CEN(inst_x[`INST_CEN_PMEM]), .WEN(inst_x[`INST_WEN_PMEM]),
            .A(inst_x[`INST_A_PMEM]));
    end
  endgenerate

endmodule
