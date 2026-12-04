// corelet_timed.v : timing-only wrapper for the FPGA build (TODO T24). Not part of
// the design; never instantiate it from rtl/ or a testbench.
//
// Every corelet port except clk is a virtual pin in corelet.qsf, so in the plain
// build the paths that start at corelet inputs or end at corelet outputs have no
// timing requirement. In core.v those ports connect to registers clocked by the same
// clk: the SRAMs capture xmem_d / pmem_d on the next edge, and xmem_q / pmem_q come
// out of the SRAMs after an edge. This wrapper puts a register on every corelet
// input and output, so the timing analyzer checks those paths as ordinary
// register-to-register paths on the same clock tree (corelet.sdc, 13.5 ns).
//
// The wrapper keeps the corelet's port names, so corelet_timed.qsf reuses the
// virtual-pin and per-bit toggle-rate assignments of corelet.qsf unchanged.
// Each path into or out of the corelet gains one cycle here; that is the point of
// the measurement, not a proposed design change.

`include "core_defs.vh"

module corelet_timed (clk, reset, inst, D_xmem, xmem_q, pmem_q,
                      xmem_d, pmem_d, ofifo_valid, sfp_out, mode_err);

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;
  parameter row = 8;
  parameter weight_rearm = 0;     // passed to corelet (rtl/array/mac_tile.v); 0 = the T24 design

  input  clk;
  input  reset;
  input  [`INST_EXT_BW-1:0] inst;
  input  [bw*row-1:0] D_xmem;
  input  [bw*row-1:0] xmem_q;
  input  [psum_bw*col-1:0] pmem_q;
  output reg [bw*row-1:0] xmem_d;
  output reg [psum_bw*col-1:0] pmem_d;
  output reg ofifo_valid;
  output reg [psum_bw*col-1:0] sfp_out;
  output reg mode_err;

  // Input registers: the launching side (testbench/host control word, SRAM read data).
  reg                     reset_r;
  reg [`INST_EXT_BW-1:0]  inst_r;
  reg [bw*row-1:0]        D_xmem_r;
  reg [bw*row-1:0]        xmem_q_r;
  reg [psum_bw*col-1:0]   pmem_q_r;

  always @(posedge clk) begin
    reset_r  <= reset;
    inst_r   <= inst;
    D_xmem_r <= D_xmem;
    xmem_q_r <= xmem_q;
    pmem_q_r <= pmem_q;
  end

  wire [bw*row-1:0]      xmem_d_w;
  wire [psum_bw*col-1:0] pmem_d_w;
  wire                   ofifo_valid_w;
  wire [psum_bw*col-1:0] sfp_out_w;
  wire                   mode_err_w;

  corelet #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row), .weight_rearm(weight_rearm)) corelet_instance (
        .clk(clk), .reset(reset_r),
        .inst(inst_r), .D_xmem(D_xmem_r),
        .xmem_q(xmem_q_r), .pmem_q(pmem_q_r),
        .xmem_d(xmem_d_w), .pmem_d(pmem_d_w),
        .ofifo_valid(ofifo_valid_w), .sfp_out(sfp_out_w), .mode_err(mode_err_w));

  // Output registers: the capturing side (SRAM write data, core outputs).
  always @(posedge clk) begin
    xmem_d      <= xmem_d_w;
    pmem_d      <= pmem_d_w;
    ofifo_valid <= ofifo_valid_w;
    sfp_out     <= sfp_out_w;
    mode_err    <= mode_err_w;
  end

endmodule
