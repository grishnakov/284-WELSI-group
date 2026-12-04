// ncore_vtop.v : simulation-only wrapper of ncore_top for the Verilator player. OWNER: Part D
//
// tb/ncore_vplay.cpp drives it (make nprog-fast). It brings out, as ports, what
// tb/ncore_prog_tb.v reads by hierarchical name: per-core quiet, ofifo_empty, mode_err,
// sfu code_out, an xmem and a pmem word at a peek address, and the physical-monitor
// conditions of core_prog_tb.v (one bit each, sampled by the player before every rising edge).
// Ports have fixed widths for up to 16 cores so the C++ side sees the same types for any N.
// Not synthesised: never part of the graded design or the FPGA build.
`include "core_defs.vh"

module ncore_vtop (clk, reset, inst, D_xmem, peek_x, peek_p,
                   ofifo_valid, sfp_out, quiet, ofifo_empty, mode_err, sfu_code,
                   xmem_peek, pmem_peek, phys, ofifo_rd_q0);

  parameter bw = 4;
  parameter psum_bw = 24;
  parameter col = 8;
  parameter row = 8;
  parameter ncore = 8;
  parameter weight_rearm = 0;
  localparam MAXC = 16;
  localparam DW = bw*row;
  localparam OWM = 32*col;           // widest psum lane set the player supports (psum_bw <= 32)

  input  clk;
  input  reset;
  input  [`INST_EXT_BW-1:0] inst;
  input  [MAXC*DW-1:0] D_xmem;
  input  [10:0] peek_x;
  input  [10:0] peek_p;
  output [MAXC-1:0] ofifo_valid;
  output [MAXC*OWM-1:0] sfp_out;     // core i: bits [OWM*i +: psum_bw*col]
  output [MAXC-1:0] quiet;
  output [MAXC-1:0] ofifo_empty;
  output [MAXC-1:0] mode_err;
  output [MAXC*DW-1:0] sfu_code;
  output [MAXC*DW-1:0] xmem_peek;
  output [MAXC*OWM-1:0] pmem_peek;   // core i: bits [OWM*i +: psum_bw*col]
  output [MAXC*8-1:0] phys;          // core i: bits [8*i +: 6], see below
  output ofifo_rd_q0;                // core 0's corelet ofifo_rd_q (the SFU constants' rule; shared control)

  wire [ncore-1:0] ov;
  wire [ncore*psum_bw*col-1:0] so;

  ncore_top #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row), .ncore(ncore),
              .inst_bw(`INST_EXT_BW), .weight_rearm(weight_rearm))
    dut (.clk(clk), .reset(reset), .inst(inst), .D_xmem(D_xmem[ncore*DW-1:0]),
         .ofifo_valid(ov), .sfp_out(so));

  assign ofifo_rd_q0 = dut.core_num[0].core_instance.corelet_instance.ofifo_rd_q;

  genvar gi;
  generate
    for (gi = 0; gi < MAXC; gi = gi + 1) begin : probe
      if (gi < ncore) begin : on
        assign ofifo_valid[gi] = ov[gi];
        assign sfp_out[OWM*gi +: OWM] = {{(OWM-psum_bw*col){1'b0}}, so[psum_bw*col*gi +: psum_bw*col]};
        assign quiet[gi]       = dut.core_num[gi].core_instance.corelet_instance.quiet;
        assign ofifo_empty[gi] = dut.core_num[gi].core_instance.corelet_instance.ofifo_empty;
        assign mode_err[gi]    = dut.core_num[gi].core_instance.mode_err;
        assign sfu_code[DW*gi +: DW] = dut.core_num[gi].core_instance.corelet_instance.sfu_code;
        assign xmem_peek[DW*gi +: DW] = dut.core_num[gi].core_instance.xmem_instance.memory[peek_x];
        if (psum_bw*col == 128) begin : pk
          assign pmem_peek[OWM*gi +: OWM] = {{(OWM-psum_bw*col){1'b0}},
                                             dut.core_num[gi].core_instance.pmem_course.pmem_instance.memory[peek_p]};
        end else begin : pk
          assign pmem_peek[OWM*gi +: OWM] = {{(OWM-psum_bw*col){1'b0}},
                                             dut.core_num[gi].core_instance.pmem_wide.pmem_instance.memory[peek_p]};
        end
        // physical monitors of core_prog_tb.v, as conditions:
        //   0 OFIFO pop of a partial vector   1 OFIFO overflow   2 L0 pop of an empty row
        //   3 L0 write into a full row        4 IFIFO pop of an empty column   5 IFIFO overflow
        assign phys[8*gi + 0] = dut.core_num[gi].core_instance.corelet_instance.ofifo_instance.rd_en & ~ov[gi];
        assign phys[8*gi + 1] = |(dut.core_num[gi].core_instance.corelet_instance.ofifo_instance.wr &
                                  dut.core_num[gi].core_instance.corelet_instance.ofifo_instance.full);
        assign phys[8*gi + 2] = |(dut.core_num[gi].core_instance.corelet_instance.l0_instance.rd_en &
                                  dut.core_num[gi].core_instance.corelet_instance.l0_instance.empty);
        assign phys[8*gi + 3] = dut.core_num[gi].core_instance.corelet_instance.l0_instance.wr &
                                dut.core_num[gi].core_instance.corelet_instance.l0_instance.o_full;
        assign phys[8*gi + 4] = |(dut.core_num[gi].core_instance.corelet_instance.ififo_instance.rd_en &
                                  dut.core_num[gi].core_instance.corelet_instance.ififo_instance.empty);
        assign phys[8*gi + 5] = dut.core_num[gi].core_instance.corelet_instance.ififo_instance.wr &
                                dut.core_num[gi].core_instance.corelet_instance.ififo_instance.o_full;
        assign phys[8*gi + 7 : 8*gi + 6] = 2'b00;
      end else begin : off
        assign ofifo_valid[gi] = 1'b0;
        assign sfp_out[OWM*gi +: OWM] = 0;
        assign quiet[gi] = 1'b1;
        assign ofifo_empty[gi] = 1'b1;
        assign mode_err[gi] = 1'b0;
        assign sfu_code[DW*gi +: DW] = 0;
        assign xmem_peek[DW*gi +: DW] = 0;
        assign pmem_peek[OWM*gi +: OWM] = 0;
        assign phys[8*gi +: 8] = 0;
      end
    end
  endgenerate

endmodule
