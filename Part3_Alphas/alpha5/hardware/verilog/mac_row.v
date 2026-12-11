// Created by prof. Mingu Kang @VVIP Lab in UCSD ECE department
// Please do not spread this code without permission
// mac_row.v : one row of `col` PEs.                                  OWNER: Part A
// Port list = course template (course_templates/mac_row.v) + [ext] ports.
//
// Contract
//   in_w / inst_w enter the west-most tile and ripple east one tile per cycle.
//   in_n / out_s are `col` lanes of psum_bw, lane i belongs to column i.
//   valid[i] tells the OFIFO that out_s lane i holds a result this cycle:
//     WS : the execute bit as it leaves tile i (template behaviour).
//     OS : asserted for lane i while that column is draining.
//   mode, drain and act_signed fan out to every tile.

module mac_row (clk, out_s, in_w, in_n, valid, inst_w, reset,
                mode, drain, act_signed);

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;
  parameter weight_rearm = 0;   // [ext] see mac_tile.v
`ifdef WELSI_PE_FUSED
  parameter fused = `WELSI_PE_FUSED;   // [ext] fused WS/OS PE datapath, see mac_tile.v
`else
  parameter fused = 0;
`endif

  input  clk, reset;
  output [psum_bw*col-1:0] out_s;
  output [col-1:0] valid;
  input  [bw-1:0] in_w; // inst[1]:execute, inst[0]: kernel loading
  input  [1:0] inst_w;
  input  [psum_bw*col-1:0] in_n;
  input  mode;        // [ext]
  input  drain;       // [ext]
  input  act_signed;  // [ext]

  wire [bw-1:0] east_data [0:col];
  wire [1:0] east_inst [0:col];
  assign east_data[0] = in_w;
  assign east_inst[0] = inst_w;

  genvar c;
  generate
    for (c=0; c<col; c=c+1) begin : column
      mac_tile #(.bw(bw), .psum_bw(psum_bw), .weight_rearm(weight_rearm), .fused(fused)) tile (
          .clk(clk), .reset(reset),
          .in_w(east_data[c]), .out_e(east_data[c+1]),
          .inst_w(east_inst[c]), .inst_e(east_inst[c+1]),
          .in_n(in_n[c*psum_bw +: psum_bw]),
          .out_s(out_s[c*psum_bw +: psum_bw]),
          .mode(mode), .drain(drain), .act_signed(act_signed));
      assign valid[c] = mode ? drain && !reset : east_inst[c+1][1];
    end
  endgenerate

endmodule
