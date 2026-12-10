// Created by prof. Mingu Kang @VVIP Lab in UCSD ECE department
// Please do not spread this code without permission
// Part A: register the instruction at the array boundary and skew it by row.
module mac_array (clk, reset, out_s, in_w, in_n, inst_w, valid,
                  mode, drain, act_signed);

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;
  parameter row = 8;
  parameter weight_rearm = 0;   // [ext] see mac_tile.v
`ifdef WELSI_PE_FUSED
  parameter fused = `WELSI_PE_FUSED;   // [ext] fused WS/OS PE datapath, see mac_tile.v
`else
  parameter fused = 0;
`endif

  input clk, reset;
  input [row*bw-1:0] in_w;
  input [col*psum_bw-1:0] in_n;
  input [1:0] inst_w;
  input mode;        // [ext] 0 = WS, 1 = OS
  input drain;       // [ext] OS accumulator drain
  input act_signed;  // [ext] signed activation codes
  output [col*psum_bw-1:0] out_s;
  output [col-1:0] valid;

  wire [1:0] west_inst [0:row];
  wire [col*psum_bw-1:0] south_data [0:row];
  wire [col-1:0] row_valid [0:row-1];

  assign west_inst[0] = inst_w;
  assign south_data[0] = (mode && !drain) ? in_n : {col*psum_bw{1'b0}};
  assign out_s = south_data[row];
  assign valid = row_valid[row-1];

  genvar r;
  generate
    for (r=0; r<row; r=r+1) begin : mesh_row
      reg [1:0] inst_q;
      always @(posedge clk) begin
        if (reset) inst_q <= 2'b00;
        else       inst_q <= west_inst[r];
      end
      assign west_inst[r+1] = inst_q;

      mac_row #(.bw(bw), .psum_bw(psum_bw), .col(col), .weight_rearm(weight_rearm), .fused(fused)) row_instance (
          .clk(clk), .reset(reset), .inst_w(inst_q),
          .in_w(in_w[r*bw +: bw]),
          .in_n(south_data[r]), .out_s(south_data[r+1]), .valid(row_valid[r]),
          .mode(mode), .drain(drain), .act_signed(act_signed));
    end
  endgenerate
endmodule
