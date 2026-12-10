// Created by prof. Mingu Kang @VVIP Lab in UCSD ECE department
// Please do not spread this code without permission
module mac (out, a, b, c, act_signed);

parameter bw = 4;
parameter psum_bw = 16;

output signed [psum_bw-1:0] out;
input signed  [bw-1:0] a;  // activation
input signed  [bw-1:0] b;  // weight
input signed  [psum_bw-1:0] c;
input act_signed;  // [ext] 0 = unsigned activation, 1 = signed activation


wire signed [2*bw:0] product;
wire signed [psum_bw-1:0] product_psum;
wire signed [bw:0]   a_pad;

assign a_pad = {act_signed & a[bw-1], a};
assign product = a_pad * b;

generate
  if (psum_bw > 2*bw+1) begin : extend_product
    assign product_psum = {{(psum_bw-2*bw-1){product[2*bw]}}, product};
  end else begin : truncate_product
    assign product_psum = product[psum_bw-1:0];
  end
endgenerate

assign out = product_psum + c;

endmodule
