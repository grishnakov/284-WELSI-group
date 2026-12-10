// sfu_requant_mac.v : first half of a requantization lane.            OWNER: Part B
//
//   v = mult * acc + bias      (signed, W = max(psum_bw + mult_bw, bias_bw) + 1 bits)
//
// Nothing is truncated, so v is exact for every operand. In sfu.v, v is registered
// before sfu_requant_round, which keeps the multiplier inside a clocked path that the
// timing analyser checks. sfu_requant.v chains the two halves combinationally for the
// bit-exact unit test.

module sfu_requant_mac (acc, mult, bias, v);

  parameter psum_bw = 16;
  parameter mult_bw = 16;
  parameter bias_bw = 32;

  localparam PW = psum_bw + mult_bw;
  localparam W  = ((PW > bias_bw) ? PW : bias_bw) + 1;

  input  signed [psum_bw-1:0] acc;
  input  signed [mult_bw-1:0] mult;
  input  signed [bias_bw-1:0] bias;
  output signed [W-1:0] v;

  wire signed [PW-1:0] prod = acc * mult;
  assign v = prod + bias;

endmodule
