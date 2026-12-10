// sfu_requant.v : one requantization lane.                           OWNER: Part B
//
//   code = clamp( round_half_even( (mult * acc + bias) >> shift ), 0, 2^bw - 1 )
//
// This single integer formula replaces, for one output channel c:
//   real  = s_x * s_w[c] * acc                  (dequantize the integer sum)
//   real  = gamma_c * (real - mean_c) / sigma_c + beta_c     (batch norm, if present)
//   real  = max(real, 0)                        (ReLU)
//   code  = clamp(round(real / s_next), 0, 15)  (next layer's input quantizer)
// The compiler folds everything into mult (M_c), bias (B_c) and a shared shift S.
// Batch norm is folded here, never into the 4-bit weights.
//
// Bit exact with requant_code() in software/qvgg/requant.py:
//   * mult, bias and acc are signed. The sum mult*acc + bias is formed in
//     W = max(psum_bw + mult_bw, bias_bw) + 1 bits (41 at psum_bw = 24), so nothing
//     is truncated before the shift.
//   * The shift is arithmetic (floor). The dropped bits round half to even.
//   * A shift of W or more gives a value of 0 or -1 before the clamp, so the code is 0.
//   * Clamp after rounding. The lower clamp at 0 is the ReLU.
// The two halves are sfu_requant_mac.v (multiply-add) and sfu_requant_round.v
// (shift, round, clamp).
//
// This module chains the two halves with no register, so it is purely combinational
// and is what sfu_requant_tb checks bit for bit. sfu.v instantiates the halves itself
// with a pipeline register between them (REQUANT latency, docs/interfaces.md 7).

module sfu_requant (acc, mult, bias, shift, code);

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter mult_bw = 16;
  parameter bias_bw = 32;
  parameter shift_bw = 6;

  localparam PW = psum_bw + mult_bw;
  localparam W  = ((PW > bias_bw) ? PW : bias_bw) + 1;

  input  signed [psum_bw-1:0] acc;
  input  signed [mult_bw-1:0] mult;
  input  signed [bias_bw-1:0] bias;
  input  [shift_bw-1:0] shift;
  output [bw-1:0] code;

  wire signed [W-1:0] v;

  sfu_requant_mac #(.psum_bw(psum_bw), .mult_bw(mult_bw), .bias_bw(bias_bw)) mac_instance (
        .acc(acc), .mult(mult), .bias(bias), .v(v));

  sfu_requant_round #(.bw(bw), .W(W), .shift_bw(shift_bw)) round_instance (
        .v(v), .shift(shift), .code(code));

endmodule
