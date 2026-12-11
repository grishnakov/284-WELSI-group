// sfu_requant_round.v : second half of a requantization lane.         OWNER: Part B
//
//   code = clamp( round_half_even( v >> shift ), 0, 2^bw - 1 )
//
// Bit exact with round_half_even_shift() and the clamp in software/qvgg/requant.py,
// without a full-width rounding adder:
//   q      = v >>> shift                      (floor)
//   guard  = bit shift-1 of v                 (the dropped half)
//   sticky = any of bits shift-2 .. 0 of v    (anything below the half)
//   up     = guard & (sticky | q[0])          (above half, or exactly half and q odd)
// The clamp needs only the sign of q, whether q >= 2^bw - 1, and the low bw bits:
//   q < 0           -> 0      (q + up <= 0)
//   q >= 2^bw - 1   -> 2^bw - 1
//   otherwise       -> q[bw-1:0] + up, which cannot overflow bw bits
// A shift of W or more leaves 0 or -1 before rounding, which always clamps to 0.

module sfu_requant_round (v, shift, code);

  parameter bw = 4;
  parameter W = 41;
  parameter shift_bw = 6;

  input  signed [W-1:0] v;
  input  [shift_bw-1:0] shift;
  output [bw-1:0] code;

  wire signed [W-1:0] q = v >>> shift;

  // One-hot mask of the guard bit; zero when shift = 0 (no dropped bits) or shift > W.
  wire [W-1:0] guard_mask = (shift == 0) ? {W{1'b0}} : ({{(W-1){1'b0}}, 1'b1} << (shift - 1'b1));
  wire guard  = |(v & guard_mask);
  wire sticky = |(v & (guard_mask - 1'b1));
  wire up     = guard & (sticky | q[0]);

  wire neg     = q[W-1];
  wire sat_hi  = (|q[W-2:bw]) | (&q[bw-1:0]);
  wire wide    = (shift >= W);

  assign code = (wide | neg) ? {bw{1'b0}} :
                sat_hi       ? {bw{1'b1}} :
                               q[bw-1:0] + up;

endmodule
