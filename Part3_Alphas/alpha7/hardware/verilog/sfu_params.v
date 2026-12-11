// sfu_params.v : per-channel requantization constants.               OWNER: Part B
//
// Holds, for the col output channels currently in the SFU lanes:
//   mult[c] (M_c, signed), bias[c] (B_c, signed), and one shared right shift S.
//
// Loading (docs/interfaces.md section 7). Each cycle with wr = 1 shifts one bw*col
// (32-bit) word of the D_xmem bus in. A tile is NW words, sent in order 0 .. NW-1.
// Laid end to end with word 0 in the least significant bits, the words form one
// little-endian bit string:
//   bits [mult_bw*col-1 : 0]                  M_0 .. M_7   (M_c at bits mult_bw*c)
//   next bias_bw*col bits                     B_0 .. B_7
//   next shift_bw bits                        S
//   remaining bits                            0
// With the default widths that is 13 words: words 0-3 hold M (two channels per word,
// the lower channel in the low half), words 4-11 hold B_0 .. B_7 (one channel per word), and word 12 holds
// S in bits [5:0]. Exactly NW words must be written per tile: the store is a shift
// register, so an extra word pushes word 0 out.
//
// Reset does not clear the constants. Programs reset between output pixels and
// kernel positions, so the constants of a tile survive those resets, like SRAM.

module sfu_params (clk, reset, wr, d, mult, bias, shift);

  parameter bw = 4;
  parameter col = 8;
  parameter mult_bw = 16;
  parameter bias_bw = 32;
  parameter shift_bw = 6;

  localparam WW    = bw*col;
  localparam TOTAL = (mult_bw + bias_bw)*col + shift_bw;
  localparam NW    = (TOTAL + WW - 1) / WW;

  input  clk;
  input  reset;                         // unused on purpose, see above
  input  wr;
  input  [WW-1:0] d;
  output [mult_bw*col-1:0] mult;
  output [bias_bw*col-1:0] bias;
  output [shift_bw-1:0] shift;

  reg [NW*WW-1:0] store;

  always @(posedge clk) begin
    if (wr) store <= {d, store[NW*WW-1:WW]};
  end

  assign mult  = store[0 +: mult_bw*col];
  assign bias  = store[mult_bw*col +: bias_bw*col];
  assign shift = store[(mult_bw+bias_bw)*col +: shift_bw];

endmodule
