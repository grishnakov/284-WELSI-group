// welsi_icg.v : integrated clock gate (behavioural model of a latch-based ICG cell).
//
// gclk = clk while the enable sampled during the preceding low phase was 1.
// The latch is transparent while clk is low and holds while clk is high, so a
// change of `en` after the rising edge (it comes from flops on that edge) cannot
// glitch gclk. On an FPGA or in a standard-cell flow this module is replaced by the
// vendor's gate cell (e.g. an Intel ALTCLKCTRL with ena, or a library ICG).

module welsi_icg (clk, en, gclk);

  input  clk;
  input  en;
  output gclk;

  reg en_l;

  // The latch is the point of this cell: the enable must be held through the high
  // phase. Verilator reports it as an inferred latch.
  /* verilator lint_off LATCH */
  always @(clk or en)
    if (!clk) en_l = en;
  /* verilator lint_on LATCH */

  assign gclk = clk & en_l;

endmodule
