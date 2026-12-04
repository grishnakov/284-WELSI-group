// fifo_ramhead_eq_tb.v : randomized equivalence of the two fifo_depth64 heads.  OWNER: Part D
//
// Reference: fifo_depth64 #(reg_head = 1, reg_flags = 1), the register FIFO as L0 and
// IFIFO use it. Device under test: the same with use_ram = 1, ram_head = 1 (block-RAM
// storage behind a registered head). Both get the same random wr / rd / reset / in on
// one clock. Every cycle the flags must be equal; `out` must be equal (===) in every
// cycle in which the FIFO is not empty. Cycles in which `out` differs while the FIFO is
// empty are counted separately (and reported): nothing consumes `out` then.
//
// The stimulus runs in phases: random, fill, drain, back-to-back pops with writes,
// writes held while full (the template overwrites the head slot then), and one- to
// three-cycle resets at random. Coverage counters report how often the interesting
// cases happened: pops on consecutive cycles, a write into the slot that becomes the
// head, a write into the slot the RAM prefetches, full and empty cycles, resets.
//
//   make unit T=fifo_ramhead_eq_tb                       (50000 cycles, seed 1; also in make units)
//   vvp ... +cycles=1000000 +seed=7
// Prints TB_PASS fifo_ramhead_eq_tb or TB_FAIL fifo_ramhead_eq_tb at the end.

`timescale 1ns/1ps

module fifo_ramhead_eq_tb;

  parameter bw = 4;

  reg clk = 0;
  reg reset = 1;
  reg wr = 0, rd = 0;
  reg [bw-1:0] in = 0;

  wire [bw-1:0] out_ref, out_dut;
  wire full_ref, empty_ref, full_dut, empty_dut;

  fifo_depth64 #(.bw(bw), .reg_head(1), .reg_flags(1)) ref_fifo (
    .rd_clk(clk), .wr_clk(clk), .in(in), .out(out_ref), .rd(rd), .wr(wr),
    .o_full(full_ref), .o_empty(empty_ref), .reset(reset));

  fifo_depth64 #(.bw(bw), .reg_head(1), .reg_flags(1), .use_ram(1), .ram_head(1)) dut_fifo (
    .rd_clk(clk), .wr_clk(clk), .in(in), .out(out_dut), .rd(rd), .wr(wr),
    .o_full(full_dut), .o_empty(empty_dut), .reset(reset));

  always #5 clk = ~clk;

  integer cycles, seed, seed0, n, phase, phase_left, reset_left;
  integer err_flags, err_out, diff_empty;
  integer c_pop, c_b2b, c_wr_head, c_wr_pref, c_full, c_empty, c_reset, c_wr_full;
  integer c_wr_head_pop;
  reg last_pop;

  // events seen at the edge (sampled just before it)
  wire pop_now      = dut_fifo.g_ram_head.pop;
  wire wr_head_now  = !reset && wr && (dut_fifo.wr_ptr[5:0] == dut_fifo.g_ram_head.rd_n);
  wire wr_pref_now  = !reset && wr && (dut_fifo.wr_ptr[5:0] == dut_fifo.g_ram_head.ra);

  function integer pct;   // random number in 0..99
    input integer dummy;
    begin
      pct = $unsigned($random(seed)) % 100;
    end
  endfunction

  initial begin
    if (!$value$plusargs("cycles=%d", cycles)) cycles = 50000;
    if (!$value$plusargs("seed=%d", seed)) seed = 1;
    seed0 = seed;
    err_flags = 0; err_out = 0; diff_empty = 0;
    c_pop = 0; c_b2b = 0; c_wr_head = 0; c_wr_pref = 0; c_full = 0; c_empty = 0;
    c_reset = 0; c_wr_full = 0; c_wr_head_pop = 0; last_pop = 0;
    phase = 0; phase_left = 0; reset_left = 2;

    for (n = 0; n < cycles; n = n + 1) begin
      // drive on the falling edge
      @(negedge clk);
      // compare what the last rising edge produced
      if (n > 0) begin
        if ((full_ref !== full_dut) || (empty_ref !== empty_dut)) begin
          err_flags = err_flags + 1;
          if (err_flags <= 10)
            $display("cycle %0d: flags differ ref full/empty %b%b dut %b%b", n, full_ref, empty_ref, full_dut, empty_dut);
        end
        if (out_ref !== out_dut) begin
          if (!empty_ref) begin
            err_out = err_out + 1;
            if (err_out <= 10)
              $display("cycle %0d: out differs while not empty: ref %h dut %h", n, out_ref, out_dut);
          end else
            diff_empty = diff_empty + 1;
        end
        if (full_ref)  c_full  = c_full + 1;
        if (empty_ref) c_empty = c_empty + 1;
      end

      // next phase
      if (phase_left == 0) begin
        phase = $unsigned($random(seed)) % 5;
        phase_left = 20 + ($unsigned($random(seed)) % 200);
      end
      phase_left = phase_left - 1;

      // reset: rare, one to three cycles
      if (reset_left > 0) begin
        reset = 1; reset_left = reset_left - 1;
      end else if (pct(0) == 0 && pct(0) < 30) begin
        reset = 1; reset_left = $unsigned($random(seed)) % 3;
      end else
        reset = 0;

      case (phase)
        0: begin wr = (pct(0) < 50); rd = (pct(0) < 50); end          // random
        1: begin wr = (pct(0) < 90); rd = (pct(0) < 10); end          // fill
        2: begin wr = (pct(0) < 10); rd = (pct(0) < 90); end          // drain
        3: begin wr = (pct(0) < 70); rd = 1; end                      // back-to-back pops
        default: begin wr = 1; rd = (pct(0) < 5); end                 // hold wr, also while full
      endcase
      in = $random(seed);

      #1;   // let the combinational event signals settle, then count
      if (!reset) begin
        if (pop_now) c_pop = c_pop + 1;
        if (pop_now && last_pop) c_b2b = c_b2b + 1;
        if (wr_head_now) c_wr_head = c_wr_head + 1;
        if (wr_head_now && pop_now) c_wr_head_pop = c_wr_head_pop + 1;
        if (wr_pref_now) c_wr_pref = c_wr_pref + 1;
        if (wr && full_ref) c_wr_full = c_wr_full + 1;
        last_pop = pop_now;
      end else begin
        c_reset = c_reset + 1;
        last_pop = 0;
      end
    end

    $display("fifo_ramhead_eq_tb: %0d cycles, seed %0d", cycles, seed0);
    $display("  coverage: pops %0d, back-to-back pops %0d, writes into the next head %0d (with a pop %0d),",
             c_pop, c_b2b, c_wr_head, c_wr_head_pop);
    $display("            writes into the prefetched slot %0d, writes while full %0d, full cycles %0d, empty cycles %0d, reset cycles %0d",
             c_wr_pref, c_wr_full, c_full, c_empty, c_reset);
    $display("  mismatches: flags %0d, out while not empty %0d; out differing while empty %0d",
             err_flags, err_out, diff_empty);
    if (err_flags == 0 && err_out == 0 && c_b2b > 0 && c_wr_head_pop > 0 && c_wr_pref > 0 &&
        c_wr_full > 0 && c_reset > 0 && c_full > 0)
      $display("TB_PASS fifo_ramhead_eq_tb");
    else
      $display("TB_FAIL fifo_ramhead_eq_tb");
    $finish;
  end

endmodule
