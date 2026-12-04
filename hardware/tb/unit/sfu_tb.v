// sfu_tb.v : unit test for the special function unit.                OWNER: Part B
// Self-checking for every sfu_op. Run at both widths:
//   make unit T=sfu_tb
//   make unit T=sfu_tb DEFS=-DPSUM_BW=24
// The REQUANT lane itself is checked bit exactly against the Python vectors in
// sfu_requant_tb; here REQUANT is checked through sfu_params loading and the lanes,
// at its 2-cycle latency. Every other op is checked in the first cycle after the
// last accumulate.
// REQUANT_MAXPOOL (section 11) is checked at its 3-cycle latency against REQUANT of the
// largest pixel sum, and against the largest pixel code when every M_c >= 0.
// Prints TB_PASS sfu_tb or TB_FAIL sfu_tb at the end.
`timescale 1ns/1ps
`include "core_defs.vh"

module sfu_tb;

parameter bw = 4;
`ifndef PSUM_BW
`define PSUM_BW 16
`endif
parameter psum_bw = `PSUM_BW;
parameter col = 8;

reg clk = 0;
reg reset = 1;
reg acc = 0;
reg [2:0] sfu_op = `SFU_OP_ACC_RELU;
reg [psum_bw*col-1:0] p_q = 0;
reg [bw*col-1:0] x_q = 0;
reg param_wr = 0;
reg [bw*col-1:0] param_d = 0;
wire [psum_bw*col-1:0] sfp_out;
wire [bw*col-1:0] code_out;

integer error = 0;
integer checks = 0;
integer seed = 284;
integer l, t, n;

reg [psum_bw-1:0] model [0:col-1];   // expected accumulator per lane
reg [psum_bw*col-1:0] word;
integer high_total [0:col-1];        // ACC_SHL4 passes, before the shift
integer low_total  [0:col-1];        // ACC_RAW passes
integer v, range;
reg use_shl4;
reg [bw*col-1:0] codes;

// REQUANT constants, in the sfu_params word order (interfaces.md 7).
localparam MB = 16, BB = 32, SB = 6;
localparam NWORDS = ((MB + BB)*col + SB + bw*col - 1) / (bw*col);
reg [NWORDS*bw*col-1:0] tile;
reg signed [MB-1:0] rq_mult  [0:col-1];
reg signed [BB-1:0] rq_bias  [0:col-1];
reg [SB-1:0]        rq_shift;

// Independent model of requant_code() in software/qvgg/requant.py, in 64-bit
// arithmetic. Valid for shift <= 40, which is all this testbench drives.
function [bw-1:0] requant_model(input signed [63:0] a, input signed [63:0] mlt,
                                input signed [63:0] bia, input integer sh);
  reg signed [63:0] v, q, r, rem, half;
  begin
    v = a * mlt + bia;
    if (sh == 0) r = v;
    else begin
      q    = v >>> sh;
      rem  = v - (q <<< sh);
      half = 64'sd1 <<< (sh - 1);
      r    = (rem > half || (rem == half && q[0])) ? q + 1 : q;
    end
    requant_model = (r < 0) ? 0 : (r > 15) ? 15 : r[bw-1:0];
  end
endfunction

// Shift a whole tile of constants in, one bus word per cycle, word 0 first.
task load_tile;
  integer k;
  begin
    tile = 0;
    for (k=0; k<col; k=k+1) begin
      tile[MB*k +: MB]          = rq_mult[k];
      tile[MB*col + BB*k +: BB] = rq_bias[k];
    end
    tile[(MB+BB)*col +: SB] = rq_shift;
    param_wr = 1;
    for (k=0; k<NWORDS; k=k+1) begin
      param_d = tile[bw*col*k +: bw*col];
      @(negedge clk);
    end
    param_wr = 0;
    param_d = 32'hDEAD_BEEF;
  end
endtask

task check_requant(input [8*24-1:0] name);
  integer k;
  begin
    for (k=0; k<col; k=k+1)
      codes[bw*k +: bw] = requant_model($signed(model[k]), rq_mult[k], rq_bias[k], rq_shift);
    check_codes(name, codes);
  end
endtask

// REQUANT latency is 2: one accumulate, then the code of the PREVIOUS sum in the
// first cycle (the pipeline register still holds it), the new code in the second
// cycle, and the same code in the third with acc low. Checking all three pins the
// latency exactly.
task requant_step(input [psum_bw*col-1:0] d, input [8*24-1:0] name);
  integer k;
  reg [bw*col-1:0] before;
  begin
    for (k=0; k<col; k=k+1)
      before[bw*k +: bw] = requant_model($signed(model[k]), rq_mult[k], rq_bias[k], rq_shift);
    accumulate(d);
    check_codes("requant cycle 1", before);
    @(negedge clk);
    check_requant(name);
    @(negedge clk);
    check_requant("requant hold");
  end
endtask


// REQUANT_MAXPOOL window: 4 pixels of `npx` words each. The first read of pixels 1..3 runs
// under REQUANT_MAXPOOL (fold, restart the sum), every other read under REQUANT, the cycles
// after the last read under REQUANT_MAXPOOL. pix_sum holds each pixel's lane sums.
reg signed [psum_bw-1:0] pix_sum [0:3][0:col-1];
reg [bw*col-1:0] first3, full4, maxcodes;
integer npx;
task rqmax_window(input integer words_per_pixel, input integer lo, input integer span,
                  input [8*24-1:0] name);
  integer px, w, k, c, m3, m4;
  reg signed [psum_bw-1:0] val;
  begin
    for (px=0; px<4; px=px+1)
      for (k=0; k<col; k=k+1) pix_sum[px][k] = 0;
    for (px=0; px<4; px=px+1)
      for (w=0; w<words_per_pixel; w=w+1) begin
        for (k=0; k<col; k=k+1) begin
          val = lo + ($random(seed) & 32'h7fffffff) % span;
          word[psum_bw*k +: psum_bw] = val;
          pix_sum[px][k] = pix_sum[px][k] + val;
        end
        sfu_op = (px > 0 && w == 0) ? `SFU_OP_REQUANT_MAXPOOL : `SFU_OP_REQUANT;
        acc = 1;
        p_q = word;
        @(negedge clk);
      end
    acc = 0;
    sfu_op = `SFU_OP_REQUANT_MAXPOOL;
    for (k=0; k<col; k=k+1) begin
      m3 = pix_sum[0][k];
      for (px=1; px<3; px=px+1) if (pix_sum[px][k] > m3) m3 = pix_sum[px][k];
      m4 = (pix_sum[3][k] > m3) ? pix_sum[3][k] : m3;
      first3[bw*k +: bw] = requant_model(m3, rq_mult[k], rq_bias[k], rq_shift);
      full4[bw*k +: bw]  = requant_model(m4, rq_mult[k], rq_bias[k], rq_shift);
      maxcodes[bw*k +: bw] = 0;
      for (px=0; px<4; px=px+1) begin
        c = requant_model(pix_sum[px][k], rq_mult[k], rq_bias[k], rq_shift);
        if (c > maxcodes[bw*k +: bw]) maxcodes[bw*k +: bw] = c;
      end
      model[k] = pix_sum[3][k];          // sum keeps the last pixel's sum
    end
    // cycle 1 after the last acc: the fold; cycle 2: the code of the max over pixels 0..2
    // (the multiply-add register still holds the pre-fold best); cycle 3: the full max.
    @(negedge clk);
    check_codes("rqmax cycle 2", first3);
    @(negedge clk);
    check_codes(name, full4);
    @(negedge clk);
    check_codes("rqmax hold", full4);
  end
endtask

localparam [psum_bw-1:0] MAX_POS = {1'b0, {(psum_bw-1){1'b1}}};
localparam [psum_bw-1:0] MIN_NEG = {1'b1, {(psum_bw-1){1'b0}}};

sfu #(.bw(bw), .psum_bw(psum_bw), .col(col)) dut (
        .clk(clk), .reset(reset),
        .acc(acc), .sfu_op(sfu_op),
        .p_q(p_q), .x_q(x_q),
        .param_wr(param_wr), .param_d(param_d),
        .sfp_out(sfp_out), .code_out(code_out));

always #0.5 clk = ~clk;

task clear_sums;
  integer k;
  begin
    reset = 1;
    @(negedge clk);
    reset = 0;
    for (k=0; k<col; k=k+1) model[k] = 0;
  end
endtask

// One accumulate cycle. Returns at the next negedge with acc low, which is the
// first cycle after this accumulate.
task accumulate(input [psum_bw*col-1:0] d);
  integer k;
  begin
    acc = 1;
    p_q = d;
    @(negedge clk);
    acc = 0;
    for (k=0; k<col; k=k+1)
      model[k] = model[k] + (d[psum_bw*k +: psum_bw] << ((sfu_op == `SFU_OP_ACC_SHL4) ? 4 : 0));
  end
endtask

// One max-pool cycle on an xmem word.
task pool(input [bw*col-1:0] d);
  begin
    sfu_op = `SFU_OP_MAXPOOL;
    acc = 1;
    x_q = d;
    @(negedge clk);
    acc = 0;
  end
endtask

// code_out and the zero-extended sfp_out must both carry the expected codes.
task check_codes(input [8*24-1:0] name, input [bw*col-1:0] expected);
  integer k;
  begin
    #0;
    for (k=0; k<col; k=k+1) begin
      checks = checks + 2;
      if (code_out[bw*k +: bw] !== expected[bw*k +: bw]) begin
        error = error + 1;
        $display("MISMATCH %0s code_out lane %0d: got %h expected %h",
                 name, k, code_out[bw*k +: bw], expected[bw*k +: bw]);
      end
      if (sfp_out[psum_bw*k +: psum_bw] !== {{(psum_bw-bw){1'b0}}, expected[bw*k +: bw]}) begin
        error = error + 1;
        $display("MISMATCH %0s sfp_out lane %0d: got %h", name, k, sfp_out[psum_bw*k +: psum_bw]);
      end
    end
  end
endtask

// Y0 = 16*H + L, compared against totals kept as plain integers.
task check_y0(input [8*24-1:0] name);
  integer k, expected;
  reg signed [psum_bw-1:0] got;
  begin
    #0;
    for (k=0; k<col; k=k+1) begin
      expected = 16*high_total[k] + low_total[k];
      got = sfp_out[psum_bw*k +: psum_bw];
      checks = checks + 1;
      if (got !== expected[psum_bw-1:0] || got != expected) begin
        error = error + 1;
        $display("MISMATCH %0s lane %0d: got %0d expected 16*%0d + %0d = %0d",
                 name, k, got, high_total[k], low_total[k], expected);
      end
    end
  end
endtask

task check(input [8*24-1:0] name);
  integer k;
  reg [psum_bw-1:0] expected, got;
  begin
    #0;
    for (k=0; k<col; k=k+1) begin
      expected = model[k];
      if (sfu_op == `SFU_OP_ACC_RELU && model[k][psum_bw-1]) expected = 0;
      got = sfp_out[psum_bw*k +: psum_bw];
      checks = checks + 1;
      if (got !== expected) begin
        error = error + 1;
        $display("MISMATCH %0s lane %0d: got %h expected %h", name, k, got, expected);
      end
    end
  end
endtask

// Check the same accumulator through both output modes.
task check_both(input [8*24-1:0] name);
  reg [2:0] saved;
  begin
    saved = sfu_op;
    sfu_op = `SFU_OP_ACC_RELU; check(name);
    sfu_op = `SFU_OP_ACC_RAW;  check(name);
    sfu_op = saved;
    #0;
  end
endtask

initial begin
  $dumpfile("sfu_tb.vcd");
  $dumpvars(0, sfu_tb);
  for (l=0; l<col; l=l+1) model[l] = 0;
  repeat (4) @(negedge clk);
  reset = 0;
  check_both("after reset");

  // 1. Nine accumulates with mixed-sign lanes, as in the course flow.
  for (t=0; t<9; t=t+1) begin
    for (l=0; l<col; l=l+1)
      word[psum_bw*l +: psum_bw] = (l % 2) ? -(t+1)*(l+1)*3 : (t+1)*(l+1)*3;
    accumulate(word);
  end
  check_both("nine accumulates");

  // 2. Hold: acc low, p_q changing, sums must not move.
  for (t=0; t<3; t=t+1) begin
    p_q = {col{MAX_POS}};
    @(negedge clk);
    check_both("hold");
  end

  // 3. Reset clears, and wins over a simultaneous acc.
  acc = 1; p_q = {col{MAX_POS}};
  clear_sums;
  acc = 0;
  check_both("reset over acc");

  // 4. Small negative, zero and positive totals around the ReLU boundary.
  for (l=0; l<col; l=l+1)
    word[psum_bw*l +: psum_bw] = (l % 3 == 0) ? -1 : (l % 3 == 1) ? 0 : 1;
  accumulate(word);
  check_both("relu boundary");
  clear_sums;

  // 5. Largest and most negative totals that fit psum_bw.
  for (l=0; l<col; l=l+1)
    word[psum_bw*l +: psum_bw] = (l % 2) ? MIN_NEG : MAX_POS;
  accumulate(word);
  check_both("extremes");
  clear_sums;

  // 6. Lanes are independent.
  for (n=0; n<col; n=n+1) begin
    word = 0;
    word[psum_bw*n +: psum_bw] = -5;
    accumulate(word);
    check_both("single lane");
    clear_sums;
  end

  // 7. Random kernels: nine words per output, each lane within one WS pass (+-960).
  for (n=0; n<200; n=n+1) begin
    for (t=0; t<9; t=t+1) begin
      for (l=0; l<col; l=l+1)
        word[psum_bw*l +: psum_bw] = $random(seed) % 961;
      accumulate(word);
    end
    check_both("random");
    clear_sums;
  end

  // 8. Part 2: Y0 = 16*H + L, with negative weights. Even rounds run all ACC_SHL4
  //    words then all ACC_RAW words (the 15.1 sequence). Odd rounds interleave them,
  //    which proves changing sfu_op keeps the sums. Round 0 and 1 use full-scale
  //    negative and positive lanes. The range keeps |Y0| inside psum_bw.
  range = (psum_bw >= 24) ? 960 : 200;
  for (n=0; n<200; n=n+1) begin
    for (l=0; l<col; l=l+1) begin high_total[l] = 0; low_total[l] = 0; end
    for (t=0; t<18; t=t+1) begin
      use_shl4 = (n % 2) ? (t % 2) : (t < 9);
      sfu_op = use_shl4 ? `SFU_OP_ACC_SHL4 : `SFU_OP_ACC_RAW;
      for (l=0; l<col; l=l+1) begin
        if (n < 2) v = (l % 2) ? range : -range;
        else       v = $random(seed) % (range + 1);
        word[psum_bw*l +: psum_bw] = v;
        if (use_shl4) high_total[l] = high_total[l] + v;
        else          low_total[l]  = low_total[l]  + v;
      end
      accumulate(word);
    end
    sfu_op = `SFU_OP_ACC_RAW;
    check_y0("y0 16H+L");
    check_both("y0 model");
    clear_sums;
  end
  sfu_op = `SFU_OP_ACC_RELU;

  // 9. Max-pool: a 2x2 window is four words, compared lane-wise as unsigned codes.
  pool(32'h1234_5678);
  check_codes("pool word 0", 32'h1234_5678);
  pool(32'hF000_0009);
  check_codes("pool word 1", 32'hF234_5679);
  pool(32'h0A0B_0C0D);
  check_codes("pool word 2", 32'hFA3B_5C7D);
  pool(32'h8181_8181);
  check_codes("pool word 3", 32'hFA8B_8C8D);

  // Holds with acc low, whatever x_q does.
  x_q = 32'hFFFF_FFFF;
  @(negedge clk);
  check_codes("pool hold", 32'hFA8B_8C8D);

  // Accumulating in another op must not update the running max.
  sfu_op = `SFU_OP_ACC_RAW;
  word = 0;
  accumulate(word);
  sfu_op = `SFU_OP_MAXPOOL;
  check_codes("pool after raw acc", 32'hFA8B_8C8D);

  // Reset clears the max.
  clear_sums;
  check_codes("pool reset", 32'h0000_0000);

  // Random windows against a lane-wise model.
  for (n=0; n<200; n=n+1) begin
    codes = 0;
    for (t=0; t<4; t=t+1) begin
      x_q = $random(seed);
      for (l=0; l<col; l=l+1)
        if (x_q[bw*l +: bw] > codes[bw*l +: bw]) codes[bw*l +: bw] = x_q[bw*l +: bw];
      pool(x_q);
    end
    check_codes("pool random", codes);
    clear_sums;
  end

  // Max-pool must leave the accumulators alone, and vice versa.
  sfu_op = `SFU_OP_ACC_RAW;
  word = {col{{{(psum_bw-3){1'b1}}, 3'b011}}};   // -5 in every lane
  accumulate(word);
  pool(32'hFFFF_FFFF);
  sfu_op = `SFU_OP_ACC_RAW;
  check_both("sum survives pool");
  clear_sums;
  sfu_op = `SFU_OP_ACC_RELU;

  // 10. REQUANT, constants loaded through param_wr in the documented word order.
  //     Directed tile first: M = 1, B = 0, S = 1 gives sum/2 rounded half to even.
  for (l=0; l<col; l=l+1) begin rq_mult[l] = 1; rq_bias[l] = 0; end
  rq_shift = 1;
  load_tile;
  sfu_op = `SFU_OP_REQUANT;
  word = 0;
  word[psum_bw*0 +: psum_bw] = 5;     //  2.5 -> 2
  word[psum_bw*1 +: psum_bw] = 7;     //  3.5 -> 4
  word[psum_bw*2 +: psum_bw] = -1;    // -0.5 -> 0
  word[psum_bw*3 +: psum_bw] = -3;    // -1.5 -> -2 -> 0
  word[psum_bw*4 +: psum_bw] = 31;    // 15.5 -> 16 -> 15
  word[psum_bw*5 +: psum_bw] = 29;    // 14.5 -> 14
  word[psum_bw*6 +: psum_bw] = 1;     //  0.5 -> 0
  word[psum_bw*7 +: psum_bw] = 3;     //  1.5 -> 2
  requant_step(word, "requant ties model");
  check_codes("requant ties", 32'h20EF_0042);
  clear_sums;

  // Distinct constants per lane, to catch a wrong word order or lane swap.
  for (l=0; l<col; l=l+1) begin rq_mult[l] = l + 1; rq_bias[l] = 16*l; end
  rq_shift = 4;
  load_tile;
  sfu_op = `SFU_OP_REQUANT;
  word = {col{{{(psum_bw-3){1'b0}}, 3'd2}}};   // sum 2 in every lane
  requant_step(word, "requant per lane");     // code_l = round((2(l+1) + 16l)/16)
  // The constants survive reset; the sums do not. The code follows one cycle later.
  clear_sums;
  @(negedge clk);
  check_requant("requant after reset");
  requant_step(word, "requant reloaded sum");
  clear_sums;

  // Random tiles: nine accumulates each, scaled so the codes span 0..15 and both clamps.
  for (n=0; n<100; n=n+1) begin
    rq_shift = 8 + ($random(seed) & 15);
    for (l=0; l<col; l=l+1) begin
      rq_mult[l] = $random(seed) % 32768;
      rq_bias[l] = $random(seed) % (1 << (rq_shift + 4));
    end
    load_tile;
    sfu_op = `SFU_OP_REQUANT;
    for (t=0; t<9; t=t+1) begin
      for (l=0; l<col; l=l+1)
        word[psum_bw*l +: psum_bw] = $random(seed) % 961;
      requant_step(word, "requant random");
    end
    clear_sums;
  end
  sfu_op = `SFU_OP_ACC_RELU;

  // 11. REQUANT_MAXPOOL: requantize + 2x2 max-pool in one window, 1, 3 and 9 words per
  //     pixel (OS and WS windows), signed sums around zero, ties included. With every
  //     M_c >= 0 the code also equals the max of the four pixel codes.
  for (n=0; n<60; n=n+1) begin
    rq_shift = 4 + ($random(seed) & 7);
    for (l=0; l<col; l=l+1) begin
      rq_mult[l] = (n < 40) ? (($random(seed) & 32'h7fffffff) % 64) : ($random(seed) % 64);
      rq_bias[l] = $random(seed) % (1 << (rq_shift + 3));
    end
    load_tile;
    npx = (n % 3 == 0) ? 1 : (n % 3 == 1) ? 3 : 9;
    clear_sums;
    rqmax_window(npx, -40, (n % 5 == 0) ? 3 : 81, "rqmax");
    if (n < 40) check_codes("rqmax = max of codes", maxcodes);
    // An ordinary REQUANT right after it, without a reset: it reads the sum (the last
    // pixel's sum plus the new word), never the leftover running max.
    sfu_op = `SFU_OP_REQUANT;
    for (l=0; l<col; l=l+1) word[psum_bw*l +: psum_bw] = $random(seed) % 50;
    requant_step(word, "requant after rqmax");
    // Across a reset: a plain REQUANT window, then a REQUANT_MAXPOOL window whose sums
    // are all below the previous window's max (a running max that survived the reset
    // would show).
    clear_sums;
    requant_step(word, "requant after reset");
    clear_sums;
    rqmax_window(npx, -60, 20, "rqmax after reset");
  end
  clear_sums;
  sfu_op = `SFU_OP_ACC_RELU;

  $display("sfu_tb: psum_bw=%0d, %0d checks, %0d errors", psum_bw, checks, error);
  if (error == 0) $display("TB_PASS sfu_tb");
  else            $display("TB_FAIL sfu_tb");
  $finish;
end

endmodule
