// ofifo_tb.v : unit test for the result FIFO.                        OWNER: Part D
// Prints TB_PASS ofifo_tb or TB_FAIL ofifo_tb at the end.
// Run both widths:  iverilog -g2012 ofifo_tb.v ofifo.v fifo_depth64.v ...
//                   iverilog -g2012 -DPSUM_BW=24 ofifo_tb.v ofifo.v ...
//
// DUT timing: rd is registered inside ofifo, so a pop happens one cycle after rd.
// rd high at negedge N(i) -> vector i is on `out` at N(i+1), popped at the next edge.
//
// Two layers of checking:
//   * check_state (every cycle): flags and the head of every non-empty column are
//     compared with a cycle-accurate reference model (per-column queues, writes
//     gated by full, pops one cycle after rd).
//   * explicit checks (gold vectors): WS/OS fill then read back, vector order and
//     o_valid timing, independent of the model's pop logic.
`timescale 1ns/1ps

module ofifo_tb;

`ifndef PSUM_BW
`define PSUM_BW 16
`endif
parameter bw = `PSUM_BW;   // instantiated with psum_bw in the core
parameter col = 8;
localparam MD = 256; // model ring size per column (> FIFO depth of 64)

reg clk = 0;
reg reset = 1;
reg rd = 0;
reg [col-1:0] wr = 0;
reg [col*bw-1:0] in = 0;
wire [col*bw-1:0] out;
wire o_full, o_ready, o_valid, o_empty;

integer error = 0;
integer k;
reg [col*bw-1:0] v;
reg [col*bw-1:0] gold [0:63];

// Reference model
reg [bw-1:0] mem [0:col*MD-1];
integer hp [0:col-1];
integer tp [0:col-1];
reg rd_en_m;

ofifo #(.col(col), .bw(bw)) dut (
        .clk(clk), .reset(reset),
        .in(in), .out(out), .rd(rd), .wr(wr),
        .o_full(o_full), .o_ready(o_ready),
        .o_valid(o_valid), .o_empty(o_empty));

always #0.5 clk = ~clk;

// ---------------------------------------------------------------- helpers
task err(input [8*40-1:0] msg);
  begin
    error = error + 1;
    if (error <= 30) $display("ERROR @%0t: %0s", $time, msg);
  end
endtask

task rndvec(output [col*bw-1:0] x);
  integer c;
  begin
    x = 0;
    for (c = 0; c < col; c = c + 1) x[c*bw +: bw] = $random;
  end
endtask

task model_reset;
  integer c;
  begin
    for (c = 0; c < col; c = c + 1) begin hp[c] = 0; tp[c] = 0; end
    rd_en_m = 0;
  end
endtask

task do_reset;
  begin
    reset = 1; wr = 0; rd = 0;
    repeat (3) @(negedge clk);
    reset = 0;
    model_reset;
    @(negedge clk);
  end
endtask

// Compare DUT with the model at the current negedge.
task check_state;
  integer c, n;
  reg any_full, all_empty, all_valid;
  reg [bw-1:0] want, lane;
  begin
    any_full = 0; all_empty = 1; all_valid = 1;
    for (c = 0; c < col; c = c + 1) begin
      n = tp[c] - hp[c];
      if (n == 64) any_full = 1;
      if (n != 0)  all_empty = 0;
      if (n == 0)  all_valid = 0;
      if (n > 0) begin
        want = mem[c*MD + (hp[c] % MD)];
        lane = out[c*bw +: bw];
        if (lane !== want) begin
          error = error + 1;
          if (error <= 30)
            $display("ERROR @%0t: col %0d head=%h expected %h", $time, c, lane, want);
        end
      end
    end
    if (o_full  !== any_full || o_ready !== ~any_full ||
        o_valid !== all_valid || o_empty !== all_empty) begin
      error = error + 1;
      if (error <= 30)
        $display("ERROR @%0t: flags full=%b ready=%b valid=%b empty=%b, expected %b %b %b %b",
                 $time, o_full, o_ready, o_valid, o_empty,
                 any_full, ~any_full, all_valid, all_empty);
    end
  end
endtask

// One clock cycle: check, drive wr/in/rd, advance the model to the next edge.
task cycle(input [col-1:0] w, input [col*bw-1:0] d, input r);
  integer c, n;
  reg do_push, do_pop;
  begin
    check_state;
    wr = w; in = d; rd = r;
    for (c = 0; c < col; c = c + 1) begin
      n = tp[c] - hp[c];
      do_push = w[c] && (n < 64);
      do_pop  = rd_en_m && (n > 0);
      if (do_push) begin
        mem[c*MD + (tp[c] % MD)] = d[c*bw +: bw];
        tp[c] = tp[c] + 1;
      end
      if (do_pop) hp[c] = hp[c] + 1;
    end
    rd_en_m = r;
    @(negedge clk);
  end
endtask

task idle(input integer n);
  reg [col*bw-1:0] x;
  integer i;
  begin
    for (i = 0; i < n; i = i + 1) begin rndvec(x); cycle(0, x, 0); end
  end
endtask

// Hold rd for n cycles (model-checked), then let the last pops land.
task rd_n(input integer n);
  reg [col*bw-1:0] x;
  integer i;
  begin
    for (i = 0; i < n; i = i + 1) begin rndvec(x); cycle(0, x, 1); end
    idle(2);
  end
endtask

// WS pattern: column c is written one cycle after column c-1, nvec vectors.
// o_valid must rise exactly when the last column gets its first entry.
task ws_write(input integer nvec);
  integer t, c, j;
  reg [col-1:0] w;
  reg [col*bw-1:0] x;
  begin
    for (t = 0; t < nvec + col - 1; t = t + 1) begin
      w = 0; rndvec(x);
      for (c = 0; c < col; c = c + 1) begin
        j = t - c;
        if (j >= 0 && j < nvec) begin
          w[c] = 1;
          gold[j][c*bw +: bw] = x[c*bw +: bw];
        end
      end
      cycle(w, x, 0);
      if (o_valid !== (t >= col-1)) err("o_valid timing during WS fill");
      if (o_empty !== 1'b0)         err("o_empty during WS fill");
    end
  end
endtask

// OS drain pattern: all columns written together, nvec cycles.
task os_write(input integer nvec);
  integer j;
  reg [col*bw-1:0] x;
  begin
    for (j = 0; j < nvec; j = j + 1) begin
      rndvec(x);
      gold[j] = x;
      cycle({col{1'b1}}, x, 0);
    end
  end
endtask

// Read n vectors back to back and compare each whole vector with gold[i].
task read_gold(input integer n);
  integer i;
  reg [col*bw-1:0] x;
  begin
    for (i = 0; i < n; i = i + 1) begin
      rndvec(x);
      cycle(0, x, 1);
      if (out !== gold[i]) begin
        error = error + 1;
        if (error <= 30)
          $display("ERROR @%0t: vector %0d out=%h expected %h", $time, i, out, gold[i]);
      end
    end
    idle(2);
  end
endtask

task expect_flags(input f, input r, input va, input e, input [8*40-1:0] msg);
  begin
    if (o_full !== f || o_ready !== r || o_valid !== va || o_empty !== e) begin
      error = error + 1;
      if (error <= 30)
        $display("ERROR @%0t: %0s flags full=%b ready=%b valid=%b empty=%b, expected %b %b %b %b",
                 $time, msg, o_full, o_ready, o_valid, o_empty, f, r, va, e);
    end
  end
endtask

// ---------------------------------------------------------------- tests
initial begin
  $dumpfile("ofifo_tb.vcd");
  $dumpvars(0, ofifo_tb);
  model_reset;
  do_reset;

  // A. After reset: empty, ready, not valid.
  idle(2);
  expect_flags(0, 1, 0, 1, "after reset");

  // 1+2. WS pattern, 36 vectors: column skew on write, o_valid timing, whole
  //      vectors back in order.
  ws_write(36);
  expect_flags(0, 1, 1, 0, "WS filled");
  read_gold(36);
  expect_flags(0, 1, 0, 1, "WS drained");

  // 3. OS drain pattern: all columns together for 8 cycles.
  os_write(8);
  expect_flags(0, 1, 1, 0, "OS filled");
  read_gold(8);
  expect_flags(0, 1, 0, 1, "OS drained");

  // 4. Full at 64 vectors; extra writes while full are dropped; order intact
  //    (pointers have wrapped past 64 by now); empty after the last read.
  os_write(64);
  idle(1);
  expect_flags(1, 0, 1, 0, "64 vectors");
  for (k = 0; k < 3; k = k + 1) begin rndvec(v); cycle({col{1'b1}}, v, 0); end
  expect_flags(1, 0, 1, 0, "write while full");
  read_gold(64);
  expect_flags(0, 1, 0, 1, "64 drained");

  // 5. Columns fill independently: only column 3 reaches 64 (and gets 2 dropped
  //    writes), column 5 gets 2 entries. Any-full drives o_full/o_ready;
  //    o_valid stays low and o_empty stays low.
  do_reset;
  for (k = 0; k < 66; k = k + 1) begin rndvec(v); cycle(1 << 3, v, 0); end
  for (k = 0; k < 2;  k = k + 1) begin rndvec(v); cycle(1 << 5, v, 0); end
  idle(1);
  expect_flags(1, 0, 0, 0, "one column full");
  rd_n(64);                            // pops every column that has data
  expect_flags(0, 1, 0, 1, "uneven drained");

  // 6. Simultaneous rd and wr: preload 8, read 16 while writing 8 more.
  do_reset;
  os_write(8);
  for (k = 0; k < 16; k = k + 1) begin
    rndvec(v);
    cycle((k < 8) ? {col{1'b1}} : {col{1'b0}}, v, 1);
  end
  idle(3);
  expect_flags(0, 1, 0, 1, "after simultaneous");

  // 7. rd on an empty FIFO changes nothing; later data is intact.
  do_reset;
  for (k = 0; k < 12; k = k + 1) begin rndvec(v); cycle(0, v, 1); end
  idle(3);
  expect_flags(0, 1, 0, 1, "rd on empty");
  os_write(4);
  read_gold(4);
  expect_flags(0, 1, 0, 1, "after empty rd");

  // 8. Reset with a pop pending clears everything.
  os_write(5);
  rndvec(v); cycle(0, v, 1);           // rd_en is now pending
  do_reset;
  idle(2);
  expect_flags(0, 1, 0, 1, "after mid-use reset");
  os_write(2);
  read_gold(2);
  expect_flags(0, 1, 0, 1, "after reset reuse");

  if (error == 0) $display("TB_PASS ofifo_tb");
  else            $display("TB_FAIL ofifo_tb (%0d errors)", error);
  $finish;
end

// Watchdog
initial begin
  #30000;
  $display("TB_FAIL ofifo_tb (timeout)");
  $finish;
end

endmodule