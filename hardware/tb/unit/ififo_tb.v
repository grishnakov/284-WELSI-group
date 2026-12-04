// ififo_tb.v : unit test for the north weight FIFO.                  OWNER: Part D
// Print TB_PASS ififo_tb or TB_FAIL ififo_tb at the end.
`timescale 1ns/1ps

module ififo_tb;

parameter bw = 4;
parameter col = 8;

reg clk = 0;
reg reset = 1;
reg rd = 0;
reg wr = 0;
reg [col*bw-1:0] in = 0;
wire [col*bw-1:0] out;
wire o_full, o_ready, o_empty;

integer error = 0;
integer k;

// Reference data: 128 random words. Words 0..63 are used for the fill/drain test,
// words 64..79 for the simultaneous rd/wr test.
reg [col*bw-1:0] exp [0:127];

ififo #(.col(col), .bw(bw)) dut (
        .clk(clk), .reset(reset),
        .in(in), .out(out), .rd(rd), .wr(wr),
        .o_full(o_full), .o_ready(o_ready), .o_empty(o_empty));

always #0.5 clk = ~clk;

// All stimulus is driven at negedge and all checks are sampled at negedge, so
// every value seen is the settled result of the previous posedge.

task fail(input [255:0] msg);
  begin
    error = error + 1;
    if (error <= 20) $display("ERROR @%0t: %0s", $time, msg);
  end
endtask

task check_flags(input e, input f, input r, input [255:0] msg);
  begin
    if (o_empty !== e) fail({msg, " o_empty"});
    if (o_full  !== f) fail({msg, " o_full"});
    if (o_ready !== r) fail({msg, " o_ready"});
  end
endtask

task check_out_zero(input [255:0] msg);
  begin
    if (out !== {(col*bw){1'b0}}) begin
      error = error + 1;
      if (error <= 20) $display("ERROR @%0t: %0s out=%h (expected 0)", $time, msg, out);
    end
  end
endtask

// Push one word. Back-to-back calls give back-to-back writes.
task write_word(input [col*bw-1:0] data);
  begin
    wr = 1;
    in = data;
    @(negedge clk);
    wr = 0;
  end
endtask

// Assert rd for n cycles starting now. Column c must show word base+j in the
// cycle (c+1+j) after rd is first asserted (column 0 is one cycle behind rd,
// column c is c cycles behind column 0), and 0 at all other times.
// Optionally writes nw words (wbase..) on consecutive cycles from the same start.
task read_stream(input integer base, input integer n,
                 input integer wbase, input integer nw);
  integer t, c;
  reg [col*bw-1:0] word;
  reg [bw-1:0] lane, want;
  begin
    rd = 1;
    if (nw > 0) begin wr = 1; in = exp[wbase]; end
    for (t = 1; t <= n + col; t = t + 1) begin
      @(negedge clk);
      if (t == n) rd = 0;
      if (t < nw) begin wr = 1; in = exp[wbase + t]; end
      else        wr = 0;
      for (c = 0; c < col; c = c + 1) begin
        lane = out[c*bw +: bw];
        if (t >= c+1 && t <= c+n) begin
          word = exp[base + t - c - 1];
          want = word[c*bw +: bw];
        end else begin
          want = {bw{1'b0}};
        end
        if (lane !== want) begin
          error = error + 1;
          if (error <= 20)
            $display("ERROR @%0t: col %0d t=%0d out=%h expected %h", $time, c, t, lane, want);
        end
      end
    end
    rd = 0;
    wr = 0;
  end
endtask

initial begin
  $dumpfile("ififo_tb.vcd");
  $dumpvars(0, ififo_tb);

  for (k = 0; k < 128; k = k + 1) exp[k] = $random;

  repeat (4) @(negedge clk);
  reset = 0;
  @(negedge clk);

  // ---- 3. Never written since reset: out is 0 (WS seed), even if rd toggles ----
  check_flags(1, 0, 1, "after reset");
  check_out_zero("idle after reset");
  rd = 1;
  repeat (12) begin
    @(negedge clk);
    check_out_zero("rd on empty FIFO");
    check_flags(1, 0, 1, "rd on empty FIFO");
  end
  rd = 0;
  repeat (col + 2) @(negedge clk);   // let the skew pipeline drain
  check_out_zero("after empty rd");

  // ---- 2. Flags while filling: empty, 1 entry, 63, 64 ----
  write_word(exp[0]);
  check_flags(0, 0, 1, "1 entry");
  check_out_zero("1 entry, no rd");   // head is hidden until it is popped
  for (k = 1; k < 63; k = k + 1) write_word(exp[k]);
  check_flags(0, 0, 1, "63 entries");
  write_word(exp[63]);
  check_flags(0, 1, 0, "64 entries");
  check_out_zero("full, no rd");

  // ---- 1. Read all 64 back: order and per-column skew ----
  read_stream(0, 64, 0, 0);
  check_flags(1, 0, 1, "after drain");
  check_out_zero("after drain");

  // Flags as the FIFO empties (pointers have now wrapped past 64)
  repeat (3) @(negedge clk);
  check_flags(1, 0, 1, "idle after drain");

  // ---- 4. Simultaneous rd and wr ----
  // Preload 8 words, then read 16 while writing 8 more in the same cycles.
  for (k = 64; k < 72; k = k + 1) write_word(exp[k]);
  check_flags(0, 0, 1, "preload 8");
  read_stream(64, 16, 72, 8);
  check_flags(1, 0, 1, "after simultaneous");
  check_out_zero("after simultaneous");

  // ---- Reset mid-use: clears state ----
  write_word(exp[0]);
  write_word(exp[1]);
  reset = 1;
  repeat (2) @(negedge clk);
  reset = 0;
  @(negedge clk);
  check_flags(1, 0, 1, "after second reset");
  check_out_zero("after second reset");

  if (error == 0) $display("TB_PASS ififo_tb");
  else            $display("TB_FAIL ififo_tb (%0d errors)", error);
  $finish;
end

// Watchdog
initial begin
  #5000;
  $display("TB_FAIL ififo_tb (timeout)");
  $finish;
end

endmodule