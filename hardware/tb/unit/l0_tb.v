// l0_tb.v : unit test for the west-edge operand FIFO (l0).           OWNER: Part D
// Self-checking, no data file. Prints TB_PASS l0_tb or TB_FAIL l0_tb.
//
// Timing model used by every check (all stimulus and sampling at negedge):
//   rd raised before negedge N0. Row r pops entry j and shows it on `out` at
//   negedge N(r+1+j), i.e. row 0 is one cycle behind rd, row r is r cycles behind
//   row 0. L0 does not mask `out`, so rows are only checked inside that window.
`timescale 1ns/1ps

module l0_tb;

parameter bw  = 4;
parameter row = 8;
localparam DEPTH = 128;          // model entries per row (> FIFO depth of 64)

reg clk = 0;
reg reset = 1;
reg rd = 0;
reg wr = 0;
reg tr = 0;
reg [row*bw-1:0] in = 0;
wire [row*bw-1:0] out;
wire o_full, o_ready, o_empty;

integer error = 0;
integer k;
reg [row*bw-1:0] d;

// Reference model: entry e of row r is model[r*DEPTH+e]
reg [bw-1:0] model [0:row*DEPTH-1];
integer wcnt [0:row-1];          // entries pushed per row since reset
integer rptr;                    // entries popped per row since reset
integer trrow;                   // expected transposed target row

l0 #(.row(row), .bw(bw)) dut (
        .clk(clk), .reset(reset),
        .in(in), .out(out), .rd(rd), .wr(wr), .tr(tr),
        .o_full(o_full), .o_ready(o_ready), .o_empty(o_empty));

always #0.5 clk = ~clk;

// ---------------------------------------------------------------- helpers
task fail(input [8*40-1:0] msg);
  begin
    error = error + 1;
    if (error <= 30) $display("ERROR @%0t: %0s", $time, msg);
  end
endtask

task check_flags(input e, input f, input r, input [8*40-1:0] msg);
  begin
    if (o_empty !== e || o_full !== f || o_ready !== r) begin
      error = error + 1;
      if (error <= 30)
        $display("ERROR @%0t: %0s flags empty=%b full=%b ready=%b, expected %b %b %b",
                 $time, msg, o_empty, o_full, o_ready, e, f, r);
    end
  end
endtask

task rnd(output [row*bw-1:0] x);
  begin x = $random; end         // row*bw <= 32
endtask

task model_reset;
  integer r;
  begin
    for (r = 0; r < row; r = r + 1) wcnt[r] = 0;
    rptr = 0;
    trrow = 0;
  end
endtask

task do_reset;
  begin
    reset = 1; wr = 0; rd = 0; tr = 0;
    repeat (3) @(negedge clk);
    reset = 0;
    @(negedge clk);
    model_reset;
  end
endtask

// Normal write: row r gets lane r. drive_normal sets the inputs for the next
// posedge without advancing time (used inside read_stream).
task drive_normal(input [row*bw-1:0] data);
  integer r;
  begin
    tr = 0; wr = 1; in = data;
    for (r = 0; r < row; r = r + 1) begin
      model[r*DEPTH + wcnt[r]] = data[r*bw +: bw];
      wcnt[r] = wcnt[r] + 1;
    end
  end
endtask

task push_normal(input [row*bw-1:0] data);
  begin
    drive_normal(data);
    @(negedge clk);
    wr = 0;
  end
endtask

// Transposed write of one word. Checks o_ready is low for the 8 busy cycles and
// high again on the 9th (unless the next target row is full). With `junk` set, also pulses wr with other data while
// busy, which must be ignored. Returns at the cycle where the next wr may start.
task push_tr(input [row*bw-1:0] data, input junk);
  integer j, c;
  begin
    tr = 1; wr = 1; in = data;
    @(negedge clk);
    wr = 0;
    for (c = 1; c <= row; c = c + 1) begin
      if (o_ready !== 1'b0) fail("o_ready high during tr write");
      if (junk && c == 4) begin wr = 1; in = ~data; end
      else wr = 0;
      if (c < row) @(negedge clk);
    end
    wr = 0;
    @(negedge clk);
    for (j = 0; j < row; j = j + 1)
      model[trrow*DEPTH + wcnt[trrow] + j] = data[j*bw +: bw];
    wcnt[trrow] = wcnt[trrow] + row;
    trrow = (trrow + 1) % row;
    // Ready again unless the next target row is full (64 entries).
    if (o_ready !== (wcnt[trrow] < 64)) fail("o_ready wrong after tr write");
  end
endtask

// Assert rd for n cycles and check rows 0..nrows-1 against the model.
// Also pushes nw normal words on consecutive cycles from the same start.
task read_stream(input integer n, input integer nw, input integer nrows);
  integer t, c;
  reg [row*bw-1:0] wd;
  reg [bw-1:0] want, lane;
  begin
    tr = 0;
    rd = 1;
    if (nw > 0) begin rnd(wd); drive_normal(wd); end
    for (t = 1; t <= n + row; t = t + 1) begin
      @(negedge clk);
      if (t == n) rd = 0;
      if (t < nw) begin rnd(wd); drive_normal(wd); end
      else        wr = 0;
      for (c = 0; c < nrows; c = c + 1) begin
        if (t >= c+1 && t <= c+n) begin
          want = model[c*DEPTH + rptr + (t - c - 1)];
          lane = out[c*bw +: bw];
          if (lane !== want) begin
            error = error + 1;
            if (error <= 30)
              $display("ERROR @%0t: row %0d t=%0d out=%h expected %h", $time, c, t, lane, want);
          end
        end
      end
    end
    rd = 0; wr = 0;
    rptr = rptr + n;
  end
endtask

// ---------------------------------------------------------------- tests
initial begin
  $dumpfile("l0_tb.vcd");
  $dumpvars(0, l0_tb);
  model_reset;
  do_reset;

  // A. Idle behavior: empty, ready; rd on an empty FIFO changes nothing.
  check_flags(1, 0, 1, "after reset");
  rd = 1;
  repeat (12) begin @(negedge clk); check_flags(1, 0, 1, "rd on empty"); end
  rd = 0;
  repeat (row + 2) @(negedge clk);

  // B. Normal write: flags at 1, 63, 64 entries; order and row skew on readback.
  rnd(d); push_normal(d);
  check_flags(0, 0, 1, "1 entry");
  for (k = 1; k < 63; k = k + 1) begin rnd(d); push_normal(d); end
  check_flags(0, 0, 1, "63 entries");
  rnd(d); push_normal(d);
  check_flags(0, 1, 0, "64 entries");
  // A write while full must be dropped (model not updated).
  tr = 0; wr = 1; in = 32'hDEADBEEF;
  @(negedge clk);
  wr = 0;
  check_flags(0, 1, 0, "after write while full");
  read_stream(64, 0, row);
  check_flags(1, 0, 1, "drained");

  // C. Simultaneous rd and wr (pointers have wrapped past 64 by now).
  for (k = 0; k < 8; k = k + 1) begin rnd(d); push_normal(d); end
  check_flags(0, 0, 1, "preload 8");
  read_stream(16, 8, row);
  check_flags(1, 0, 1, "after simultaneous");

  // D. Transposed write: 8 words fill rows 0..7 with 8 entries each, lane 0 first.
  //    The third word also gets a junk wr pulse while busy, which must be ignored.
  do_reset;
  rnd(d); push_tr(d, 0);
  check_flags(0, 0, 1, "after 1 tr word");
  for (k = 1; k < row; k = k + 1) begin rnd(d); push_tr(d, k == 2); end
  read_stream(8, 0, row);
  check_flags(1, 0, 1, "tr drained");

  // E. Row counter wraps (16 words = 2 per row), then switch back to normal
  //    writes: rows hold 16 transposed entries followed by 2 normal ones.
  for (k = 0; k < 2*row; k = k + 1) begin rnd(d); push_tr(d, 0); end
  tr = 0;
  rnd(d); push_normal(d);
  rnd(d); push_normal(d);
  read_stream(2*row + 2, 0, row);
  check_flags(1, 0, 1, "tr+normal drained");

  // F. Fill every row to 64 with transposed writes. Full, not ready, and a
  //    further transposed write is dropped.
  do_reset;
  for (k = 0; k < 64; k = k + 1) begin rnd(d); push_tr(d, 0); end
  check_flags(0, 1, 0, "64 tr words");
  tr = 1; wr = 1; in = 32'hCAFEF00D;
  repeat (12) @(negedge clk);
  wr = 0;
  check_flags(0, 1, 0, "tr write while full");
  read_stream(64, 0, row);
  check_flags(1, 0, 1, "full tr drained");

  // G. Reset in the middle of a transposed write clears busy, the FIFOs and the
  //    row counter: the next transposed word must land in row 0 only.
  do_reset;
  for (k = 0; k < 3; k = k + 1) begin rnd(d); push_tr(d, 0); end
  rnd(d); tr = 1; wr = 1; in = d;
  @(negedge clk);
  wr = 0;
  repeat (3) @(negedge clk);
  reset = 1;
  repeat (2) @(negedge clk);
  reset = 0;
  @(negedge clk);
  model_reset;
  check_flags(1, 0, 1, "after reset mid-write");
  rnd(d); push_tr(d, 0);
  read_stream(8, 0, 1);               // row 0 only
  check_flags(1, 0, 1, "rows 1..7 empty");  // stale entries would keep this at 0

  if (error == 0) $display("TB_PASS l0_tb");
  else            $display("TB_FAIL l0_tb (%0d errors)", error);
  $finish;
end

// Watchdog
initial begin
  #40000;
  $display("TB_FAIL l0_tb (timeout)");
  $finish;
end

endmodule