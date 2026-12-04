// sram_tb.v : unit test for sram_w2048 (width-parameterized psum/xmem SRAM).
// Self-checking, random data, no input files. Prints TB_PASS sram_tb or TB_FAIL sram_tb.
// Run each width:  iverilog -g2012 -DSRAM_WIDTH=32|128|192 sram_tb.v sram_w2048.v
//
// DUT timing (what the compiler's schedule relies on):
//   * CEN and WEN are active low. One port: a cycle is a read OR a write.
//   * Read:  A is registered on the clock edge; Q = memory[registered address], so
//            the data appears one cycle after the read command and Q keeps showing
//            that address until the next read command.
//   * Write: memory[A] <= D on the edge. It does not change the registered read
//            address, so Q only changes if the written address is the held one.
//   * CEN = 1: nothing happens, whatever WEN, A and D do.
//
// Checking: every cycle, Q is compared with a reference model (memory contents +
// held read address). Directed tests add explicit golden-data checks that do not
// depend on the model.
`timescale 1ns/1ps

module sram_tb;

`ifndef SRAM_WIDTH
`define SRAM_WIDTH 32
`endif
parameter width = `SRAM_WIDTH;
parameter num   = 2048;
localparam addr_w = $clog2(num);

reg CLK = 0;
reg CEN = 1;
reg WEN = 1;
reg [addr_w-1:0] A = 0;
reg [width-1:0]  D = 0;
wire [width-1:0] Q;

integer error = 0;
integer i, j, n;

// Reference model
reg [width-1:0] mm  [0:num-1];
reg             wrt [0:num-1];    // address has been written
reg [addr_w-1:0] held;            // read address the SRAM is holding
reg              held_v;          // a read has happened

// Independent golden data for the directed tests
reg [width-1:0] gold [0:num-1];
reg [width-1:0] x, y, z;

sram_w2048 #(.width(width), .num(num)) dut (
        .CLK(CLK), .D(D), .Q(Q), .CEN(CEN), .WEN(WEN), .A(A));

always #1 CLK = ~CLK;

// ---------------------------------------------------------------- helpers
function [width-1:0] rnd;
  input dummy;
  integer k;
  reg [((width+31)/32)*32-1:0] t;
  begin
    t = 0;
    for (k = 0; k < width; k = k + 32) t[k +: 32] = $random;
    rnd = t[width-1:0];
  end
endfunction

function [addr_w-1:0] rnd_addr;
  input dummy;
  begin
    rnd_addr = {$random} % num;
  end
endfunction

task err(input [8*40-1:0] msg);
  begin
    error = error + 1;
    if (error <= 30) $display("ERROR @%0t: %0s", $time, msg);
  end
endtask

task expect_q(input [width-1:0] want, input [8*40-1:0] msg);
  begin
    if (Q !== want) begin
      error = error + 1;
      if (error <= 30) $display("ERROR @%0t: %0s Q=%h expected %h", $time, msg, Q, want);
    end
  end
endtask

// Model check, run at every negedge before new stimulus is driven.
task check_q;
  begin
    if (held_v && wrt[held]) begin
      if (Q !== mm[held]) begin
        error = error + 1;
        if (error <= 30)
          $display("ERROR @%0t: Q=%h expected %h (held addr %0d)", $time, Q, mm[held], held);
      end
    end
  end
endtask

// One cycle. Returns at the next negedge, where the result of this edge is visible.
task step(input cen, input wen, input [addr_w-1:0] a, input [width-1:0] d);
  begin
    check_q;
    CEN = cen; WEN = wen; A = a; D = d;
    if (!cen && wen)  begin held = a; held_v = 1; end
    if (!cen && !wen) begin mm[a] = d; wrt[a] = 1; end
    @(negedge CLK);
  end
endtask

task wr_a(input [addr_w-1:0] a, input [width-1:0] d);
  begin step(0, 0, a, d); end
endtask

task rd_a(input [addr_w-1:0] a);
  begin step(0, 1, a, rnd(0)); end
endtask

// Disabled cycle: random WEN, address and data, all of which must be ignored.
task idle;
  begin step(1, $random, rnd_addr(0), rnd(0)); end
endtask

// ---------------------------------------------------------------- tests
initial begin
  $dumpfile("sram_tb.vcd");
  $dumpvars(0, sram_tb);
  held_v = 0; held = 0;
  for (i = 0; i < num; i = i + 1) begin wrt[i] = 0; mm[i] = 0; end
  @(negedge CLK);

  // 1. Basic: write 64 random words, read them back one per cycle.
  //    A read command at cycle i gives its data at the next negedge.
  for (i = 0; i < 64; i = i + 1) begin gold[i] = rnd(0); wr_a(i, gold[i]); end
  for (i = 0; i < 64; i = i + 1) begin
    rd_a(i);
    expect_q(gold[i], "basic readback");
  end

  // 2. Boundary addresses: first, second, second-last, last.
  x = rnd(0); y = rnd(0); z = rnd(0);
  wr_a(0, x); wr_a(num-1, y); wr_a(1, z); wr_a(num-2, ~x);
  rd_a(0);     expect_q(x,  "addr 0");
  rd_a(num-1); expect_q(y,  "addr last");
  rd_a(1);     expect_q(z,  "addr 1");
  rd_a(num-2); expect_q(~x, "addr last-1");

  // 3. Data patterns at one address: 0, all ones, alternating, walking 1 and 0.
  wr_a(5, {width{1'b0}}); rd_a(5); expect_q({width{1'b0}}, "all zeros");
  wr_a(5, {width{1'b1}}); rd_a(5); expect_q({width{1'b1}}, "all ones");
  wr_a(5, {(width+1){2'b10}}); rd_a(5); expect_q({(width+1){2'b10}}, "1010 pattern");
  wr_a(5, {(width+1){2'b01}}); rd_a(5); expect_q({(width+1){2'b01}}, "0101 pattern");
  for (i = 0; i < width; i = i + 1) begin
    x = {width{1'b0}}; x[i] = 1'b1;
    wr_a(5, x);  rd_a(5); expect_q(x,  "walking 1");
    wr_a(5, ~x); rd_a(5); expect_q(~x, "walking 0");
  end

  // 4. Address aliasing: walking-one and walking-zero addresses, unique data.
  //    Every address-bit stuck or shorted to another would overwrite a neighbor.
  n = 0;
  gold[n] = rnd(0); wr_a(0, gold[n]); n = n + 1;
  gold[n] = rnd(0); wr_a(num-1, gold[n]); n = n + 1;
  for (j = 0; j < addr_w; j = j + 1) begin
    gold[n] = rnd(0); wr_a(1 << j, gold[n]); n = n + 1;
    gold[n] = rnd(0); wr_a((num-1) ^ (1 << j), gold[n]); n = n + 1;
  end
  rd_a(0);     expect_q(gold[0], "alias addr 0");
  rd_a(num-1); expect_q(gold[1], "alias addr last");
  for (j = 0; j < addr_w; j = j + 1) begin
    rd_a(1 << j);              expect_q(gold[2 + 2*j],     "alias walking-1 addr");
    rd_a((num-1) ^ (1 << j));  expect_q(gold[2 + 2*j + 1], "alias walking-0 addr");
  end

  // 5. Registered read address.
  //    Q holds the last read address while CEN is high, whatever A does, and a
  //    write to another address does not move it; a write to the held address
  //    shows up on Q.
  x = rnd(0); y = rnd(0); z = rnd(0);
  wr_a(100, x); wr_a(200, y);
  rd_a(100);                 expect_q(x, "read 100");
  step(1, 1, 200, rnd(0));   expect_q(x, "CEN high, read ignored");
  step(1, 1, 300, rnd(0));   expect_q(x, "Q holds");
  wr_a(200, z);              expect_q(x, "write elsewhere keeps Q");
  rd_a(200);                 expect_q(z, "read 200 after overwrite");
  wr_a(200, x);              expect_q(x, "write to held address");
  wr_a(100, y);              expect_q(x, "other write keeps Q again");
  rd_a(100);                 expect_q(y, "read 100 new data");

  // 6. Disabled cycles: no write with CEN = 1 (WEN low), no read-address update
  //    with CEN = 1 (WEN high), and D toggling is ignored.
  x = rnd(0); y = rnd(0);
  wr_a(400, x); wr_a(401, y);
  step(1, 0, 400, ~x);       // write disabled
  step(1, 0, 400, rnd(0));
  rd_a(400);                 expect_q(x, "disabled write ignored");
  step(1, 1, 401, rnd(0));   expect_q(x, "disabled read ignored");
  rd_a(401);                 expect_q(y, "neighbor intact");

  // 7. Overwrite: last write wins, neighbors undisturbed.
  x = rnd(0); y = rnd(0); z = rnd(0);
  wr_a(600, x); wr_a(601, z); wr_a(599, z);
  wr_a(600, y);
  rd_a(600); expect_q(y, "overwrite");
  rd_a(601); expect_q(z, "neighbor above");
  rd_a(599); expect_q(z, "neighbor below");

  // 8. Full sweep: write every address, read back ascending (pipelined, one read
  //    per cycle), descending, and at random.
  for (i = 0; i < num; i = i + 1) begin gold[i] = rnd(0); wr_a(i, gold[i]); end
  for (i = 0; i < num; i = i + 1) begin rd_a(i); expect_q(gold[i], "sweep up"); end
  for (i = num-1; i >= 0; i = i - 1) begin rd_a(i); expect_q(gold[i], "sweep down"); end
  for (i = 0; i < 2*num; i = i + 1) begin
    j = rnd_addr(0);
    rd_a(j); expect_q(gold[j], "random read");
  end

  // 9. Alternating write/read on neighboring addresses (read-modify-write style).
  for (i = 0; i < 200; i = i + 1) begin
    j = rnd_addr(0);
    x = rnd(0);
    wr_a(j, x); gold[j] = x;
    rd_a(j);    expect_q(x, "write then read");
  end

  // 10. Random stress: writes, reads, disabled cycles, mixed hot and wide
  //     addresses. The model check runs every cycle.
  for (i = 0; i < 20000; i = i + 1) begin
    j = ($random & 1) ? (({$random} % 8) + (($random & 1) ? 0 : num-8)) : rnd_addr(0);
    case ({$random} % 10)
      0, 1, 2, 3: wr_a(j, rnd(0));
      4, 5, 6, 7: rd_a(j);
      8:          step(1, 0, j, rnd(0));
      9:          step(1, 1, j, rnd(0));
    endcase
  end
  idle;
  check_q;

  $display("###### Total %0d errors are detected ######", error);
  if (error == 0) $display("TB_PASS sram_tb width=%0d", width);
  else            $display("TB_FAIL sram_tb (%0d errors)", error);
  $finish;
end

// Watchdog
initial begin
  #5000000;
  $display("TB_FAIL sram_tb (timeout)");
  $finish;
end

endmodule