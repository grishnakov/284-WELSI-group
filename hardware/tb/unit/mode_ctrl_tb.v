// mode_ctrl_tb.v : unit test for the mode guard.                     OWNER: Part C
// Prints TB_PASS mode_ctrl_tb or TB_FAIL mode_ctrl_tb at the end.
`timescale 1ns/1ps
`include "stub_banner.vh"

module mode_ctrl_tb;

reg clk = 0;
reg reset = 1;
reg mode_req = 0;
reg busy = 0;
wire mode, mode_err;

integer error = 0;

mode_ctrl dut (
        .clk(clk), .reset(reset),
        .mode_req(mode_req), .busy(busy),
        .mode(mode), .mode_err(mode_err));

always #0.5 clk = ~clk;

task step;
  begin
    @(negedge clk);
  end
endtask

task expect;
  input exp_mode;
  input exp_err;
  input [8*40:1] what;
  begin
    if (mode !== exp_mode || mode_err !== exp_err) begin
      $display("FAIL %0s: mode=%b (want %b) mode_err=%b (want %b)", what, mode, exp_mode, mode_err, exp_err);
      error = error + 1;
    end
  end
endtask

initial begin
  `STUB_BANNER;
  $dumpfile("mode_ctrl_tb.vcd");
  $dumpvars(0, mode_ctrl_tb);
  repeat (4) @(negedge clk);

  // 1. After reset: WS, no error.
  expect(1'b0, 1'b0, "after reset");
  reset = 0;
  step;
  expect(1'b0, 1'b0, "idle after reset");

  // 2. Requests while idle apply on the next edge: WS -> OS -> WS.
  mode_req = 1; step;
  expect(1'b1, 1'b0, "idle WS->OS");
  mode_req = 0; step;
  expect(1'b0, 1'b0, "idle OS->WS");
  mode_req = 1; step;
  expect(1'b1, 1'b0, "idle WS->OS again");

  // 3. A request while busy keeps the mode and sets mode_err.
  busy = 1; mode_req = 0; step;
  expect(1'b1, 1'b1, "busy OS->WS rejected");
  step;
  expect(1'b1, 1'b1, "still held while busy");

  // A matching request while busy is not an error (no change asked).
  mode_req = 1; step;
  expect(1'b1, 1'b1, "matching request keeps sticky error");

  // 4. mode_err stays set after busy drops, and the mode can then change.
  busy = 0; step;
  expect(1'b1, 1'b1, "sticky after busy drops");
  mode_req = 0; step;
  expect(1'b0, 1'b1, "idle switch after error, error still sticky");

  // Reset clears the error and returns to WS.
  reset = 1; mode_req = 1; step;
  expect(1'b0, 1'b0, "reset clears");
  reset = 0; mode_req = 0; step;

  // 5. A one-cycle busy pulse exactly on the request edge blocks the switch.
  busy = 1; mode_req = 1; step;
  busy = 0; mode_req = 0; step;
  expect(1'b0, 1'b1, "pulse busy on request edge");

  `STUB_BANNER;
  if (error == 0) $display("TB_PASS mode_ctrl_tb");
  else            $display("TB_FAIL mode_ctrl_tb (%0d errors)", error);
  $finish;
end

endmodule
