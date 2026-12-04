// corelet_tb.v : unit test for Part C's glue inside corelet.          OWNER: Part C
// Checks the pmem_d / xmem_d selects and the busy tracker that feeds mode_ctrl.
// The neighbouring blocks' outputs (ofifo_out, sfp_out, code_out, FIFO empty
// flags) are forced, so the result does not depend on Parts B and D, and the test
// passes with real RTL or with sim/stubs.
// Prints TB_PASS corelet_tb or TB_FAIL corelet_tb at the end.
`timescale 1ns/1ps
`include "stub_banner.vh"
`include "core_defs.vh"

module corelet_tb;

parameter bw = 4;
parameter psum_bw = 16;
parameter col = 8;
parameter row = 8;

reg clk = 0;
reg reset = 1;
reg [`INST_EXT_BW-1:0] inst = 0;
reg [bw*row-1:0] D_xmem = 0;
wire [bw*row-1:0] xmem_d;
wire [psum_bw*col-1:0] pmem_d;
wire ofifo_valid, mode_err;
wire [psum_bw*col-1:0] sfp_out;

integer error = 0;
integer n;

localparam [psum_bw*col-1:0] OFIFO_PAT = {8{16'hA5C3}};
localparam [psum_bw*col-1:0] SFU_PAT   = {8{16'h0F1E}};
localparam [bw*col-1:0]      CODE_PAT  = 32'h7654_3210;
localparam [bw*row-1:0]      BUS_PAT   = 32'hDEAD_BEEF;

corelet #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row)) dut (
        .clk(clk), .reset(reset), .inst(inst), .D_xmem(D_xmem),
        .xmem_q({(bw*row){1'b0}}), .pmem_q({(psum_bw*col){1'b0}}),
        .xmem_d(xmem_d), .pmem_d(pmem_d),
        .ofifo_valid(ofifo_valid), .sfp_out(sfp_out), .mode_err(mode_err));

always #0.5 clk = ~clk;

// An idle word: SRAMs disabled, keeps the requested mode.
task set_idle;
  input m;
  begin
    inst = 0;
    inst[`INST_CEN_XMEM] = 1; inst[`INST_WEN_XMEM] = 1;
    inst[`INST_CEN_PMEM] = 1; inst[`INST_WEN_PMEM] = 1;
    inst[`INST_MODE] = m;
  end
endtask

task check;
  input cond;
  input [8*60:1] what;
  begin
    if (cond !== 1'b1) begin
      $display("FAIL %0s (t=%0t busy=%b inflight=%0d mode=%b mode_err=%b)",
               what, $time, dut.busy, dut.inflight, dut.mode, mode_err);
      error = error + 1;
    end
  end
endtask

initial begin
  `STUB_BANNER;
  $dumpfile("corelet_tb.vcd");
  $dumpvars(0, corelet_tb);
  force dut.ofifo_out   = OFIFO_PAT;
  force dut.sfp_out     = SFU_PAT;
  force dut.sfu_code    = CODE_PAT;
  force dut.l0_empty    = 1'b1;
  force dut.ififo_empty = 1'b1;
  force dut.ofifo_empty = 1'b1;
  set_idle(0);
  repeat (4) @(negedge clk);
  reset = 0;
  @(negedge clk);

  // ---------------------------------------------------- pmem write data select
  check(pmem_d === SFU_PAT, "pmem_d = sfp_out with no OFIFO read");
  inst[`INST_OFIFO_RD] = 1;                     // cycle n: ofifo_rd
  #0.1 check(pmem_d === SFU_PAT, "pmem_d still sfp_out in the ofifo_rd cycle");
  @(negedge clk); set_idle(0);                  // cycle n+1: the pmem write cycle
  #0.1 check(pmem_d === OFIFO_PAT, "pmem_d = ofifo_out one cycle after ofifo_rd");
  @(negedge clk);
  #0.1 check(pmem_d === SFU_PAT, "pmem_d back to sfp_out (write-back)");
  // Back-to-back reads keep the OFIFO selected in every following cycle.
  inst[`INST_OFIFO_RD] = 1; @(negedge clk);
  #0.1 check(pmem_d === OFIFO_PAT, "stream: second cycle selects ofifo_out");
  @(negedge clk); set_idle(0);
  #0.1 check(pmem_d === OFIFO_PAT, "stream: last write selects ofifo_out");
  @(negedge clk);

  // ---------------------------------------------------- xmem write data select
  D_xmem = BUS_PAT;
  #0.1 check(xmem_d === BUS_PAT, "xmem_d = D_xmem when x_src = 0");
  inst[`INST_X_SRC] = 1;
  #0.1 check(xmem_d === CODE_PAT, "xmem_d = SFU code_out when x_src = 1");
  set_idle(0);
  @(negedge clk);

  // ---------------------------------------------------- busy: in-flight array work
  check(dut.busy === 1'b0, "idle core is not busy");
  inst[`INST_EXECUTE] = 1;
  #0.1 check(dut.busy === 1'b1, "busy in the execute cycle");
  @(negedge clk); set_idle(0);
  n = 0;
  while (dut.busy === 1'b1 && n < 100) begin @(negedge clk); n = n + 1; end
  check(n == row + col, "busy covers row+col cycles after the last execute");
  inst[`INST_LOAD] = 1; @(negedge clk); set_idle(0);
  n = 0;
  while (dut.busy === 1'b1 && n < 100) begin @(negedge clk); n = n + 1; end
  check(n == row + col, "busy covers row+col cycles after the last load");

  // ---------------------------------------------------- busy: SFU accumulate
  inst[`INST_ACC] = 1;
  #0.1 check(dut.busy === 1'b1, "busy in the acc cycle");
  @(negedge clk); set_idle(0);
  #0.1 check(dut.busy === 1'b1, "busy one cycle after acc");
  @(negedge clk);
  #0.1 check(dut.busy === 1'b0, "not busy two cycles after acc");

  // ---------------------------------------------------- busy: FIFOs not empty
  force dut.l0_empty = 1'b0;    #0.1 check(dut.busy === 1'b1, "busy while L0 holds data");
  force dut.l0_empty = 1'b1;
  force dut.ififo_empty = 1'b0; #0.1 check(dut.busy === 1'b1, "busy while IFIFO holds data");
  force dut.ififo_empty = 1'b1;
  force dut.ofifo_empty = 1'b0; #0.1 check(dut.busy === 1'b1, "busy while OFIFO holds data");
  force dut.ofifo_empty = 1'b1;
  #0.1 check(dut.busy === 1'b0, "not busy once all FIFOs are empty");
  @(negedge clk);   // resynchronise: the #0.1 steps above add up to half a cycle

  // ---------------------------------------------------- mode guard through corelet
  set_idle(1); @(negedge clk);
  check(dut.mode === 1'b1 && mode_err === 1'b0, "idle WS->OS switch applies");
  // An OS tile: one execute, then FIFOs empty and nothing moving (a refill pause).
  inst[`INST_EXECUTE] = 1; @(negedge clk); set_idle(1);
  repeat (row + col + 2) @(negedge clk);
  check(dut.inflight == 0 && dut.quiet === 1'b1, "array quiet during the refill pause");
  check(dut.busy === 1'b1, "open OS tile keeps busy during the refill pause");
  set_idle(0); @(negedge clk);                  // mid-tile request for WS
  check(dut.mode === 1'b1, "mid-tile switch rejected: mode stays OS");
  check(mode_err === 1'b1, "mid-tile switch raises mode_err");
  set_idle(1);
  // Drain: row cycles close the tile, then the drain tokens leave the mesh.
  for (n = 0; n < row; n = n + 1) begin
    inst[`INST_OS_DRAIN] = 1; @(negedge clk);
  end
  set_idle(1);
  check(dut.os_tile_open === 1'b0, "tile closed after row drain cycles");
  n = 0;
  while (dut.busy === 1'b1 && n < 100) begin @(negedge clk); n = n + 1; end
  check(n <= row + col, "busy ends after the drain");
  set_idle(0); @(negedge clk);
  check(dut.mode === 1'b0, "OS->WS applies once idle");
  check(mode_err === 1'b1, "mode_err stays sticky until reset");
  reset = 1; @(negedge clk); reset = 0; @(negedge clk);
  check(mode_err === 1'b0 && dut.mode === 1'b0, "reset clears mode_err and returns to WS");

  `STUB_BANNER;
  if (error == 0) $display("TB_PASS corelet_tb");
  else            $display("TB_FAIL corelet_tb (%0d errors)", error);
  $finish;
end

endmodule
