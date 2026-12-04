// mac_tile_tb.v : unit test for one PE.                              OWNER: Part A
// Convention for every unit testbench: finish by printing exactly one of
//   TB_PASS <name>   or   TB_FAIL <name>
// `make units` greps for these.
`timescale 1ns/1ps

module mac_tile_tb;

parameter bw = 4;
parameter psum_bw = 16;

reg clk = 0;
reg reset = 1;
reg [bw-1:0] in_w = 0;
reg [psum_bw-1:0] in_n = 0;
reg [1:0] inst_w = 0;
reg mode = 0;
reg drain = 0;
reg act_signed = 0;
wire [psum_bw-1:0] out_s;
wire [bw-1:0] out_e;
wire [1:0] inst_e;

integer error = 0;

mac_tile #(.bw(bw), .psum_bw(psum_bw)) dut (
        .clk(clk), .reset(reset),
        .in_w(in_w), .out_e(out_e),
        .in_n(in_n), .out_s(out_s),
        .inst_w(inst_w), .inst_e(inst_e),
        .mode(mode), .drain(drain), .act_signed(act_signed));

always #0.5 clk = ~clk;

task step;
  input [1:0] instruction;
  input [bw-1:0] west;
  input [psum_bw-1:0] north;
  begin
    @(negedge clk);
    inst_w = instruction;
    in_w = west;
    in_n = north;
    @(posedge clk);
    #0.1;
  end
endtask

task check;
  input [1:0] instruction;
  input [bw-1:0] east;
  input [psum_bw-1:0] south;
  begin
    if (inst_e !== instruction || out_e !== east || out_s !== south) begin
      $display("expected inst/east/south %b/%h/%h, got %b/%h/%h",
               instruction, east, south, inst_e, out_e, out_s);
      error = error + 1;
    end
  end
endtask

initial begin
  $dumpfile("mac_tile_tb.vcd");
  $dumpvars(0, mac_tile_tb);
  repeat (4) @(negedge clk);
  reset = 0;

  step(2'b01, 4'h8, 0);
  check(2'b00, 4'h0, 0);
  step(2'b01, 4'h7, 0);
  check(2'b01, 4'h7, -56);
  step(2'b10, 4'hf, -13);
  check(2'b10, 4'hf, -133);
  step(2'b10, 0, -13);
  check(2'b10, 0, -13);
  step(2'b00, 4'hf, 99);
  check(2'b00, 0, -13);

  act_signed = 1;
  step(2'b10, 4'h8, -13);
  check(2'b10, 4'h8, 51);
  step(2'b10, 4'h7, 0);
  check(2'b10, 4'h7, -56);
  step(2'b10, 4'hf, 0);
  check(2'b10, 4'hf, 8);

  mode = 1;
  act_signed = 0;
  step(2'b00, 0, 0);
  check(2'b00, 0, 0);
  step(2'b10, 4'hf, 8);
  check(2'b10, 4'hf, 8);
  step(2'b10, 4'ha, 7);
  check(2'b10, 4'ha, 7);

  @(negedge clk);
  drain = 1;
  // An execute token during drain must not consume or forward a MAC operand.
  in_w = 4'hf;
  in_n = 31;
  #0.1;
  check(2'b10, 4'ha, -50);
  @(posedge clk);
  #0.1;
  check(2'b00, 4'ha, 31);

  if (error == 0) $display("TB_PASS mac_tile_tb");
  else            $display("TB_FAIL mac_tile_tb (%0d errors)", error);
  $finish;
end

endmodule
