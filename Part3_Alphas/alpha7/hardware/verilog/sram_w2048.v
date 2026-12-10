// sram_w2048.v : width-parameterized twin of the course SRAM models.  OWNER: Part D
//
// Same ports and timing as sram_32b_w2048.v / sram_128b_w2048.v: active-low CEN
// and WEN, registered read address, one port (a cycle is a read or a write, never
// both). Do not add an asynchronous read or a second port; the compiler's schedule
// assumes exactly this behaviour.
//
// Why it exists: core.v defaults to psum_bw = 16 and the given 128-bit psum SRAM,
// which is what the course testbench needs. Full VGG layers sum up to
// 4608 * 15 * 8 = 552,960, which needs 21 signed bits, so full-model runs use
// psum_bw = 24 and a 192-bit psum SRAM built from this module.

module sram_w2048 (CLK, D, Q, CEN, WEN, A);

  parameter width = 32;
  parameter num = 2048;

  localparam addr_w = $clog2(num);

  input  CLK;
  input  WEN;
  input  CEN;
  input  [width-1:0] D;
  input  [addr_w-1:0] A;
  output [width-1:0] Q;

  reg [width-1:0] memory [num-1:0];
  reg [addr_w-1:0] add_q;
  assign Q = memory[add_q];

  always @ (posedge CLK) begin

   if (!CEN && WEN) // read 
      add_q <= A;
   if (!CEN && !WEN) // write
      memory[A] <= D; 

  end

endmodule
