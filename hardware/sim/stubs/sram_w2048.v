// sim/stubs/sram_w2048.v : SIMULATION STAND-IN for rtl/memory/sram_w2048.v. REAL OWNER: Part D
// Not Part D's implementation. Selected with `make ... STUBS=sram_w2048` (or
// STUBS=all); the real file is used with STUBS=none. core.v instantiates it only
// when psum_bw*col != 128 (the psum_bw = 24 build).
//
// Assumed interface and timing: identical to the course sram_32b_w2048.v and
// sram_128b_w2048.v. Active-low CEN and WEN, registered read address (Q shows the
// word one cycle after its read), one access per cycle.
// Swap: implement rtl/memory/sram_w2048.v with this behaviour, then run with
//   STUBS=none (or drop `sram_w2048` from the STUBS list).

module sram_w2048 (CLK, D, Q, CEN, WEN, A);

  parameter width = 32;
  parameter num = 2048;

  input  CLK;
  input  WEN;
  input  CEN;
  input  [width-1:0] D;
  input  [10:0] A;
  output [width-1:0] Q;

  reg [width-1:0] memory [num-1:0];
  reg [10:0] add_q;
  assign Q = memory[add_q];

  always @ (posedge CLK) begin
    if (!CEN && WEN)  add_q <= A;      // read
    if (!CEN && !WEN) memory[A] <= D;  // write
  end

endmodule
