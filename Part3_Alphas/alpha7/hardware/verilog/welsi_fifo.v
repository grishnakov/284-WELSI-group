// welsi_fifo.v : synchronous first-word-fall-through FIFO, 2**aw entries of w bits.
//
// dout is the head entry whenever empty = 0. push is ignored when full, pop when
// empty. flush empties the FIFO (contents are not cleared). One clock, synchronous
// active-high reset, as everywhere in the device.

module welsi_fifo (clk, rst, flush, push, din, pop, dout, count, empty, full);

  parameter w  = 32;
  parameter aw = 4;

  input           clk;
  input           rst;
  input           flush;
  input           push;
  input  [w-1:0]  din;
  input           pop;
  output [w-1:0]  dout;
  output [aw:0]   count;
  output          empty;
  output          full;

  reg [w-1:0] mem [0:(1<<aw)-1];
  reg [aw:0]  wp;
  reg [aw:0]  rp;

  assign count = wp - rp;
  assign empty = (wp == rp);
  assign full  = (count == (1 << aw));
  assign dout  = mem[rp[aw-1:0]];

  wire do_push = push & ~full;
  wire do_pop  = pop & ~empty;

  always @(posedge clk) begin
    if (rst | flush) begin
      wp <= {(aw+1){1'b0}};
      rp <= {(aw+1){1'b0}};
    end else begin
      if (do_push) wp <= wp + 1'b1;
      if (do_pop)  rp <= rp + 1'b1;
    end
  end

  // storage has no reset (RAM)
  always @(posedge clk)
    if (do_push) mem[wp[aw-1:0]] <= din;

endmodule
