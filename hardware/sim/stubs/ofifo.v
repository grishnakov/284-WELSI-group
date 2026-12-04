// sim/stubs/ofifo.v : SIMULATION STAND-IN for rtl/buffers/ofifo.v.  REAL OWNER: Part D
// Not for synthesis and not Part D's implementation. Selected with
// `make ... STUBS=ofifo` (or STUBS=all); the real file is used with STUBS=none.
//
// Assumed interface and timing (docs/interfaces.md 13.1), from the course template
// ofifo.v:
//   * one course fifo_depth64 per column, bw = psum_bw; wr[i] pushes lane i
//   * rd_en is registered: rd_en <= rd, so every column pops one edge AFTER the
//     cycle that carries ofifo_rd. out = combinational head of every column, so
//     the head is still on `out` in the cycle after ofifo_rd, which is when corelet
//     stores it to pmem.
//   * o_valid = every column holds an entry; o_full = any column full;
//     o_ready = no column full; o_empty = every column empty
// Swap: implement rtl/buffers/ofifo.v with this behaviour, then run with STUBS=none
//   (or drop `ofifo` from the STUBS list). corelet.v needs no edit.

module ofifo (clk, in, out, rd, wr, o_full, reset, o_ready, o_valid, o_empty);

  parameter col  = 8;
  parameter bw = 4;

  input  clk;
  input  [col-1:0] wr;
  input  rd;
  input  reset;
  input  [col*bw-1:0] in;
  output [col*bw-1:0] out;
  output o_full;
  output o_ready;
  output o_valid;
  output o_empty;

  wire [col-1:0] empty;
  wire [col-1:0] full;
  reg  rd_en;

  genvar i;
  generate
    for (i=0; i<col; i=i+1) begin : col_num
      fifo_depth64 #(.bw(bw)) fifo_instance (
        .rd_clk(clk), .wr_clk(clk),
        .rd(rd_en), .wr(wr[i]),
        .o_empty(empty[i]), .o_full(full[i]),
        .in(in[bw*(i+1)-1:bw*i]), .out(out[bw*(i+1)-1:bw*i]),
        .reset(reset));
    end
  endgenerate

  always @(posedge clk) begin
    if (reset) rd_en <= 1'b0;
    else       rd_en <= rd;
  end

  assign o_full  = |full;
  assign o_ready = ~(|full);
  assign o_valid = ~(|empty);
  assign o_empty = &empty;

endmodule
