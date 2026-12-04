// sim/stubs/ififo.v : SIMULATION STAND-IN for rtl/buffers/ififo.v.  REAL OWNER: Part D
// Not for synthesis and not Part D's implementation. Selected with
// `make ... STUBS=ififo` (or STUBS=all); the real file is used with STUBS=none.
//
// Assumed interface and timing (docs/interfaces.md 4 and 13.1): the column twin of
// L0.
//   * one course fifo_depth64 per column; `wr` pushes in[bw*(i+1)-1:bw*i] into column i
//   * rd_en is registered and staggered: rd_en[0] <= rd, rd_en[i] <= rd_en[i-1],
//     so column i pops i+1 edges after the cycle carrying rd. This matches the
//     array, which samples column c's north operand c+1 edges after the execute token.
//   * out = combinational head; a column that has never been written reads 0
//   * o_full = any column full; o_ready = no column full; o_empty = all empty
// Swap: implement rtl/buffers/ififo.v with this behaviour, then run with STUBS=none
//   (or drop `ififo` from the STUBS list). corelet.v needs no edit.

module ififo (clk, in, out, rd, wr, o_full, reset, o_ready, o_empty);

  parameter col = 8;
  parameter bw = 4;

  input  clk;
  input  wr;
  input  rd;
  input  reset;
  input  [col*bw-1:0] in;
  output [col*bw-1:0] out;
  output o_full;
  output o_ready;
  output o_empty;

  wire [col-1:0] empty;
  wire [col-1:0] full;
  wire [col*bw-1:0] head;
  reg  [col-1:0] rd_en;
  reg  written;

  genvar i;
  generate
    for (i=0; i<col; i=i+1) begin : col_num
      fifo_depth64 #(.bw(bw)) fifo_instance (
        .rd_clk(clk), .wr_clk(clk),
        .rd(rd_en[i]), .wr(wr),
        .o_empty(empty[i]), .o_full(full[i]),
        .in(in[bw*(i+1)-1:bw*i]), .out(head[bw*(i+1)-1:bw*i]),
        .reset(reset));
    end
  endgenerate

  always @(posedge clk) begin
    if (reset) begin
      rd_en   <= {col{1'b0}};
      written <= 1'b0;
    end else begin
      rd_en   <= {rd_en[col-2:0], rd};
      if (wr) written <= 1'b1;
    end
  end

  assign out     = written ? head : {(col*bw){1'b0}};
  assign o_full  = |full;
  assign o_ready = ~(|full);
  assign o_empty = &empty;

endmodule
