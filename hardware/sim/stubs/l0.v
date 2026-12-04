// sim/stubs/l0.v : SIMULATION STAND-IN for rtl/buffers/l0.v.        REAL OWNER: Part D
// Not for synthesis and not Part D's implementation. Selected with
// `make ... STUBS=l0` (or STUBS=all); the real file is used with STUBS=none.
//
// Assumed interface and timing (docs/interfaces.md 13.1), from the course template
// l0.v "version 2":
//   * one course fifo_depth64 per row; `wr` pushes in[bw*(i+1)-1:bw*i] into row i
//   * rd_en is registered and staggered: rd_en[0] <= rd, rd_en[i] <= rd_en[i-1],
//     so row i pops i+1 edges after the cycle carrying rd
//   * out = combinational head of each row; o_full = any row full;
//     o_ready = no row full; o_empty = every row empty
// Swap: implement rtl/buffers/l0.v with this behaviour, then run with STUBS=none
//   (or drop `l0` from the STUBS list). corelet.v needs no edit.
//
// PENDING(PART-D): transposed write (tr = 1, l0_tr) is not modelled by this stand-in
//   Assumes: make regress uses the real RTL (rtl/buffers/l0.v implements tr); with STUBS=all, cc_os_tr_chain2 (the only program that sets l0_tr) fails here
//   Swap: model the 9-cycle transposed write here if l0_tr programs must also run against the stand-ins

module l0 (clk, in, out, rd, wr, o_full, reset, o_ready, tr, o_empty);

  parameter row  = 8;
  parameter bw = 4;

  input  clk;
  input  wr;
  input  rd;
  input  reset;
  input  [row*bw-1:0] in;
  output [row*bw-1:0] out;
  output o_full;
  output o_ready;
  input  tr;
  output o_empty;

  wire [row-1:0] empty;
  wire [row-1:0] full;
  reg  [row-1:0] rd_en;
  // The course l0_tb leaves the [ext] tr port unconnected (z); treat that as 0.
  wire tr_on = (tr === 1'b1);

  genvar i;
  generate
    for (i=0; i<row; i=i+1) begin : row_num
      fifo_depth64 #(.bw(bw)) fifo_instance (
        .rd_clk(clk), .wr_clk(clk),
        .rd(rd_en[i]), .wr(wr & ~tr_on),
        .o_empty(empty[i]), .o_full(full[i]),
        .in(in[bw*(i+1)-1:bw*i]), .out(out[bw*(i+1)-1:bw*i]),
        .reset(reset));
    end
  endgenerate

  always @(posedge clk) begin
    if (reset) rd_en <= {row{1'b0}};
    else       rd_en <= {rd_en[row-2:0], rd};
  end

  always @(posedge clk)
    if (!reset && tr_on && wr)
      $display("STUB l0 (%m): transposed write ignored at %0t, PENDING(PART-D)", $time);

  assign o_full  = |full;
  assign o_ready = ~(|full);
  assign o_empty = &empty;

endmodule
