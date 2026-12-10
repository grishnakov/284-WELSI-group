// ofifo.v : south-edge result FIFO, one fifo_depth64 per array column. OWNER: Part D
// Port list = course template (course_templates/ofifo.v) + [ext] port. The `??`
// widths of the template are resolved below.
//
// Instantiated with .bw(psum_bw): each column lane is one partial sum.
//
// Contract
//   wr[i]   : push in[bw*(i+1)-1:bw*i] into column i. Columns are written
//             independently because mac_array's valid bits arrive one cycle apart
//             per column in WS. In OS drain all columns may be written together.
//   rd      : pop one entry from every column at once (one full result vector).
//             rd is registered in rd_en, so a vector pops one edge after the rd signal.
//   out     : col lanes of bw, written to the psum SRAM by corelet.
//   o_valid : every column holds at least one entry, so a full vector can be read.
//   o_full  : any column full.        o_ready : every column can accept a write.
//   o_empty : every column empty (for mode_ctrl).
//
// Capacity: 64 vectors. The course testbench reads the OFIFO only after execution,
// so a weight-stationary pass may stream at most 64 positions (36 for the squeezed
// layer). The compiler must split longer streams.

module ofifo (clk, in, out, rd, wr, o_full, reset, o_ready, o_valid, o_empty);

  parameter col  = 8;
  parameter bw = 4;
  // [ext] Experiment, not the graded configuration: 1 = column storage in block RAM
  // (fifo_depth64 use_ram, cycle-exact). The default is the template register FIFO;
  // `define WELSI_OFIFO_RAM (make OFIFO_RAM=1) flips the default for simulation runs.
`ifdef WELSI_OFIFO_RAM
  parameter use_ram = 1;
`else
  parameter use_ram = 0;
`endif

  input  clk;
  input  [col-1:0] wr;
  input  rd;
  input  reset;
  input  [col*bw-1:0] in;
  output [col*bw-1:0] out;
  output o_full;
  output o_ready;
  output o_valid;
  output o_empty;  // [ext]

  wire [col-1:0] empty;
  wire [col-1:0] full;
  reg rd_en;

  assign o_full  = |full;
  assign o_ready = ~|full;
  assign o_valid = ~|empty;
  assign o_empty = &empty;

  genvar i;

  generate
    for (i = 0; i < col; i=i+1) begin : col_num
      fifo_depth64 #(.bw(bw), .use_ram(use_ram)) fifo_instance (
        .rd_clk(clk),
        .wr_clk(clk),
        .rd(rd_en),
        .wr(wr[i] & ~full[i]),
        .o_empty(empty[i]),
        .o_full(full[i]),
        .in(in[(i+1)*bw-1:i*bw]),
        .out(out[(i+1)*bw-1:i*bw]),
        .reset(reset)
      );
    end
  endgenerate

  always @(posedge clk) begin
    if (reset) rd_en <= 1'b0;
    else rd_en <= rd;
  end

endmodule
