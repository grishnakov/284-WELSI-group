// ififo.v : north-edge weight FIFO, one fifo_depth64 per array column. OWNER: Part D
// New module (no course template). It is the column twin of l0.v and uses the
// ififo_wr / ififo_rd bits the course control word already reserves.
//
// Used only in output-stationary mode. Weight stationary never asserts wr or rd,
// so the FIFO stays empty and `out` must then read as 0.
//
// Contract
//   wr      : push `in` (one xmem word, column i gets in[bw*(i+1)-1:bw*i]) into all
//             columns. In OS the compiler stores weights so that one word holds the
//             8 output channels of a single reduction index k.
//   rd      : pop toward the array north edge. Column i starts reading one cycle
//             after column i-1 (column skew, the mirror of L0's row stagger).
//   out     : bw bits per column. corelet places each lane in the low bw bits of
//             the matching psum_bw lane of mac_array.in_n.
//   o_full  : any column FIFO full.   o_ready : every column can accept a write.
//   o_empty : every column FIFO empty (for mode_ctrl).
//
// Read path: the FIFOs are built with reg_head = 1 and reg_flags = 1, so `out` and
// the empty/full flags leave registers instead of the 64:1 read mux and the pointer
// compare. In output stationary the PEs multiply `out` directly, so this keeps the
// read mux out of the PE's multiply-accumulate cycle. Both options are cycle-exact:
// `out` and the flags have the same value in every cycle as the template's
// combinational read (see fifo_depth64.v).
//
// Capacity: 64 entries per column, same chunking rule as L0.

module ififo (clk, in, out, rd, wr, o_full, reset, o_ready, o_empty);

  parameter col = 8;
  parameter bw = 4;
  // [ext] Experiment, not the graded configuration: 1 = column storage in block RAM
  // (fifo_depth64 use_ram, cycle-exact; it replaces the registered head, the
  // registered flags stay). The default is the register FIFO with registered head;
  // `define WELSI_INFIFO_RAM (make INFIFO_RAM=1) flips the default for simulation runs.
`ifdef WELSI_INFIFO_RAM
  parameter use_ram = 1;
`else
  parameter use_ram = 0;
`endif
  // [ext] Experiment: 1 = keep a registered head in front of that block RAM
  // (fifo_depth64 ram_head, cycle-exact), so the PE operand leaves a register again.
  // Only with use_ram = 1. `define WELSI_INFIFO_RAM_HEAD (make INFIFO_RAM_HEAD=1).
`ifdef WELSI_INFIFO_RAM_HEAD
  parameter ram_head = 1;
`else
  parameter ram_head = 0;
`endif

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
  reg [col-1:0] rd_en;
  wire [col*bw-1:0] fifo_out;

  genvar i;

  assign o_full  = |full;
  assign o_ready = ~|full;
  assign o_empty = &empty;

  generate
    for (i = 0; i < col; i = i + 1) begin : col_num
      fifo_depth64 #(.bw(bw), .reg_head(1), .reg_flags(1), .use_ram(use_ram), .ram_head(ram_head)) fifo_instance (
        .rd_clk(clk),
        .wr_clk(clk),
        .rd(rd_en[i] & ~empty[i]),
        .wr(wr & ~o_full),
        .o_empty(empty[i]),
        .o_full(full[i]),
        .in(in[(i+1)*bw-1:i*bw]),
        .out(fifo_out[(i+1)*bw-1:i*bw]),
        .reset(reset)
      );

      assign out[(i+1)*bw-1:i*bw] = (rd_en[i] & ~empty[i]) ? fifo_out[(i+1)*bw-1:i*bw] : {bw{1'b0}};
    end
  endgenerate

  always @(posedge clk) begin
    if (reset) begin
      rd_en <= {col{1'b0}};
    end
    else begin
      rd_en <= {rd_en[col-2:0], rd};
    end
  end

endmodule
