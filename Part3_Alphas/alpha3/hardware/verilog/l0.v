// l0.v : west-edge operand FIFO, one fifo_depth64 per array row.     OWNER: Part D
// Port list = course template (course_templates/l0.v) + [ext] ports.
//
// Template contract
//   wr      : push `in` (one xmem word, row i gets in[bw*(i+1)-1:bw*i]) into all rows.
//   rd      : pop toward the array. Use the template's "version 2": row i starts
//             reading one cycle after row i-1, which is the row skew mac_array
//             expects (it delays inst_w one cycle per row).
//   o_full  : any row FIFO full.     o_ready : every row FIFO can accept a write.
//   WS uses L0 twice per kernel position: first for the 8 weight words (kernel
//   loading), then for the activation words.
//
// [ext] contract
//   tr = 1  : transposed write. One xmem word (8 channels of one pixel) goes into
//             ONE row as 8 consecutive entries, lane 0 first. The target row is an
//             internal counter that advances on every transposed wr and clears on
//             reset. This lets an output-stationary tile read activations from the
//             same pixel-by-channel layout that weight stationary and the SFU
//             write-back use, with no re-layout through the host.
//             A transposed write takes 8 cycles to enter the FIFO; say in
//             docs/interfaces.md how often wr may be asserted.
//   o_empty : every row FIFO empty. Used by mode_ctrl to allow a mode change.
//
// Read path: the FIFOs are built with reg_head = 1 and reg_flags = 1, so `out` and
// the empty/full flags leave registers instead of the 64:1 read mux and the pointer
// compare. In output stationary the PEs multiply `out` directly, so this keeps the
// read mux out of the PE's multiply-accumulate cycle. Both options are cycle-exact:
// `out` and the flags have the same value in every cycle as the template's
// combinational read (see fifo_depth64.v).
//
// Capacity: 64 entries per row. A reduction longer than 64 steps (K = 72 for the
// squeezed layer in OS) is fed in chunks while the PEs hold their sums.

module l0 (clk, in, out, rd, wr, o_full, reset, o_ready, tr, o_empty);

  parameter row  = 8;
  parameter bw = 4;
  // [ext] Experiment, not the graded configuration: 1 = row storage in block RAM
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
  input  [row*bw-1:0] in;
  output [row*bw-1:0] out;
  output o_full;
  output o_ready;
  input  tr;       // [ext] transposed write
  output o_empty;  // [ext] all rows empty

  wire [row-1:0]    empty;
  wire [row-1:0]    full;
  wire [row*bw-1:0] fifo_in;
  wire [row-1:0]    wr_row;
  reg  [row-1:0]    rd_en;

  // transposed-write state (counters sized for row <= 16)
  reg                busy;      // serializing one word into a row
  reg  [3:0]         lane_cnt;  // which lane is being pushed
  reg  [3:0]         tr_row;    // target row, advances per transposed word
  reg  [row*bw-1:0]  hold;      // word being serialized
  wire [bw-1:0]      hold_lane = hold[lane_cnt*bw +: bw];
  wire [row*bw-1:0] fifo_out_w;

  wire start_tr = wr & tr & ~busy & ~full[tr_row];  // accept a transposed word
  wire wr_norm  = wr & ~tr & ~busy & ~(|full);      // normal write, all rows together

  genvar i;

  assign o_full  = |full;
  assign o_ready = ~busy & (tr ? ~full[tr_row] : ~(|full));
  assign o_empty = &empty;
  assign out     = fifo_out_w;

  generate
    for (i = 0; i < row; i = i + 1) begin : row_num
      // Normal: all rows take their own lane at once.
      // Transposed: only the target row writes, fed the current lane of `hold`.
      assign wr_row[i]               = busy ? (tr_row == i && ~full[i]) : wr_norm;
      assign fifo_in[(i+1)*bw-1:i*bw] = busy ? hold_lane : in[(i+1)*bw-1:i*bw];

      fifo_depth64 #(.bw(bw), .reg_head(1), .reg_flags(1), .use_ram(use_ram), .ram_head(ram_head)) fifo_instance (
        .rd_clk(clk),
        .wr_clk(clk),
        .rd(rd_en[i]),
        .wr(wr_row[i]),
        .o_empty(empty[i]),
        .o_full(full[i]),
        .in(fifo_in[(i+1)*bw-1:i*bw]),
        .out(fifo_out_w[(i+1)*bw-1:i*bw]),
        .reset(reset)
      );
    end
  endgenerate

  // Row skew (template version 2): row 0 follows rd by one cycle, row i by i+1.
  always @(posedge clk) begin
    if (reset) begin
      rd_en <= {row{1'b0}};
    end
    else begin
      rd_en <= {rd_en[row-2:0], rd};
    end
  end

  // Transposed write sequencer
  always @(posedge clk) begin
    if (reset) begin
      busy     <= 1'b0;
      lane_cnt <= 4'd0;
      tr_row   <= 4'd0;
      hold     <= {(row*bw){1'b0}};
    end
    else if (busy) begin
      if (lane_cnt == row-1) begin
        busy     <= 1'b0;
        lane_cnt <= 4'd0;
        tr_row   <= (tr_row == row-1) ? 4'd0 : tr_row + 4'd1;
      end
      else lane_cnt <= lane_cnt + 4'd1;
    end
    else if (start_tr) begin
      hold     <= in;
      busy     <= 1'b1;
      lane_cnt <= 4'd0;
    end
  end

endmodule
