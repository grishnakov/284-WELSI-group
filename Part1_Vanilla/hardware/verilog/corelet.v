// corelet.v : everything in one core except the SRAMs.               OWNER: Part C
// This is the module mapped on the FPGA (assignment Part 5), so it must contain no
// bulk memory. core.v wraps it with the two SRAMs.
//
// The block instances and their connections below are the agreed interfaces
// between Parts A, B, C and D. The only logic here is Part C's own: the two SRAM
// write-data selects and the busy tracker for the mode guard. Simulation
// stand-ins for unfinished blocks are swapped in by the Makefile (STUBS=...), never
// by editing this file.
//
// Data path (see docs/interfaces.md sections 4 and 13)
//   xmem_q -> L0    -> array west edge  (WS: weights then activations; OS: activations)
//   xmem_q -> IFIFO -> array north edge (OS: weights)
//   array south edge -> OFIFO -> pmem_d (psum store)
//   pmem_q -> SFU -> sfp_out -> pmem_d (SFU write-back) and core port
//   SFU code_out -> xmem_d (layer chaining, x_src = 1)
//
// The control word is used as-is: each block reads its own bits of `inst`. There
// is no decoder, sequencer or command layer.

`include "core_defs.vh"

module corelet (clk, reset, inst, D_xmem, xmem_q, pmem_q,
                xmem_d, pmem_d, ofifo_valid, sfp_out, mode_err);

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;
  parameter row = 8;
  parameter weight_rearm = 0;     // [ext] 1: weights reload without a reset (mac_tile.v, interfaces.md 5)
  // [ext] Experiment, not the graded configuration: 1 = OFIFO storage in block RAM
  // (cycle-exact; fpga/README.md). The default keeps the corelet free of bulk memory.
  // `define WELSI_OFIFO_RAM (make OFIFO_RAM=1, or VERILOG_MACRO in Quartus) flips it.
`ifdef WELSI_OFIFO_RAM
  parameter ofifo_ram = 1;
`else
  parameter ofifo_ram = 0;
`endif
  // [ext] Experiment, not the graded configuration: 1 = L0 and IFIFO storage in block
  // RAM (cycle-exact; fpga/README.md). `define WELSI_INFIFO_RAM (make INFIFO_RAM=1, or
  // VERILOG_MACRO in Quartus) flips it. Independent of ofifo_ram.
`ifdef WELSI_INFIFO_RAM
  parameter infifo_ram = 1;
`else
  parameter infifo_ram = 0;
`endif
  // [ext] Experiment: 1 = registered head in front of the L0/IFIFO block RAM (only with
  // infifo_ram = 1; cycle-exact). `define WELSI_INFIFO_RAM_HEAD (make INFIFO_RAM_HEAD=1,
  // or VERILOG_MACRO in Quartus) flips it.
`ifdef WELSI_INFIFO_RAM_HEAD
  parameter infifo_ram_head = 1;
`else
  parameter infifo_ram_head = 0;
`endif
  // [ext] Option, default 0 (the split datapath): 1 or 2 = fused WS/OS datapath in every
  // PE (mac_tile.v `fused`, interfaces.md 5; port-identical to 0). `define WELSI_PE_FUSED=<1|2>
  // (make PE_FUSED=<1|2>, or VERILOG_MACRO in Quartus) flips it.
`ifdef WELSI_PE_FUSED
  parameter pe_fused = `WELSI_PE_FUSED;
`else
  parameter pe_fused = 0;
`endif

  input  clk;
  input  reset;
  input  [`INST_EXT_BW-1:0] inst;     // full control word (core.v zero-extends 34 bits)
  input  [bw*row-1:0] D_xmem;         // external load bus
  input  [bw*row-1:0] xmem_q;         // activation/weight SRAM read data
  input  [psum_bw*col-1:0] pmem_q;    // psum SRAM read data
  output [bw*row-1:0] xmem_d;         // activation/weight SRAM write data
  output [psum_bw*col-1:0] pmem_d;    // psum SRAM write data
  output ofifo_valid;
  output [psum_bw*col-1:0] sfp_out;
  output mode_err;

  wire [row*bw-1:0]      l0_out;
  wire [col*bw-1:0]      ififo_out;
  wire [psum_bw*col-1:0] array_in_n;
  wire [psum_bw*col-1:0] array_out_s;
  wire [col-1:0]         array_valid;
  wire [psum_bw*col-1:0] ofifo_out;
  wire [bw*col-1:0]      sfu_code;
  wire l0_full, l0_ready, l0_empty;
  wire ififo_full, ififo_ready, ififo_empty;
  wire ofifo_full, ofifo_ready, ofifo_empty;
  wire mode;
  wire busy;

  // ------------------------------------------------------------------ Part D
  l0 #(.row(row), .bw(bw), .use_ram(infifo_ram), .ram_head(infifo_ram_head)) l0_instance (
        .clk(clk), .reset(reset),
        .in(xmem_q), .out(l0_out),
        .wr(inst[`INST_L0_WR]), .rd(inst[`INST_L0_RD]),
        .tr(inst[`INST_L0_TR]),
        .o_full(l0_full), .o_ready(l0_ready), .o_empty(l0_empty));

  ififo #(.col(col), .bw(bw), .use_ram(infifo_ram), .ram_head(infifo_ram_head)) ififo_instance (
        .clk(clk), .reset(reset),
        .in(xmem_q), .out(ififo_out),
        .wr(inst[`INST_IFIFO_WR]), .rd(inst[`INST_IFIFO_RD]),
        .o_full(ififo_full), .o_ready(ififo_ready), .o_empty(ififo_empty));

  ofifo #(.col(col), .bw(psum_bw), .use_ram(ofifo_ram)) ofifo_instance (
        .clk(clk), .reset(reset),
        .in(array_out_s), .out(ofifo_out),
        .wr(array_valid), .rd(inst[`INST_OFIFO_RD]),
        .o_full(ofifo_full), .o_ready(ofifo_ready),
        .o_valid(ofifo_valid), .o_empty(ofifo_empty));

  // ------------------------------------------------------------------ Part A
  // North edge: each IFIFO weight sits in the low bw bits of its psum lane.
  // In WS the array ignores in_n (PR #1), so the IFIFO contents do not matter there.
  genvar c;
  generate
    for (c=0; c<col; c=c+1) begin : north_lane
      assign array_in_n[psum_bw*c +: psum_bw] =
             {{(psum_bw-bw){1'b0}}, ififo_out[bw*c +: bw]};
    end
  endgenerate

  mac_array #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row), .weight_rearm(weight_rearm),
              .fused(pe_fused)) mac_array_instance (
        .clk(clk), .reset(reset),
        .in_w(l0_out), .in_n(array_in_n),
        .inst_w(inst[`INST_EXECUTE:`INST_LOAD]),
        .out_s(array_out_s), .valid(array_valid),
        .mode(mode), .drain(inst[`INST_OS_DRAIN]),
        .act_signed(inst[`INST_ACT_SIGNED]));

  // ------------------------------------------------------------------ Part B
  sfu #(.bw(bw), .psum_bw(psum_bw), .col(col)) sfu_instance (
        .clk(clk), .reset(reset),
        .acc(inst[`INST_ACC]), .sfu_op(inst[`INST_SFU_OP]),
        .p_q(pmem_q), .x_q(xmem_q),
        .param_wr(inst[`INST_SFU_PARAM_WR]), .param_d(D_xmem),
        .sfp_out(sfp_out), .code_out(sfu_code));

  // ------------------------------------------------------------------ Part C
  mode_ctrl mode_ctrl_instance (
        .clk(clk), .reset(reset),
        .mode_req(inst[`INST_MODE]), .busy(busy),
        .mode(mode), .mode_err(mode_err));

  // Busy tracker (interfaces.md 13.4). Everything here is Part C state derived from
  // the control word and the FIFO empty flags; nothing reaches into another block.
  //
  // PENDING(PART-A): in-flight depth row+col taken from PR #1 timing, not from a merged main
  //   Assumes: last WS result reaches the OFIFO 16 clocks after the last execute; drain moves one row per cycle
  //   Swap: change localparam FLIGHT below if Part A changes the pipeline depth
  localparam FLIGHT = row + col;

  reg [7:0] inflight;      // cycles until every issued load/execute/drain token has left the mesh
  reg       os_tile_open;  // an OS tile has accumulated and has not been fully drained
  reg [7:0] drain_count;   // drain cycles since the tile was opened
  reg       acc_pending;   // the SFU update of last cycle's accumulate
  reg       ofifo_rd_q;    // a vector is being popped this cycle (OFIFO rd_en is registered)

  always @(posedge clk) begin
    if (reset) begin
      inflight     <= 8'd0;
      os_tile_open <= 1'b0;
      drain_count  <= 8'd0;
      acc_pending  <= 1'b0;
      ofifo_rd_q   <= 1'b0;
    end else begin
      if (inst[`INST_LOAD] | inst[`INST_EXECUTE] | inst[`INST_OS_DRAIN])
        inflight <= FLIGHT;
      else if (inflight != 8'd0)
        inflight <= inflight - 8'd1;

      if (inst[`INST_EXECUTE] & mode) begin
        os_tile_open <= 1'b1;
        drain_count  <= 8'd0;
      end else if (inst[`INST_OS_DRAIN] & os_tile_open) begin
        drain_count <= drain_count + 8'd1;
        if (drain_count + 8'd1 >= row) os_tile_open <= 1'b0;
      end

      acc_pending <= inst[`INST_ACC];
      ofifo_rd_q  <= inst[`INST_OFIFO_RD];
    end
  end

  // quiet: no operand queued and nothing moving in the mesh (an OS drain may start).
  // idle : quiet, no result waiting, no open OS tile, no SFU update pending.
  // Testbenches read both hierarchically instead of counting other parts' latencies.
  wire quiet = l0_empty & ififo_empty & (inflight == 8'd0);
  wire idle  = quiet & ofifo_empty & ~os_tile_open & ~acc_pending;

  assign busy = ~idle
              | inst[`INST_LOAD] | inst[`INST_EXECUTE]
              | inst[`INST_OS_DRAIN] | inst[`INST_ACC];

  // psum SRAM write data (ROADMAP: OFIFO in stage 5, SFU in stages 6 and 7).
  // The OFIFO pops one cycle after ofifo_rd, so the pmem write that stores a vector
  // comes one cycle after its ofifo_rd and selects ofifo_out through ofifo_rd_q.
  // Any other pmem write stores the SFU result (write-back).
  //
  // PENDING(DECISION): pmem_d selects ofifo_out one cycle after ofifo_rd (registered OFIFO rd_en, course template)
  //   Assumes: Part D's ofifo.v pops one edge after the cycle carrying ofifo_rd
  //   Swap: if ofifo.v pops in the same cycle, select on inst[`INST_OFIFO_RD] here and move the pmem write into the ofifo_rd word in tb/core_tb.v and tools/assemble_prog.py
  assign pmem_d = ofifo_rd_q ? ofifo_out : sfp_out;

  // Activation SRAM write data: SFU codes for layer chaining (x_src = 1), else the bus.
  assign xmem_d = inst[`INST_X_SRC] ? sfu_code : D_xmem;

endmodule
