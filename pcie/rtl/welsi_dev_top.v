// welsi_dev_top.v : the WELSI core as a PCIe device (everything that would be our logic
// on an FPGA). Contract: pcie/docs/device.md, pcie/include/welsi_hw.h.
//
//   BAR0 register bus  -> CSRs (job registers, status, errors, interrupt)
//   DMA read requester -> command FIFO -> sequencer (one entry per core clock)
//   core clock gate    -> corelet + xmem + pmem (hardware/rtl, unchanged, as in core.v)
//   capture register   -> result FIFO  -> DMA write requester
//
// One free-running bus clock `clk`, synchronous active-high reset `rst` (bus side only;
// the core is reset by RESET entries, as under core_prog_tb). The core runs on `core_clk`,
// the bus clock gated by `fire`: an entry is on the core's inputs, it is legal, and its
// captures can be stored. A program therefore sees exactly the cycles it contains:
// entry n is on the core's inputs during core cycle n and is sampled by the core-clock
// edge that ends it (device.md 4).
//
// Interfaces to the PCIe hard-IP stand-in (pcie/sim, behavioural C++):
//   register bus  csr_wr / csr_rd with csr_addr (byte offset) and csr_wdata, one cycle
//                 each; csr_rdata is combinational from csr_addr. Read side effects
//                 (CYCLES_HI latch) happen at the edge that ends a csr_rd cycle.
//   DMA read      dmar_req holds dmar_addr / dmar_len (entries of 16 bytes) until a
//                 dmar_ack cycle. The data come back as dmar_len beats (dmar_valid,
//                 dmar_data = one struct welsi_cmd, little endian), the last one with
//                 dmar_last; a failed read is one beat with dmar_err and dmar_last.
//                 At most one request is outstanding.
//   DMA write     dmaw_req holds dmaw_addr / dmaw_data (one struct welsi_res) until a
//                 dmaw_ack cycle, which carries dmaw_err if the write failed.
//   irq           level: IRQ_EN && IRQ_STATUS != 0.
//   active        the device needs clocks (a job runs, or a DMA read is still draining).
//   clk_hz        strap: the bus clock frequency in Hz, shown in CLK_HZ (v1.1). Driven by the
//                 stand-in (welsi_dev_set_clk_hz); on a board, a constant from the clock plan.
//
// The stand-in may space DMA read beats and hold dmaw_ack (it models the link's bandwidth,
// device.md 7); the logic here only sees fewer beats / acks per clock. JOB_CLOCKS counts the
// bus clocks a job is BUSY, so JOB_CLOCKS - CMD_DONE is the time the core clock was gated.
//
// Verilog-2001, in the style of hardware/rtl.

`include "core_defs.vh"
`include "welsi_regs.vh"

module welsi_dev_top (clk, rst,
                      csr_wr, csr_rd, csr_addr, csr_wdata, csr_rdata,
                      dmar_req, dmar_addr, dmar_len, dmar_ack,
                      dmar_valid, dmar_data, dmar_last, dmar_err,
                      dmaw_req, dmaw_addr, dmaw_data, dmaw_ack, dmaw_err,
                      irq, active, clk_hz);

  parameter psum_bw  = 24;     // 24: the device; 16: replay of the 16-bit regression programs
  parameter bw       = 4;
  parameter col      = 8;
  parameter row      = 8;
  parameter cmdq_aw  = 6;      // command FIFO: 2**6 = 64 entries
  parameter resq_aw  = 4;      // result FIFO: 16 entries
  parameter rd_burst = 32;     // entries per DMA read request, <= 2**cmdq_aw

  localparam PW = psum_bw*col; // sfp_out / pmem word, at most 192 bits (result data)
  localparam XW = bw*row;      // xmem word, 32 bits

  input          clk;
  input          rst;
  input          csr_wr;
  input          csr_rd;
  /* verilator lint_off UNUSEDSIGNAL */
  input  [11:0]  csr_addr;           // byte offset; [1:0] unused, registers are 32-bit aligned
  /* verilator lint_on UNUSEDSIGNAL */
  input  [31:0]  csr_wdata;
  output [31:0]  csr_rdata;
  output         dmar_req;
  output [63:0]  dmar_addr;
  output [15:0]  dmar_len;
  input          dmar_ack;
  input          dmar_valid;
  input  [127:0] dmar_data;
  input          dmar_last;
  input          dmar_err;
  output         dmaw_req;
  output [63:0]  dmaw_addr;
  output [255:0] dmaw_data;
  input          dmaw_ack;
  input          dmaw_err;
  output         irq;
  output         active;
  input  [31:0]  clk_hz;

  // ================================================================ state
  // configuration registers (RW)
  reg        irq_en;
  reg [63:0] prog_addr;
  reg [31:0] prog_len;
  reg [63:0] res_addr;
  reg [31:0] res_cap;
  // status
  reg        busy;
  reg        done;
  reg        irq_done;              // IRQ_STATUS.DONE
  reg [3:0]  err;
  reg [31:0] res_count;             // result entries written (DMA acknowledged)
  reg [31:0] cmd_done;              // command entries played
  reg [63:0] cycles;                // core clocks since power-on / SOFT_RESET
  reg [31:0] cycles_hi_l;
  reg [63:0] job_clocks;            // bus clocks BUSY since START (v1.1)
  reg [31:0] job_clocks_hi_l;
  // job (latched at START)
  reg [31:0] job_len;
  reg [63:0] job_fetch_addr;
  reg [31:0] job_fetch_left;
  reg [63:0] job_res_addr;
  reg [31:0] job_res_cap;
  reg [31:0] res_alloc;             // captures given a result slot
  reg        halt;                  // error: play nothing more, drain, then finish
  reg        wr_fail;               // a result write failed: drop the remaining results
  // DMA read requester
  reg        rd_req;
  reg        rd_pend;               // request issued, last beat not yet seen
  reg        rd_drop;               // beats of a request from before SOFT_RESET
  reg [63:0] rd_addr_q;
  reg [15:0] rd_len_q;
  // sequencer: the entry on the core's inputs
  reg        cur_valid;
  reg [63:0] cur_w0;
  reg [31:0] cur_d;
  reg [31:0] cur_tag;
  // capture register: the captures of one command until they are in the result FIFO
  reg          cap_valid;
  reg          cap_needq;           // XQ / PQ are sampled at the next bus edge
  reg [4:0]    cap_flags;           // remaining, in the order SFP XD XQ PQ STAT
  reg [31:0]   cap_tag;
  reg [PW-1:0] cap_sfp;
  reg [XW-1:0] cap_xd;
  reg [XW-1:0] cap_xq;
  reg [PW-1:0] cap_pq;
  reg [1:0]    cap_stat;
  reg          mode_err_q;

  // ================================================================ core
  wire          core_clk;
  wire [`INST_EXT_BW-1:0] inst = cur_w0[`INST_EXT_BW-1:0];
  wire          core_reset = cur_w0[`WCMD_RESET];
  wire [XW-1:0] xmem_d, xmem_q;
  wire [PW-1:0] pmem_d, pmem_q;
  wire          ofifo_valid;
  wire [PW-1:0] sfp_out;
  wire          mode_err;

  corelet #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row)) corelet_instance (
        .clk(core_clk), .reset(core_reset),
        .inst(inst),
        .D_xmem(cur_d),
        .xmem_q(xmem_q), .pmem_q(pmem_q),
        .xmem_d(xmem_d), .pmem_d(pmem_d),
        .ofifo_valid(ofifo_valid),
        .sfp_out(sfp_out),
        .mode_err(mode_err));

  sram_32b_w2048 xmem_instance (
        .CLK(core_clk), .D(xmem_d), .Q(xmem_q),
        .CEN(inst[`INST_CEN_XMEM]), .WEN(inst[`INST_WEN_XMEM]),
        .A(inst[`INST_A_XMEM]));

  generate
    if (PW == 128) begin : pmem_course
      sram_128b_w2048 pmem_instance (
            .CLK(core_clk), .D(pmem_d), .Q(pmem_q),
            .CEN(inst[`INST_CEN_PMEM]), .WEN(inst[`INST_WEN_PMEM]),
            .A(inst[`INST_A_PMEM]));
    end else begin : pmem_wide
      sram_w2048 #(.width(PW)) pmem_instance (
            .CLK(core_clk), .D(pmem_d), .Q(pmem_q),
            .CEN(inst[`INST_CEN_PMEM]), .WEN(inst[`INST_WEN_PMEM]),
            .A(inst[`INST_A_PMEM]));
    end
  endgenerate

  // ================================================================ register bus
  wire [9:0] csr_idx    = csr_addr[11:2];
  wire       wr_ctrl    = csr_wr & (csr_idx == `WREG_CTRL);
  wire       soft_reset = wr_ctrl & csr_wdata[`WCTRL_SOFT_RESET];
  wire       start      = wr_ctrl & csr_wdata[`WCTRL_START] & ~csr_wdata[`WCTRL_SOFT_RESET] & ~busy;
  wire [3:0] err_w1c    = (csr_wr & (csr_idx == `WREG_ERR)) ? csr_wdata[3:0] : 4'd0;
  wire       irq_w1c    = csr_wr & (csr_idx == `WREG_IRQ_STATUS) & csr_wdata[0];

  localparam [31:0] ROW32 = row, COL32 = col, PSUM32 = psum_bw, BW32 = bw;
  localparam [7:0]  CAP_ROWS = ROW32[7:0];
  localparam [7:0]  CAP_COLS = COL32[7:0];
  localparam [7:0]  CAP_PSUM = PSUM32[7:0];
  localparam [7:0]  CAP_ACT  = BW32[7:0];

  reg [31:0] rdata;
  always @(*) begin
    rdata = 32'd0;
    case (csr_idx)
      `WREG_ID:           rdata = `WELSI_ID_VALUE;
      `WREG_VERSION:      rdata = `WELSI_VERSION_VALUE;
      `WREG_CAPS:         rdata = {CAP_ACT, CAP_PSUM, CAP_COLS, CAP_ROWS};
      `WREG_CTRL:         rdata[`WCTRL_IRQ_EN] = irq_en;
      `WREG_STATUS: begin
                          rdata[`WSTAT_BUSY]        = busy;
                          rdata[`WSTAT_DONE]        = done;
                          rdata[`WSTAT_ERROR]       = |err;
                          rdata[`WSTAT_MODE_ERR]    = mode_err;
                          rdata[`WSTAT_OFIFO_VALID] = ofifo_valid;
                        end
      `WREG_ERR:          rdata[3:0] = err;
      `WREG_IRQ_STATUS:   rdata[0] = irq_done;
      `WREG_PROG_ADDR_LO: rdata = prog_addr[31:0];
      `WREG_PROG_ADDR_HI: rdata = prog_addr[63:32];
      `WREG_PROG_LEN:     rdata = prog_len;
      `WREG_RES_ADDR_LO:  rdata = res_addr[31:0];
      `WREG_RES_ADDR_HI:  rdata = res_addr[63:32];
      `WREG_RES_CAP:      rdata = res_cap;
      `WREG_RES_COUNT:    rdata = res_count;
      `WREG_CMD_DONE:     rdata = cmd_done;
      `WREG_CYCLES_LO:    rdata = cycles[31:0];
      `WREG_CYCLES_HI:    rdata = cycles_hi_l;
      `WREG_CLK_HZ:       rdata = clk_hz;
      `WREG_JOB_CLOCKS_LO: rdata = job_clocks[31:0];
      `WREG_JOB_CLOCKS_HI: rdata = job_clocks_hi_l;
      default:            rdata = 32'd0;
    endcase
  end
  assign csr_rdata = rdata;

  // ================================================================ FIFOs
  wire [127:0]     cmdq_dout;
  wire [cmdq_aw:0] cmdq_count;
  wire             cmdq_empty;
  /* verilator lint_off UNUSEDSIGNAL */
  wire             cmdq_full;         // never reached: a read is requested only into free space
  /* verilator lint_on UNUSEDSIGNAL */
  wire             cmdq_push, cmdq_pop, cmdq_flush;

  welsi_fifo #(.w(128), .aw(cmdq_aw)) cmdq (
        .clk(clk), .rst(rst), .flush(cmdq_flush),
        .push(cmdq_push), .din(dmar_data),
        .pop(cmdq_pop), .dout(cmdq_dout),
        .count(cmdq_count), .empty(cmdq_empty), .full(cmdq_full));

  wire [255:0]     resq_din;
  wire [255:0]     resq_dout;
  /* verilator lint_off UNUSEDSIGNAL */
  wire [resq_aw:0] resq_count;        // only empty / full are needed on this side
  /* verilator lint_on UNUSEDSIGNAL */
  wire             resq_empty, resq_full;
  wire             resq_push, resq_pop, resq_flush;

  welsi_fifo #(.w(256), .aw(resq_aw)) resq (
        .clk(clk), .rst(rst), .flush(resq_flush),
        .push(resq_push), .din(resq_din),
        .pop(resq_pop), .dout(resq_dout),
        .count(resq_count), .empty(resq_empty), .full(resq_full));

  // ================================================================ sequencer
  wire [4:0] cur_caps = cur_w0[`WCMD_CAP];
  wire       cur_bad  = |(cur_w0 & `WCMD_RSVD_MASK);
  wire       run      = busy & ~halt;

  // The clock gate enable. An entry with captures waits until the capture register
  // is free; SOFT_RESET in this cycle wins over playing the entry.
  wire fire = run & cur_valid & ~cur_bad & ((cur_caps == 5'd0) | ~cap_valid) & ~soft_reset & ~rst;

  welsi_icg core_icg (.clk(clk), .en(fire), .gclk(core_clk));

  // Result slots: a capture that finds the buffer full is lost and stops the job; the
  // ones before it (in result order) still get their slots.
  function [2:0] popc5;
    input [4:0] f;
    begin
      popc5 = {2'b00, f[0]} + {2'b00, f[1]} + {2'b00, f[2]} + {2'b00, f[3]} + {2'b00, f[4]};
    end
  endfunction

  function [4:0] keep_first;     // the first n set bits of f, from bit 0 up
    input [4:0] f;
    input [2:0] n;
    integer i;
    reg [2:0] c;
    begin
      keep_first = 5'd0;
      c = 3'd0;
      for (i = 0; i < 5; i = i + 1)
        if (f[i] && c < n) begin
          keep_first[i] = 1'b1;
          c = c + 3'd1;
        end
    end
  endfunction

  wire [31:0] res_avail = job_res_cap - res_alloc;
  wire [2:0]  ncap      = popc5(cur_caps);
  wire        ovf       = ({29'd0, ncap} > res_avail);
  wire [2:0]  nkeep     = ovf ? res_avail[2:0] : ncap;
  wire [4:0]  caps_kept = keep_first(cur_caps, nkeep);

  // The entry register takes the FIFO head when it is empty or is being played.
  wire cur_take = ~cur_valid | fire;
  assign cmdq_pop = cur_take & run & ~cmdq_empty & ~soft_reset;

  // ================================================================ DMA read
  localparam [cmdq_aw:0] CMDQ_DEPTH = 1 << cmdq_aw;
  wire [cmdq_aw:0] cmdq_free = CMDQ_DEPTH - cmdq_count;
  wire [31:0]      rd_want   = (job_fetch_left < rd_burst) ? job_fetch_left : rd_burst;
  wire             rd_go     = run & ~rd_pend & (job_fetch_left != 32'd0)
                               & ({{(31-cmdq_aw){1'b0}}, cmdq_free} >= rd_want) & ~soft_reset;
  wire             beat_ok   = dmar_valid & ~dmar_err & ~rd_drop;

  assign dmar_req  = rd_req;
  assign dmar_addr = rd_addr_q;
  assign dmar_len  = rd_len_q;
  assign cmdq_push = beat_ok & run & ~soft_reset;

  // ================================================================ capture -> results
  wire [4:0] cap_sel = cap_flags & (~cap_flags + 5'd1);    // lowest remaining flag

  wire [191:0] sfp192, pq192;
  generate
    if (PW < 192) begin : widen
      assign sfp192 = {{(192-PW){1'b0}}, cap_sfp};
      assign pq192  = {{(192-PW){1'b0}}, cap_pq};
    end else begin : same
      assign sfp192 = cap_sfp;
      assign pq192  = cap_pq;
    end
  endgenerate

  reg [7:0]   res_kind;
  reg [191:0] res_data;
  always @(*) begin
    res_kind = `WRES_STAT;
    res_data = {190'd0, cap_stat};
    if (cap_sel[`WCAP_SFP]) begin
      res_kind = `WRES_SFP;  res_data = sfp192;
    end else if (cap_sel[`WCAP_XD]) begin
      res_kind = `WRES_XD;   res_data = {160'd0, cap_xd};
    end else if (cap_sel[`WCAP_XQ]) begin
      res_kind = `WRES_XQ;   res_data = {160'd0, cap_xq};
    end else if (cap_sel[`WCAP_PQ]) begin
      res_kind = `WRES_PQ;   res_data = pq192;
    end
  end

  assign resq_din  = {res_data, cap_tag, 24'd0, res_kind};
  assign resq_push = busy & cap_valid & ~cap_needq & ~wr_fail & ~soft_reset;

  // ================================================================ DMA write
  assign dmaw_req  = busy & ~resq_empty & ~wr_fail;
  assign dmaw_addr = job_res_addr + {27'd0, res_count, 5'd0};
  assign dmaw_data = resq_dout;
  assign resq_pop  = dmaw_req & dmaw_ack;

  // ================================================================ job end
  wire all_played = (cmd_done == job_len);
  wire finish = busy & (halt | all_played) & ~cap_valid & (resq_empty | wr_fail)
                & ~rd_pend & ~soft_reset;

  assign cmdq_flush = soft_reset | finish;
  assign resq_flush = soft_reset | finish;

  wire [3:0] err_set;
  assign err_set[`WERR_RES_OVERFLOW] = fire & ovf;
  assign err_set[`WERR_DMA]          = (busy & dmar_valid & dmar_err & ~rd_drop)
                                     | (dmaw_req & dmaw_ack & dmaw_err);
  assign err_set[`WERR_BAD_CMD]      = run & cur_valid & cur_bad;
  assign err_set[`WERR_MODE]         = mode_err & ~mode_err_q;

  assign irq    = irq_en & irq_done;
  assign active = busy | rd_pend;

  // ================================================================ registers
  always @(posedge clk) begin
    if (rst) begin
      irq_en         <= 1'b0;
      prog_addr      <= 64'd0;
      prog_len       <= 32'd0;
      res_addr       <= 64'd0;
      res_cap        <= 32'd0;
      busy           <= 1'b0;
      done           <= 1'b0;
      irq_done       <= 1'b0;
      err            <= 4'd0;
      res_count      <= 32'd0;
      cmd_done       <= 32'd0;
      cycles         <= 64'd0;
      cycles_hi_l    <= 32'd0;
      job_clocks     <= 64'd0;
      job_clocks_hi_l <= 32'd0;
      job_len        <= 32'd0;
      job_fetch_addr <= 64'd0;
      job_fetch_left <= 32'd0;
      job_res_addr   <= 64'd0;
      job_res_cap    <= 32'd0;
      res_alloc      <= 32'd0;
      halt           <= 1'b0;
      wr_fail        <= 1'b0;
      rd_req         <= 1'b0;
      rd_pend        <= 1'b0;
      rd_drop        <= 1'b0;
      rd_addr_q      <= 64'd0;
      rd_len_q       <= 16'd0;
      cur_valid      <= 1'b0;
      cur_w0         <= 64'd0;
      cur_d          <= 32'd0;
      cur_tag        <= 32'd0;
      cap_valid      <= 1'b0;
      cap_needq      <= 1'b0;
      cap_flags      <= 5'd0;
      mode_err_q     <= 1'b0;
    end else begin
      mode_err_q <= mode_err;

      // ---------------------------------------------------- configuration writes
      if (csr_wr) begin
        case (csr_idx)
          `WREG_CTRL:         irq_en          <= csr_wdata[`WCTRL_IRQ_EN];
          `WREG_PROG_ADDR_LO: prog_addr[31:0]  <= csr_wdata;
          `WREG_PROG_ADDR_HI: prog_addr[63:32] <= csr_wdata;
          `WREG_PROG_LEN:     prog_len        <= csr_wdata;
          `WREG_RES_ADDR_LO:  res_addr[31:0]   <= csr_wdata;
          `WREG_RES_ADDR_HI:  res_addr[63:32]  <= csr_wdata;
          `WREG_RES_CAP:      res_cap         <= csr_wdata;
          default: ;
        endcase
      end
      if (csr_rd & (csr_idx == `WREG_CYCLES_LO)) cycles_hi_l <= cycles[63:32];
      if (csr_rd & (csr_idx == `WREG_JOB_CLOCKS_LO)) job_clocks_hi_l <= job_clocks[63:32];

      // ---------------------------------------------------- errors, interrupt status
      if (soft_reset) begin
        err      <= 4'd0;
        irq_done <= 1'b0;
      end else begin
        err      <= (err & ~err_w1c) | err_set;
        irq_done <= (irq_done & ~irq_w1c) | finish | (start & (prog_len == 32'd0));
      end

      // ---------------------------------------------------- job control
      if (soft_reset) begin
        busy      <= 1'b0;
        done      <= 1'b0;
        res_count <= 32'd0;
        cmd_done  <= 32'd0;
        cycles    <= 64'd0;
        job_clocks <= 64'd0;
        halt      <= 1'b0;
        wr_fail   <= 1'b0;
      end else if (start) begin
        busy           <= (prog_len != 32'd0);
        done           <= (prog_len == 32'd0);    // PROG_LEN = 0 finishes at once
        res_count      <= 32'd0;
        cmd_done       <= 32'd0;
        job_len        <= prog_len;
        job_fetch_addr <= prog_addr;
        job_fetch_left <= prog_len;
        job_res_addr   <= res_addr;
        job_res_cap    <= res_cap;
        res_alloc      <= 32'd0;
        job_clocks     <= 64'd0;
        halt           <= 1'b0;
        wr_fail        <= 1'b0;
      end else begin
        if (busy) job_clocks <= job_clocks + 64'd1;   // every clock of the job, finish included
        if (finish) begin
          busy <= 1'b0;
          done <= 1'b1;
          halt <= 1'b0;
        end else if (busy & (|err_set[2:0])) begin
          halt <= 1'b1;
        end
        if (fire) begin
          cmd_done  <= cmd_done + 32'd1;
          cycles    <= cycles + 64'd1;
          res_alloc <= res_alloc + {29'd0, popc5(caps_kept)};
        end
        if (resq_pop & ~dmaw_err) res_count <= res_count + 32'd1;
        if (resq_pop &  dmaw_err) wr_fail <= 1'b1;
        if (rd_go) begin
          job_fetch_addr <= job_fetch_addr + {32'd0, rd_want[27:0], 4'd0};
          job_fetch_left <= job_fetch_left - rd_want;
        end
      end

      // ---------------------------------------------------- DMA read requester
      // rd_pend / rd_drop survive SOFT_RESET: an accepted request always delivers its
      // beats, and the ones from before the reset are dropped.
      if (rd_go) begin
        rd_req    <= 1'b1;
        rd_pend   <= 1'b1;
        rd_addr_q <= job_fetch_addr;
        rd_len_q  <= rd_want[15:0];
      end else if (rd_req & dmar_ack) begin
        rd_req <= 1'b0;
      end
      if (dmar_valid & (dmar_last | dmar_err)) begin
        rd_pend <= 1'b0;
        rd_drop <= 1'b0;
      end else if (soft_reset & rd_pend) begin
        rd_drop <= 1'b1;
      end

      // ---------------------------------------------------- entry register
      if (soft_reset | finish) begin
        cur_valid <= 1'b0;
      end else if (cur_take) begin
        cur_valid <= cmdq_pop;
        if (cmdq_pop) begin
          cur_w0  <= cmdq_dout[`WCMD_W0];
          cur_d   <= cmdq_dout[`WCMD_D];
          cur_tag <= cmdq_dout[`WCMD_TAG];
        end
      end

      // ---------------------------------------------------- capture register
      if (soft_reset | finish) begin
        cap_valid <= 1'b0;
        cap_needq <= 1'b0;
      end else if (fire & (caps_kept != 5'd0)) begin
        // values during the cycle that this edge ends (XQ / PQ: after it, below)
        cap_valid <= 1'b1;
        cap_flags <= caps_kept;
        cap_tag   <= cur_tag;
        cap_sfp   <= sfp_out;
        cap_xd    <= xmem_d;
        cap_stat  <= {ofifo_valid, mode_err};
        cap_needq <= caps_kept[`WCAP_XQ] | caps_kept[`WCAP_PQ];
      end else if (cap_needq) begin
        // first bus edge after the capturing core edge: SRAM outputs after that edge
        cap_xq    <= xmem_q;
        cap_pq    <= pmem_q;
        cap_needq <= 1'b0;
      end else if (cap_valid & wr_fail) begin
        cap_valid <= 1'b0;                     // results are being dropped
      end else if (cap_valid & ~resq_full) begin
        cap_flags <= cap_flags & ~cap_sel;
        if (cap_flags == cap_sel) cap_valid <= 1'b0;
      end
    end
  end

endmodule
