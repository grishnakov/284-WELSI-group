// ncore_prog_tb.v : program player for ncore_top (N cores, shared control). OWNER: Part D
//
// Plays a statically scheduled N-core program, one line per clock, as core_prog_tb.v plays a
// single-core one. tools/ncore_merge.py writes the files from N single-core programs that have
// the same control stream (docs/multicore.md). Build with -DNCORE=<n> (default 2).
//
// program.txt : one line per clock cycle, three hex fields
//     <flags> <inst> <data>
//       flags  2 hex digits, the bits of core_prog_tb.v. Supported here: 0 RESET, 1 CHECK_SFP,
//              4 CHECK_MODE_ERR, 5 CHECK_PMEM, 6 CHECK_XMEM, 7 CHECK_XSRC; each check applies to
//              every core. The WAIT bits (2, 3) are refused: N-core programs are static only.
//       inst   11 hex digits, the 43-bit control word, shared by every core
//       data   8*N hex digits, the N data words concatenated, core N-1 first (leftmost) and
//              core 0 last (rightmost 8 digits): {d[N-1], ..., d[1], d[0]} as in Verilog
//     '#' lines are comments; "#! name <x>", "#! macs <n>" (summed) and "#! quiet" as in
//     core_prog_tb.v.
// expect.txt  : one line per check that needs a value, N hex values, core 0 first.
//
// +static (plusarg): fails nothing extra here (there are no WAIT bits), but checks at the line
// after each "#! quiet" that corelet `quiet` holds on every core, and turns on the physical
// monitors on every core (as core_prog_tb.v), including the SFU constants' 2-cycle rule of
// PR #36. +phys turns the monitors on alone.
//
// At the end every core's xmem is written to xmem_c<i>.hex ($writememh, 2048 words), so a host
// tool can decode the output map and compare it bit for bit with a 1-core run
// (tools/ncore_merge.py --digest). With N = 1 the player runs a single-core program and its
// cycle count is core_prog_tb's (lines + 2).
//
// Report: cycles, checks and mismatches (with the core), bus-word cycles (an xmem write from
// D_xmem, x_src = 0), SFU write-back cycles (x_src = 1), param-word cycles, useful MACs and
// utilisation over N*64 MAC slots. Prints TB_PASS ncore_prog_tb or TB_FAIL ncore_prog_tb.
`timescale 1ns/1ps
`include "core_defs.vh"
`include "stub_banner.vh"

module ncore_prog_tb;

parameter bw = 4;
`ifndef PSUM_BW
`define PSUM_BW 16
`endif
`ifndef NCORE
`define NCORE 2
`endif
`ifndef WEIGHT_REARM
`define WEIGHT_REARM 0
`endif
parameter psum_bw = `PSUM_BW;
parameter ncore = `NCORE;
parameter col = 8;
parameter row = 8;
parameter weight_rearm = `WEIGHT_REARM;
parameter max_report = 8;

localparam F_RESET = 0, F_CHECK_SFP = 1, F_WAIT_QUIET = 2, F_WAIT_OFIFO = 3,
           F_CHECK_MODE_ERR = 4, F_CHECK_PMEM = 5, F_CHECK_XMEM = 6, F_CHECK_XSRC = 7;
localparam DW = bw*row;          // 32
localparam OW = psum_bw*col;

reg clk = 0;
reg reset = 1;
reg [`INST_EXT_BW-1:0] inst = 0;
reg [ncore*DW-1:0] D_xmem = 0;
wire [ncore-1:0] ofifo_valid;
wire [ncore*OW-1:0] sfp_out;

ncore_top #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row), .ncore(ncore),
            .inst_bw(`INST_EXT_BW), .weight_rearm(weight_rearm))
  dut (.clk(clk), .reset(reset), .inst(inst), .D_xmem(D_xmem),
       .ofifo_valid(ofifo_valid), .sfp_out(sfp_out));

// ---- per-core probes (hierarchical names need constant indices: one generate block per core)
reg  [10:0] peek_p = 0;
reg  [10:0] peek_x = 0;
reg  [10:0] xcap_addr = 0;
reg         dump_now = 0;
reg         phys_mode = 0;
wire [ncore-1:0] quiet, ofifo_empty, mode_err;
wire [ncore*OW-1:0] pmem_peek;
wire [ncore*DW-1:0] xmem_peek, xmem_cap;
wire [ncore*bw*col-1:0] sfu_code;
reg  [ncore*bw*col-1:0] captured;
integer phys_bad [0:ncore-1];
integer k;
initial for (k = 0; k < ncore; k = k + 1) phys_bad[k] = 0;

genvar gi;
generate
  for (gi = 0; gi < ncore; gi = gi + 1) begin : probe
    assign quiet[gi]       = dut.core_num[gi].core_instance.corelet_instance.quiet;
    assign ofifo_empty[gi] = dut.core_num[gi].core_instance.corelet_instance.ofifo_empty;
    assign mode_err[gi]    = dut.core_num[gi].core_instance.mode_err;
    assign sfu_code[bw*col*gi +: bw*col] = dut.core_num[gi].core_instance.corelet_instance.sfu_code;
    assign xmem_peek[DW*gi +: DW] = dut.core_num[gi].core_instance.xmem_instance.memory[peek_x];
    assign xmem_cap[DW*gi +: DW]  = dut.core_num[gi].core_instance.xmem_instance.memory[xcap_addr];
    if (psum_bw*col == 128) begin : pk
      assign pmem_peek[OW*gi +: OW] = dut.core_num[gi].core_instance.pmem_course.pmem_instance.memory[peek_p];
    end else begin : pk
      assign pmem_peek[OW*gi +: OW] = dut.core_num[gi].core_instance.pmem_wide.pmem_instance.memory[peek_p];
    end

    // Physical monitors (as core_prog_tb.v), one set per core; counted, reported at the end.
    always @(posedge clk) if (phys_mode && reset !== 1'b1) begin
      if (dut.core_num[gi].core_instance.corelet_instance.ofifo_instance.rd_en === 1'b1 && ofifo_valid[gi] !== 1'b1)
        begin phys_bad[gi] = phys_bad[gi] + 1; $display("PHYS core %0d: OFIFO pop, vector partial", gi); end
      if (|(dut.core_num[gi].core_instance.corelet_instance.ofifo_instance.wr & dut.core_num[gi].core_instance.corelet_instance.ofifo_instance.full))
        begin phys_bad[gi] = phys_bad[gi] + 1; $display("PHYS core %0d: OFIFO overflow", gi); end
      if (|(dut.core_num[gi].core_instance.corelet_instance.l0_instance.rd_en & dut.core_num[gi].core_instance.corelet_instance.l0_instance.empty))
        begin phys_bad[gi] = phys_bad[gi] + 1; $display("PHYS core %0d: L0 pop of an empty row", gi); end
      if (dut.core_num[gi].core_instance.corelet_instance.l0_instance.wr === 1'b1 && dut.core_num[gi].core_instance.corelet_instance.l0_instance.o_full === 1'b1)
        begin phys_bad[gi] = phys_bad[gi] + 1; $display("PHYS core %0d: L0 write into a full row", gi); end
      if (|(dut.core_num[gi].core_instance.corelet_instance.ififo_instance.rd_en & dut.core_num[gi].core_instance.corelet_instance.ififo_instance.empty))
        begin phys_bad[gi] = phys_bad[gi] + 1; $display("PHYS core %0d: IFIFO pop of empty column", gi); end
      if (dut.core_num[gi].core_instance.corelet_instance.ififo_instance.wr === 1'b1 && dut.core_num[gi].core_instance.corelet_instance.ififo_instance.o_full === 1'b1)
        begin phys_bad[gi] = phys_bad[gi] + 1; $display("PHYS core %0d: IFIFO overflow", gi); end
    end

    // End-of-run xmem dump: xmem_c<i>.hex (i < 100).
    localparam [7:0] DIG0 = 8'd48 + gi % 10;
    localparam [7:0] DIG1 = 8'd48 + gi / 10;
    always @(posedge dump_now) begin
      if (gi < 10) $writememh({"xmem_c", DIG0, ".hex"}, dut.core_num[gi].core_instance.xmem_instance.memory);
      else         $writememh({"xmem_c", DIG1, DIG0, ".hex"}, dut.core_num[gi].core_instance.xmem_instance.memory);
    end
  end
endgenerate

always #0.5 clk = ~clk;

reg mode_err_seen = 0;
always @(posedge clk) if (|mode_err === 1'b1) mode_err_seen <= 1'b1;

integer prog_fd, exp_fd, cap_fd, r, lineno, i;
integer error = 0, mismatches = 0, first_mismatch = -1;
integer cycle = 0, checks = 0, macs = 0, macs_line = 0, lines_played = 0, expect_err1_lines = 0;
integer c_bus = 0, c_xsrc = 0, c_param = 0, c_reset = 0, c_exec = 0, c_load = 0, c_ofiford = 0, c_acc = 0;
integer static_quiet = 0;
reg     static_mode = 0, quiet_pending = 0, xcap_pending = 0, prev_mode = 0;
reg [8*1100:1] line;
reg [8*64:1]  prog_name;
reg [8*16:1]  directive;
reg [7:0]     flags;
reg [47:0]    inst_raw;
reg [16*DW-1:0] d_raw;           // up to 16 cores
reg [255:0]   exp_raw;

task report_mismatch;
  input integer core;
  input [8*32:1] kind;
  input [255:0] expected;
  input [255:0] actual;
  begin
    mismatches = mismatches + 1;
    error = 1;
    if (first_mismatch < 0) first_mismatch = cycle;
    if (mismatches <= max_report)
      $display("MISMATCH core %0d %0s at cycle %0d (program line %0d)\n  expected %h\n  actual   %h",
               core, kind, cycle, lineno, expected, actual);
  end
endtask

// SFU constants stable around a requant result (+static or +phys), as core_prog_tb.v (PR #36,
// interfaces.md 7): no sfu_param_wr in cycle W-2 or W-1 before a cycle W that consumes a REQUANT /
// REQUANT_MAXPOOL code (an x_src xmem write, a pmem write of sfp_out with no ofifo_rd in the word
// before, or a CHECK_SFP line). The control word is shared, so the condition is the same on every
// core; core 0's ofifo_rd_q stands for all.
reg [7:0] apply_flags = 0;
integer param_c1 = -100, param_c2 = -100;
integer sfu_param_bad = 0;
always @(posedge clk) begin
  if (phys_mode &&
      (inst[`INST_SFU_OP] == `SFU_OP_REQUANT || inst[`INST_SFU_OP] == `SFU_OP_REQUANT_MAXPOOL) &&
      ((inst[`INST_CEN_XMEM] === 1'b0 && inst[`INST_WEN_XMEM] === 1'b0 && inst[`INST_X_SRC] === 1'b1) ||
       (inst[`INST_CEN_PMEM] === 1'b0 && inst[`INST_WEN_PMEM] === 1'b0 &&
        dut.core_num[0].core_instance.corelet_instance.ofifo_rd_q !== 1'b1) ||
       apply_flags[F_CHECK_SFP]) &&
      ((param_c1 >= cycle - 2 && param_c1 <= cycle - 1) || (param_c2 >= cycle - 2 && param_c2 <= cycle - 1))) begin
    sfu_param_bad = sfu_param_bad + 1;
    report_mismatch(0, "phys: SFU constants unstable", 0, 1);
  end
  if (inst[`INST_SFU_PARAM_WR] === 1'b1) begin
    param_c2 = param_c1;
    param_c1 = cycle;
  end
  apply_flags = 0;
end

task read_expect;            // the next value of the current expect line (core order)
  integer rr;
  begin
    rr = $fscanf(exp_fd, "%h", exp_raw);
    if (rr != 1) begin
      $display("ERROR expect.txt ran out at program line %0d", lineno);
      error = 1;
      exp_raw = {256{1'bx}};
    end
  end
endtask

task check_xsrc;             // deferred half of CHECK_XSRC: xmem now holds the captured code
  integer c;
  begin
    if (xcap_pending) begin
      #0.01;
      for (c = 0; c < ncore; c = c + 1) begin
        checks = checks + 1;
        if (^captured[bw*col*c +: bw*col] === 1'bx || xmem_cap[DW*c +: DW] !== captured[bw*col*c +: bw*col])
          report_mismatch(c, "xmem<-code_out", captured[bw*col*c +: bw*col], xmem_cap[DW*c +: DW]);
      end
      xcap_pending = 0;
    end
  end
endtask

initial begin
  `STUB_BANNER;
  if (!$test$plusargs("NO_VCD")) begin
    $dumpfile("ncore_prog_tb.vcd");
    $dumpvars(0, ncore_prog_tb);
  end
  prog_name = "unnamed";
  if ($test$plusargs("static")) static_mode = 1;
  if ($test$plusargs("static") || $test$plusargs("phys")) phys_mode = 1;
  if (ncore > 16) begin
    $display("FATAL ncore_prog_tb: at most 16 cores (data field width)");
    $display("TB_FAIL ncore_prog_tb"); $finish;
  end

  prog_fd = $fopen("program.txt", "r");
  exp_fd  = $fopen("expect.txt", "r");
  if (prog_fd == 0 || exp_fd == 0) begin
    $display("FATAL ncore_prog_tb: program.txt or expect.txt missing in the run directory");
    $display("TB_FAIL ncore_prog_tb");
    $finish;
  end

  cap_fd = $fopen("captures.txt", "w");   // every x_src write and every CHECK_SFP value, per core
  inst = 0;
  inst[`INST_CEN_XMEM] = 1; inst[`INST_WEN_XMEM] = 1; inst[`INST_CEN_PMEM] = 1; inst[`INST_WEN_PMEM] = 1;
  lineno = 0;
  while (!$feof(prog_fd)) begin
    line = 0;
    r = $fgets(line, prog_fd);
    lineno = lineno + 1;
    if (r > 0) begin
      if ($sscanf(line, "#! macs %d", macs_line) == 1) macs = macs + macs_line;
      else if ($sscanf(line, "#! name %s", prog_name) == 1) ;
      else if ($sscanf(line, "#! %s", directive) == 1) begin
        if (directive == "quiet") quiet_pending = 1;
        if (directive == "rearm" && weight_rearm == 0) begin
          $display("ERROR program line %0d: a weight re-arm program (#! rearm) on a default core", lineno);
          $display("TB_FAIL ncore_prog_tb");
          $finish;
        end
      end
      else if ($sscanf(line, "%h %h %h", flags, inst_raw, d_raw) == 3) begin
        @(negedge clk);
        check_xsrc;
        if (flags[F_WAIT_QUIET] | flags[F_WAIT_OFIFO]) begin
          $display("ERROR program line %0d: WAIT bit in an N-core program (static only)", lineno);
          error = 1;
        end
        if (quiet_pending && static_mode) begin
          static_quiet = static_quiet + 1;
          for (i = 0; i < ncore; i = i + 1)
            if (quiet[i] !== 1'b1) report_mismatch(i, "static: not quiet", 1, quiet[i]);
        end
        quiet_pending = 0;
        // mode change with unstored results (as core_prog_tb.v)
        if (inst_raw[`INST_MODE] !== prev_mode && !flags[F_RESET])
          for (i = 0; i < ncore; i = i + 1)
            if (ofifo_empty[i] !== 1'b1) report_mismatch(i, "ofifo empty at mode change", 1, ofifo_empty[i]);
        prev_mode = inst_raw[`INST_MODE];
        // apply
        apply_flags = flags;
        inst = inst_raw[`INST_EXT_BW-1:0]; D_xmem = d_raw[ncore*DW-1:0]; reset = flags[F_RESET];
        cycle = cycle + 1;
        lines_played = lines_played + 1;
        if (flags[F_RESET]) c_reset = c_reset + 1;
        if (inst[`INST_LOAD]) c_load = c_load + 1;
        if (inst[`INST_EXECUTE]) c_exec = c_exec + 1;
        if (inst[`INST_OFIFO_RD]) c_ofiford = c_ofiford + 1;
        if (inst[`INST_ACC]) c_acc = c_acc + 1;
        if (!inst[`INST_CEN_XMEM] && !inst[`INST_WEN_XMEM]) begin
          if (inst[`INST_X_SRC]) c_xsrc = c_xsrc + 1; else c_bus = c_bus + 1;
        end
        if (inst[`INST_SFU_PARAM_WR]) c_param = c_param + 1;
        #0.1;
        if (flags[F_CHECK_XSRC]) begin
          if (inst[`INST_X_SRC] !== 1'b1 || inst[`INST_CEN_XMEM] !== 1'b0 || inst[`INST_WEN_XMEM] !== 1'b0) begin
            $display("ERROR program line %0d: CHECK_XSRC on a word that is not an x_src = 1 xmem write", lineno);
            error = 1;
          end
          captured = sfu_code;
          xcap_addr = inst[`INST_A_XMEM];
          xcap_pending = 1;
        end
        if (inst[`INST_X_SRC] === 1'b1 && inst[`INST_CEN_XMEM] === 1'b0 && inst[`INST_WEN_XMEM] === 1'b0)
          for (i = 0; i < ncore; i = i + 1)
            $fdisplay(cap_fd, "%0d x %h", i, sfu_code[bw*col*i +: bw*col]);
        if (flags[F_CHECK_SFP])
          for (i = 0; i < ncore; i = i + 1) begin
            checks = checks + 1;
            $fdisplay(cap_fd, "%0d s %h", i, sfp_out[OW*i +: OW]);
            read_expect;
            if (sfp_out[OW*i +: OW] !== exp_raw[OW-1:0]) report_mismatch(i, "sfp_out", exp_raw, sfp_out[OW*i +: OW]);
          end
        if (flags[F_CHECK_PMEM]) begin
          peek_p = inst[`INST_A_PMEM];
          #0.01;
          for (i = 0; i < ncore; i = i + 1) begin
            checks = checks + 1;
            read_expect;
            if (pmem_peek[OW*i +: OW] !== exp_raw[OW-1:0]) report_mismatch(i, "pmem", exp_raw, pmem_peek[OW*i +: OW]);
          end
        end
        if (flags[F_CHECK_XMEM]) begin
          peek_x = inst[`INST_A_XMEM];
          #0.01;
          for (i = 0; i < ncore; i = i + 1) begin
            checks = checks + 1;
            read_expect;
            if (xmem_peek[DW*i +: DW] !== exp_raw[DW-1:0]) report_mismatch(i, "xmem", exp_raw, xmem_peek[DW*i +: DW]);
          end
        end
        if (flags[F_CHECK_MODE_ERR])
          for (i = 0; i < ncore; i = i + 1) begin
            checks = checks + 1;
            read_expect;
            if (exp_raw[0] === 1'b1) expect_err1_lines = expect_err1_lines + 1;
            if (mode_err[i] !== exp_raw[0]) report_mismatch(i, "mode_err", exp_raw, mode_err[i]);
          end
      end
    end
  end

  $fclose(cap_fd);
  // two trailing idle cycles so the last word's effects land (as core_prog_tb.v)
  @(negedge clk); check_xsrc;
  inst[`INST_CEN_XMEM] = 1; inst[`INST_WEN_XMEM] = 1; inst[`INST_CEN_PMEM] = 1; inst[`INST_WEN_PMEM] = 1;
  inst[`INST_LOAD] = 0; inst[`INST_EXECUTE] = 0; inst[`INST_L0_WR] = 0; inst[`INST_L0_RD] = 0;
  inst[`INST_IFIFO_RD] = 0; inst[`INST_IFIFO_WR] = 0; inst[`INST_OFIFO_RD] = 0; inst[`INST_ACC] = 0;
  inst[`INST_OS_DRAIN] = 0; inst[`INST_X_SRC] = 0; inst[`INST_SFU_PARAM_WR] = 0; inst[`INST_L0_TR] = 0;
  D_xmem = 0; reset = 0; cycle = cycle + 1;
  @(negedge clk); cycle = cycle + 1;
  @(negedge clk);
  dump_now = 1;
  #0.1;

  if (mode_err_seen && expect_err1_lines == 0) begin
    $display("ERROR mode_err rose during the run, but the program expects no mode error");
    error = 1;
  end
  if (checks == 0) begin
    $display("ERROR the program contains no checks");
    error = 1;
  end
  for (i = 0; i < ncore; i = i + 1)
    if (phys_bad[i] != 0) begin
      $display("ERROR core %0d: %0d physical-monitor violations", i, phys_bad[i]);
      error = 1;
    end

  $display("---- ncore_prog_tb report: %0s", prog_name);
  $display("cores %0d (one shared control word, %0d data words per cycle)", ncore, ncore);
  $display("program lines %0d; static schedule: cycles = lines + 2 trailing idle", lines_played);
  if (static_mode)
    $display("static schedule check (+static): %0d quiet points checked on %0d cores", static_quiet, ncore);
  $display("cycles %0d  checks %0d  mismatches %0d  first mismatch at cycle %0d",
           cycle, checks, mismatches, first_mismatch);
  $display("counters: bus_wr %0d  xsrc_wr %0d  param_wr %0d  load %0d  execute %0d  ofifo_rd %0d  acc %0d  reset %0d",
           c_bus, c_xsrc, c_param, c_load, c_exec, c_ofiford, c_acc, c_reset);
  if (cycle > 0)
    $display("useful MACs %0d  utilisation %0d.%02d%% of %0d MAC slots (%0d cores)",
             macs, (macs*64'd100)/(ncore*row*col*cycle), ((macs*64'd10000)/(ncore*row*col*cycle))%100,
             ncore*row*col*cycle, ncore);
  $display("mode_err seen during run %b", mode_err_seen);
  `STUB_BANNER;
  if (error == 0) $display("TB_PASS ncore_prog_tb");
  else            $display("TB_FAIL ncore_prog_tb");
  $finish;
end

endmodule
