// core_prog_tb.v : program player for one core.                      OWNER: Part C
//
// The controller for everything beyond the course flow. It plays a compiled
// program, one control word per clock, as core_tb.v plays its hand-written stages.
// tools/assemble_prog.py writes the files from a command file; the compiler owner
// may emit them directly. The format is the contract (docs/interfaces.md 10).
//
// program.txt : one line per clock cycle, three hex fields (format of main, Plan 9)
//     <flags> <inst> <d_xmem>
//       flags  2 hex digits, bits:
//         0 RESET          drive reset during this cycle                    (as on main)
//         1 CHECK_SFP      compare sfp_out with the next expect.txt line     (as on main)
//         2 WAIT_QUIET     TEST-ONLY. Before this line, play idle words until corelet
//                          `quiet` (L0 and IFIFO empty, nothing in flight in the array)
//         3 WAIT_OFIFO     TEST-ONLY. Before this line, play idle words until
//                          ofifo_valid shows a vector not already popped (the OFIFO
//                          pops a cycle after ofifo_rd, so reads are >= 2 cycles apart)
//         4 CHECK_MODE_ERR compare mode_err with the next expect.txt line (0 or 1)
//         5 CHECK_PMEM     compare pmem[inst A_pmem] with the next expect.txt line
//         6 CHECK_XMEM     compare xmem[inst A_xmem] with the next expect.txt line
//         7 CHECK_XSRC     on an x_src = 1 xmem write: capture the SFU code_out seen
//                          in this cycle, and at the next line check that
//                          xmem[inst A_xmem] holds it (layer-chaining mux)
//       inst   11 hex digits  the 43-bit control word of core_defs.vh
//       d_xmem 8 hex digits   the 32-bit load bus
//     Lines starting with '#' are comments; "#! name <x>" and "#! macs <n>" are
//     read as the program name and its useful MAC count.
// expect.txt  : one hex value per check that needs one (bits 1, 4, 5, 6), in order.
//
// The WAIT bits are test-only conveniences, for hand-written and regression
// programs that should not hard-code other parts' latencies. Programs emitted by
// the compiler use the static schedule of Plan 9: no WAIT bits, so the cycle count
// equals the line count. The report says whether a run had any wait cycles.
//
// Weight re-arm (optional core configuration, rtl/array/mac_tile.v weight_rearm): build with
// -DWEIGHT_REARM=1 for a core whose weights reload without a reset. A program assembled for
// such a core (assemble_prog.py --rearm) starts with "#! rearm"; on a default core the player
// refuses it (ERROR, TB_FAIL) unless +ignore_rearm is given, which only the negative test of
// `make limits` uses (the program then fails its output checks: the PEs keep the first weights).
//
// +static (plusarg, off by default; tools/assemble_prog.py --static programs):
// proves that a statically scheduled program is long enough. With it the player
//   - fails any line that sets a WAIT bit,
//   - at the line after each "#! quiet" directive (a word the schedule placed where corelet
//     `quiet` must hold), requires corelet `quiet` to hold already,
//   - checks every cycle what the RTL needs (physical monitors, sampled at each rising edge
//     outside reset): no OFIFO pop of an incomplete vector (rd_en with a column empty), no
//     L0 pop of an empty row, no IFIFO pop of an empty column, no write into a full L0 row,
//     IFIFO or OFIFO column, no sfu_param_wr in the 2 cycles before a cycle that consumes a
//     REQUANT / REQUANT_MAXPOOL code (the SFU constants' 2-cycle rule, interfaces.md 7).
// The WAIT-bit programs' rule that ofifo_rd words are 2 cycles apart (WAIT_OFIFO waits for
// ofifo_valid to show the next vector) is a handshake, not an RTL limit: the OFIFO pops one
// vector per cycle, one edge after ofifo_rd, and a static schedule may issue ofifo_rd in the
// cycle the vector's last column is captured (interfaces.md 13.2). The monitors check the pop
// itself. A violation is reported as a MISMATCH ("static ..." / "phys: ...") and fails the
// run, so a static program that is too short cannot pass. +phys turns the monitors on
// without +static. Without either, the directives are ignored and the run is as before.
//
// The player also checks, on every word whose mode bit differs from the previous
// word's, that the OFIFO is empty (no unstored results at a mode change). An
// illegal switch otherwise shows up as mode_err, which fails the run unless a
// CHECK_MODE_ERR line expects it.
//
// Line n is applied at the falling edge, so it is stable at the rising edge that
// ends cycle n. Checks on line n look at the state after the rising edge that
// ended cycle n-1. Idle words played during a wait keep the line's mode,
// act_signed and sfu_op bits, with both SRAMs disabled. Every wait is bounded.
//
// End of run report: mismatches and the cycle of the first one, total cycles
// (the measured latency) and wait cycles, cycle counters per control bit, useful
// MACs and utilisation, mode_err. Prints TB_PASS core_prog_tb or TB_FAIL core_prog_tb.
`timescale 1ns/1ps
`include "core_defs.vh"
`include "stub_banner.vh"

module video_player #(parameter CONVENTIONAL = 0)
  (output reg finished = 0, output integer measured_cycles);

parameter bw = 4;
`ifndef PSUM_BW
`define PSUM_BW 16
`endif
parameter psum_bw = 24;
parameter col = 8;
parameter row = 8;
`ifndef WEIGHT_REARM
`define WEIGHT_REARM 0
`endif
parameter weight_rearm = `WEIGHT_REARM;
parameter wait_timeout = 2000;
parameter max_report = 5;

localparam F_RESET = 0, F_CHECK_SFP = 1, F_WAIT_QUIET = 2, F_WAIT_OFIFO = 3,
           F_CHECK_MODE_ERR = 4, F_CHECK_PMEM = 5, F_CHECK_XMEM = 6, F_CHECK_XSRC = 7;

reg clk = 0;
reg reset = 1;
reg [`INST_EXT_BW-1:0] inst = 0;
reg [bw*row-1:0] D_xmem = 0;
wire ofifo_valid;
wire [psum_bw*col-1:0] sfp_out;

integer prog_fd, exp_fd, r, n, lineno;
integer error = 0, timeouts = 0, mismatches = 0, first_mismatch = -1;
integer cycle = 0, wait_cycles = 0, since_ofifo_rd = 100, checks = 0;
integer macs = 0, macs_line = 0;
integer c_load = 0, c_exec = 0, c_l0wr = 0, c_l0rd = 0, c_ififowr = 0, c_ififord = 0;
integer c_ofiford = 0, c_drain = 0, c_acc = 0, c_xwr = 0, c_pwr = 0, c_reset = 0;
integer expect_err1_lines = 0, lines_played = 0;
reg     mode_err_seen = 0;
reg     prev_mode = 0;
reg     xcap_pending = 0;
reg [10:0] xcap_addr;
reg [8*256:1] line;
reg [8*64:1]  prog_name;
reg [7:0] flags;
reg     static_mode = 0;       // +static: check the static schedule (header)
reg     phys_mode = 0;         // physical monitors (+static or +phys, header)
integer phys_checks = 0;
reg     quiet_pending = 0;     // a "#! quiet" directive precedes the next line
integer static_quiet = 0, static_ofifo = 0;
reg [8*16:1] directive;
reg [47:0] inst_raw;
reg [31:0] d_raw;
reg [255:0] exp_raw;
reg [bw*col-1:0] captured;
reg [10:0] peek_p;
wire [psum_bw*col-1:0] pmem_peek;

core #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row), .inst_bw(`INST_EXT_BW), .weight_rearm(weight_rearm))
  core_instance (
        .clk(clk),
        .inst(inst),
        .ofifo_valid(ofifo_valid),
        .D_xmem(D_xmem),
        .sfp_out(sfp_out),
        .reset(reset));

// The psum SRAM is a different module for psum_bw*col != 128 (core.v).
generate
  if (psum_bw*col == 128) begin : peek
    assign pmem_peek = core_instance.pmem_course.pmem_instance.memory[peek_p];
  end else begin : peek
    assign pmem_peek = core_instance.pmem_wide.pmem_instance.memory[peek_p];
  end
endgenerate

always #0.5 clk = ~clk;

always @(posedge clk) if (core_instance.mode_err === 1'b1) mode_err_seen <= 1'b1;

task report_mismatch;
  input [8*32:1] kind;
  input [255:0] expected;
  input [255:0] actual;
  begin
    mismatches = mismatches + 1;
    error = 1;
    if (first_mismatch < 0) first_mismatch = cycle;
    if (mismatches <= max_report)
      $display("MISMATCH %0s at cycle %0d (program line %0d)\n  expected %h\n  actual   %h",
               kind, cycle, lineno, expected, actual);
  end
endtask

// An idle word that keeps the configuration bits of `w`.
function [`INST_EXT_BW-1:0] idle_of;
  input [`INST_EXT_BW-1:0] w;
  begin
    idle_of = 0;
    idle_of[`INST_CEN_XMEM] = 1'b1; idle_of[`INST_WEN_XMEM] = 1'b1;
    idle_of[`INST_CEN_PMEM] = 1'b1; idle_of[`INST_WEN_PMEM] = 1'b1;
    idle_of[`INST_MODE]       = w[`INST_MODE];
    idle_of[`INST_ACT_SIGNED] = w[`INST_ACT_SIGNED];
    idle_of[`INST_SFU_OP]     = w[`INST_SFU_OP];
  end
endfunction

// Apply one word at the current falling edge and count it.
task apply;
  input [`INST_EXT_BW-1:0] w;
  input [bw*row-1:0] d;
  input rst;
  begin
    if (w[`INST_MODE] !== prev_mode && !rst &&
        core_instance.corelet_instance.ofifo_empty !== 1'b1)
      report_mismatch("ofifo empty at mode change", 1, core_instance.corelet_instance.ofifo_empty);
    prev_mode = w[`INST_MODE];
    inst = w; D_xmem = d; reset = rst;
    cycle = cycle + 1;
    if (rst) c_reset = c_reset + 1;
    if (w[`INST_LOAD])      c_load = c_load + 1;
    if (w[`INST_EXECUTE])   c_exec = c_exec + 1;
    if (w[`INST_L0_WR])     c_l0wr = c_l0wr + 1;
    if (w[`INST_L0_RD])     c_l0rd = c_l0rd + 1;
    if (w[`INST_IFIFO_WR])  c_ififowr = c_ififowr + 1;
    if (w[`INST_IFIFO_RD])  c_ififord = c_ififord + 1;
    if (w[`INST_OS_DRAIN])  c_drain = c_drain + 1;
    if (w[`INST_ACC])       c_acc = c_acc + 1;
    if (!w[`INST_CEN_XMEM] && !w[`INST_WEN_XMEM]) c_xwr = c_xwr + 1;
    if (!w[`INST_CEN_PMEM] && !w[`INST_WEN_PMEM]) c_pwr = c_pwr + 1;
    if (w[`INST_OFIFO_RD]) begin c_ofiford = c_ofiford + 1; since_ofifo_rd = 0; end
    else since_ofifo_rd = since_ofifo_rd + 1;
  end
endtask

// Wait conditions, evaluated at a falling edge before anything is applied there,
// so they see the state left by the rising edge that just passed.
//   ofifo: a read applied in cycle n pops at the rising edge of cycle n+1, so the
//   next read may go out once at least one other word has been applied since.
function cond;
  input which;   // 0 quiet, 1 ofifo
  begin
    if (which == 0) cond = (core_instance.corelet_instance.quiet === 1'b1);
    else            cond = (ofifo_valid === 1'b1) && (since_ofifo_rd >= 1);
  end
endfunction

// Called at a falling edge. Plays idle words (one per cycle) until the condition
// holds, and returns at the falling edge where the next line is to be applied.
task wait_for;
  input which;
  input [`INST_EXT_BW-1:0] w;
  integer k;
  reg ok;
  begin
    k = 0;
    ok = cond(which);
    while (!ok && k < wait_timeout) begin
      apply(idle_of(w), 0, 0);
      wait_cycles = wait_cycles + 1;
      k = k + 1;
      @(negedge clk);
      ok = cond(which);
    end
    if (!ok) begin
      $display("TIMEOUT at program line %0d: waited %0d cycles for %0s", lineno, wait_timeout,
               which == 0 ? "quiet" : "ofifo_valid");
      timeouts = timeouts + 1;
      error = 1;
    end
  end
endtask

// +static: at a falling edge, before the line is applied (the same point at which a
// WAIT would poll), the conditions the WAIT bits would have waited for must already hold.
task static_check;
  input [7:0] fl;
  input [`INST_EXT_BW-1:0] w;
  begin
    if (fl[F_WAIT_QUIET] | fl[F_WAIT_OFIFO]) begin
      $display("ERROR program line %0d: WAIT bit in a program played with +static", lineno);
      error = 1;
    end
    if (quiet_pending) begin
      static_quiet = static_quiet + 1;
      if (!cond(0)) report_mismatch("static: not quiet", 1, core_instance.corelet_instance.quiet);
    end
    if (w[`INST_OFIFO_RD]) static_ofifo = static_ofifo + 1;   // checked at the pop (monitors)
  end
endtask

// The deferred half of CHECK_XSRC: the write landed at the rising edge that ended
// the previous cycle, so xmem must now hold the captured code.
task check_xsrc;
  begin
    if (xcap_pending) begin
      checks = checks + 1;
      if (^captured === 1'bx || core_instance.xmem_instance.memory[xcap_addr] !== captured)
        report_mismatch("xmem<-code_out", captured, core_instance.xmem_instance.memory[xcap_addr]);
      xcap_pending = 0;
    end
  end
endtask

// Reads the next expect.txt value into exp_raw.
task read_expect;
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

// SFU constants stable around a requant result (+static or +phys; interfaces.md 7): the
// paths from sfu_params `store` may be a 2-cycle multicycle path in the SDC. The values a
// REQUANT / REQUANT_MAXPOOL code is made of are captured at two edges: `rq_v_q` (mult * sum
// + bias) at the edge ending cycle W-1 and the code itself (shift, round, clamp) at the edge
// ending cycle W, the cycle that consumes it: a word with sfu_op REQUANT or REQUANT_MAXPOOL
// and an x_src xmem write, a pmem write of sfp_out (no ofifo_rd in the word before) or a
// CHECK_SFP of the line. So no sfu_param_wr may occur in cycle W-2 or W-1. Checked by this
// block only (the data does not change when the rule is broken); `make limits` param_hold.
reg [7:0] apply_flags = 0;          // flags of the program line applied in this cycle (0 for idle words)
integer param_c1 = -100, param_c2 = -100;   // the last two cycles with sfu_param_wr
always @(posedge clk) begin
  if (phys_mode &&
      (inst[`INST_SFU_OP] == `SFU_OP_REQUANT || inst[`INST_SFU_OP] == `SFU_OP_REQUANT_MAXPOOL) &&
      ((inst[`INST_CEN_XMEM] === 1'b0 && inst[`INST_WEN_XMEM] === 1'b0 && inst[`INST_X_SRC] === 1'b1) ||
       (inst[`INST_CEN_PMEM] === 1'b0 && inst[`INST_WEN_PMEM] === 1'b0 &&
        core_instance.corelet_instance.ofifo_rd_q !== 1'b1) ||
       apply_flags[F_CHECK_SFP]) &&
      ((param_c1 >= cycle - 2 && param_c1 <= cycle - 1) || (param_c2 >= cycle - 2 && param_c2 <= cycle - 1)))
    report_mismatch("phys: SFU constants unstable", 0, 1);
  if (inst[`INST_SFU_PARAM_WR] === 1'b1) begin
    param_c2 = param_c1;
    param_c1 = cycle;
  end
  apply_flags = 0;
end

// Physical monitors (+static or +phys), sampled at the rising edge with the values of the
// cycle that ends there.
always @(posedge clk) if (phys_mode && reset !== 1'b1) begin
  phys_checks = phys_checks + 1;
  if (core_instance.corelet_instance.ofifo_instance.rd_en === 1'b1 && ofifo_valid !== 1'b1)
    report_mismatch("phys: OFIFO pop, vector partial", 1, ofifo_valid);
  if (|(core_instance.corelet_instance.ofifo_instance.wr & core_instance.corelet_instance.ofifo_instance.full))
    report_mismatch("phys: OFIFO overflow", 0, 1);
  if (|(core_instance.corelet_instance.l0_instance.rd_en & core_instance.corelet_instance.l0_instance.empty))
    report_mismatch("phys: L0 pop of an empty row", 0, core_instance.corelet_instance.l0_instance.rd_en);
  if (core_instance.corelet_instance.l0_instance.wr === 1'b1 && core_instance.corelet_instance.l0_instance.o_full === 1'b1)
    report_mismatch("phys: L0 write into a full row", 0, 1);
  if (|(core_instance.corelet_instance.ififo_instance.rd_en & core_instance.corelet_instance.ififo_instance.empty))
    report_mismatch("phys: IFIFO pop of empty column", 0, core_instance.corelet_instance.ififo_instance.rd_en);
  if (core_instance.corelet_instance.ififo_instance.wr === 1'b1 && core_instance.corelet_instance.ififo_instance.o_full === 1'b1)
    report_mismatch("phys: IFIFO overflow", 0, 1);
end

initial begin
  `STUB_BANNER;
  if ($test$plusargs("VCD")) begin
    $dumpfile("core_prog_tb.vcd");
    $dumpvars(0);
  end
  prog_name = "unnamed";
  static_mode = 1;
  phys_mode = 1;

  prog_fd = $fopen(CONVENTIONAL ? "conventional/program.txt" : "differential/program.txt", "r");
  exp_fd  = $fopen(CONVENTIONAL ? "conventional/expect.txt" : "differential/expect.txt", "r");
  if (prog_fd == 0 || exp_fd == 0) begin
    $display("FATAL core_prog_tb: program.txt or expect.txt missing in the run directory");
    $fatal(1, "TB_FAIL core_prog_tb");
    $finish;
  end

  inst = idle_of(0);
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
          if ($test$plusargs("ignore_rearm"))
            $display("NOTE program line %0d: a weight re-arm program on a default core (+ignore_rearm)", lineno);
          else begin
            $display("ERROR program line %0d: the program was assembled for a weight re-arm core (#! rearm); this core has weight_rearm = 0 (build with -DWEIGHT_REARM=1)", lineno);
            $fatal(1, "TB_FAIL core_prog_tb");
            $finish;
          end
        end
      end
      else if ($sscanf(line, "%h %h %h", flags, inst_raw, d_raw) == 3) begin
        @(negedge clk);
        check_xsrc;
        if (static_mode) static_check(flags, inst_raw[`INST_EXT_BW-1:0]);
        quiet_pending = 0;
        if (flags[F_WAIT_QUIET]) wait_for(0, inst_raw[`INST_EXT_BW-1:0]);
        if (flags[F_WAIT_OFIFO]) wait_for(1, inst_raw[`INST_EXT_BW-1:0]);
        apply_flags = flags;
        apply(inst_raw[`INST_EXT_BW-1:0], d_raw, flags[F_RESET]);
        lines_played = lines_played + 1;
        #0.1;
        if (flags[F_CHECK_XSRC]) begin
          if (inst[`INST_X_SRC] !== 1'b1 || inst[`INST_CEN_XMEM] !== 1'b0 || inst[`INST_WEN_XMEM] !== 1'b0) begin
            $display("ERROR program line %0d: CHECK_XSRC on a word that is not an x_src = 1 xmem write", lineno);
            error = 1;
          end
          captured = core_instance.corelet_instance.sfu_code;
          xcap_addr = inst[`INST_A_XMEM];
          xcap_pending = 1;
        end
        if (flags[F_CHECK_SFP]) begin
          checks = checks + 1;
          read_expect;
          if (sfp_out !== exp_raw[psum_bw*col-1:0]) report_mismatch("sfp_out", exp_raw, sfp_out);
        end
        if (flags[F_CHECK_PMEM]) begin
          checks = checks + 1;
          peek_p = inst[`INST_A_PMEM];
          #0.01;
          read_expect;
          if (pmem_peek !== exp_raw[psum_bw*col-1:0]) report_mismatch("pmem", exp_raw, pmem_peek);
        end
        if (flags[F_CHECK_XMEM]) begin
          checks = checks + 1;
          read_expect;
          if (core_instance.xmem_instance.memory[inst[`INST_A_XMEM]] !== exp_raw[bw*row-1:0])
            report_mismatch("xmem", exp_raw, core_instance.xmem_instance.memory[inst[`INST_A_XMEM]]);
        end
        if (flags[F_CHECK_MODE_ERR]) begin
          checks = checks + 1;
          read_expect;
          if (exp_raw[0] === 1'b1) expect_err1_lines = expect_err1_lines + 1;
          if (core_instance.mode_err !== exp_raw[0]) report_mismatch("mode_err", exp_raw, core_instance.mode_err);
        end
      end
    end
  end

  // two trailing idle cycles so the last word's effects land
  @(negedge clk); check_xsrc; apply(idle_of(inst), 0, 0);
  @(negedge clk); apply(idle_of(inst), 0, 0);

  if (mode_err_seen && expect_err1_lines == 0) begin
    $display("ERROR mode_err rose during the run, but the program expects no mode error");
    error = 1;
  end
  if (checks == 0) begin
    $display("ERROR the program contains no checks");
    error = 1;
  end

  $display("---- core_prog_tb report: %0s", prog_name);
  $display("program lines %0d; %0s", lines_played,
           wait_cycles == 0 ? "no wait cycles (static schedule: cycles = lines + 2 trailing idle)"
                            : "WAIT bits used (test-only): cycle count includes the wait cycles");
  if (phys_mode)
    $display("physical monitors: %0d cycles checked", phys_checks);
  if (static_mode)
    $display("static schedule check (+static): %0d quiet points and %0d ofifo reads checked",
             static_quiet, static_ofifo);
  $display("cycles %0d (wait cycles %0d)  checks %0d  mismatches %0d  first mismatch at cycle %0d  timeouts %0d",
           cycle, wait_cycles, checks, mismatches, first_mismatch, timeouts);
  $display("counters: load %0d  execute %0d  l0_wr %0d  l0_rd %0d  ififo_wr %0d  ififo_rd %0d  os_drain %0d  ofifo_rd %0d  acc %0d  xmem_wr %0d  pmem_wr %0d  reset %0d",
           c_load, c_exec, c_l0wr, c_l0rd, c_ififowr, c_ififord, c_drain, c_ofiford, c_acc, c_xwr, c_pwr, c_reset);
  if (cycle > 0)
    $display("useful MACs %0d  utilisation %0d.%02d%% of %0d MAC slots",
             macs, (macs*64'd100)/(row*col*cycle), ((macs*64'd10000)/(row*col*cycle))%100, row*col*cycle);
  $display("mode_err at end %b, seen during run %b", core_instance.mode_err, mode_err_seen);
  `STUB_BANNER;
  if (error == 0) $display("TB_PASS core_prog_tb");
  else            $fatal(1, "TB_FAIL core_prog_tb");
  measured_cycles = cycle;
  finished = 1;
end

endmodule

module core_tb;
  wire diff_done, conv_done;
  wire [31:0] diff_cycles, conv_cycles;
  video_player diff(diff_done, diff_cycles);
  video_player #(1) conv(conv_done, conv_cycles);
  initial begin
    wait (diff_done && conv_done);
    $display("Differential: %0d array passes, %0d cycles", 16*9*5, diff_cycles);
    $display("Conventional: %0d array passes, %0d cycles", 16*9*8, conv_cycles);
    $display("TB_PASS core_tb: Y0-Y3 matched for both video schedules");
    $finish;
  end
endmodule
