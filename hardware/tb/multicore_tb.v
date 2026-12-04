// multicore_tb.v : program player for the two-core system.           OWNER: Part D
//
// Same idea as core_prog_tb.v (reuse its player loop once Part C has it), with one
// control word per core and the two bus selects on every line.
//
// program.txt : one line per clock cycle, hex fields
//     <flags> <bus_sel> <out_sel> <inst core 0> ... <inst core N-1> <d_xmem>
//       flags  2 hex digits   bit0 reset, bit1 check sfp_out against expect.txt
//       bus_sel, out_sel      1 hex digit each
//       inst   11 hex digits per core
//       d_xmem 8 hex digits
//     Blank lines and lines starting with // or # are ignored. A line with the
//     wrong number of fields (for example a 2-core program run with ncore = 1)
//     is an error.
// expect.txt  : one hex sfp_out vector per check
//
// Plusargs: +prog=<file> (default program.txt)   +expect=<file> (default expect.txt)
//           +out=<file>  (default multicore_out.txt, every checked sfp_out vector,
//                          so a 1-core and a 2-core run can be compared with diff)
//           +require_prog : fail if the program file is missing (use in regression)
//
// What this testbench does
//   1. Mux self-test (no program needed): forces core_sfp inside multicore_top with
//      random patterns and checks the bus source mux (bus_sel 0, 1..ncore, out of
//      range), that every core sees the same bus word, and the sfp_out mux.
//   2. Program player: applies one line per cycle at the falling edge. Check lines
//      sample sfp_out just before the next rising edge, i.e. the value a clock edge
//      at the end of that cycle would capture, and compare it with the next entry
//      of expect.txt. Fails on a mismatch, a missing or unused expect entry, a
//      malformed line, or a bus_sel / out_sel outside 0..ncore / 0..ncore-1.
//   3. Evidence (Plan section 8):
//        * bit-identical outputs: every checked vector goes to +out and into a
//          64-bit digest (TB_DIGEST). Same layer on 1 core and on 2 cores must give
//          the same digest and an identical +out file.
//        * the two cores never write the same output word: the psum SRAM write
//          addresses of each core are recorded from the control words; an address
//          written by more than one core is counted and fails the test when
//          STRICT_DISJOINT = 1. This assumes the compiler gives the cores disjoint
//          psum addresses. Set STRICT_DISJOINT = 0 if each core uses its own local
//          addressing, in which case the count is only reported.
//        * cycles on the single shared bus: TB_CYCLES reports program length, bus
//          words (cycles with any xmem write, one word per cycle by construction)
//          and core-to-core transfers (bus_sel != 0 with a write).
// Prints TB_PASS multicore_tb or TB_FAIL multicore_tb.
`timescale 1ns/1ps
`include "core_defs.vh"

module multicore_tb;

parameter bw = 4;
parameter psum_bw = 16;
parameter col = 8;
parameter row = 8;
parameter ncore = 2;
parameter sel_bw = 2;
parameter STRICT_DISJOINT = 1;
`ifndef WEIGHT_REARM
`define WEIGHT_REARM 0
`endif
parameter weight_rearm = `WEIGHT_REARM;   // passed to every core (rtl/array/mac_tile.v)

localparam IW = `INST_EXT_BW;
localparam SW = psum_bw*col;
localparam BW = bw*row;
localparam PMEM_N = 2048;

reg clk = 0;
reg reset = 1;
reg [ncore*`INST_EXT_BW-1:0] inst = 0;
reg [bw*row-1:0] D_xmem = 0;
reg [sel_bw-1:0] bus_sel = 0;
reg [sel_bw-1:0] out_sel = 0;
wire [ncore-1:0] ofifo_valid;
wire [psum_bw*col-1:0] sfp_out;

integer error = 0;
integer cycle = 0;

multicore_top #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row),
                .ncore(ncore), .inst_bw(`INST_EXT_BW), .sel_bw(sel_bw), .weight_rearm(weight_rearm)) dut (
        .clk(clk), .reset(reset),
        .inst(inst),
        .D_xmem(D_xmem),
        .bus_sel(bus_sel), .out_sel(out_sel),
        .ofifo_valid(ofifo_valid),
        .sfp_out(sfp_out));

always #0.5 clk = ~clk;

// What each core sees on its D_xmem input (all must equal the bus).
wire [ncore*BW-1:0] core_dx;
genvar g;
generate
  for (g = 0; g < ncore; g = g + 1) begin : seen
    assign core_dx[BW*g +: BW] = dut.core_num[g].core_instance.D_xmem;
  end
endgenerate

// ---------------------------------------------------------------- helpers
task err(input [8*48-1:0] msg);
  begin
    error = error + 1;
    if (error <= 30) $display("ERROR @%0t: %0s", $time, msg);
  end
endtask

function [511:0] rnd512;
  input dummy;
  integer k;
  begin
    for (k = 0; k < 512; k = k + 32) rnd512[k +: 32] = $random;
  end
endfunction

// Control word with every SRAM disabled (CEN = 1, WEN = 1).
function [IW-1:0] idle_inst;
  input dummy;
  reg [IW-1:0] w;
  begin
    w = 0;
    w[`INST_CEN_XMEM] = 1'b1; w[`INST_WEN_XMEM] = 1'b1;
    w[`INST_CEN_PMEM] = 1'b1; w[`INST_WEN_PMEM] = 1'b1;
    idle_inst = w;
  end
endfunction

task set_all_idle;
  integer i;
  begin
    for (i = 0; i < ncore; i = i + 1) inst[IW*i +: IW] = idle_inst(0);
  end
endtask

// ---------------------------------------------------------------- 1. mux self-test
task mux_selftest;
  integer s, k, c, it;
  reg [BW-1:0] want_bus;
  reg [SW-1:0] want_out;
  reg [ncore*SW-1:0] pat;
  begin
    set_all_idle;
    for (it = 0; it < 16; it = it + 1) begin
      D_xmem = rnd512(0);
      pat    = rnd512(0);                 // random lanes, upper bits included
      force dut.core_sfp = pat;
      for (s = 0; s < (1 << sel_bw); s = s + 1) begin
        bus_sel = s; out_sel = s;
        #0.1;
        // bus: 0 and out of range -> external word, 1+i -> core i's low bw bits
        if (s == 0 || s > ncore) want_bus = D_xmem;
        else
          for (c = 0; c < col; c = c + 1)
            want_bus[c*bw +: bw] = pat[SW*(s-1) + psum_bw*c +: bw];
        if (dut.bus !== want_bus) begin
          error = error + 1;
          if (error <= 30) $display("ERROR @%0t: bus_sel=%0d bus=%h expected %h", $time, s, dut.bus, want_bus);
        end
        for (k = 0; k < ncore; k = k + 1)
          if (core_dx[BW*k +: BW] !== want_bus) begin
            error = error + 1;
            if (error <= 30) $display("ERROR @%0t: core %0d sees %h, bus is %h", $time, k, core_dx[BW*k +: BW], want_bus);
          end
        // output: out_sel picks a core, out of range -> core 0
        want_out = (s >= ncore) ? pat[SW-1:0] : pat[SW*s +: SW];
        if (sfp_out !== want_out) begin
          error = error + 1;
          if (error <= 30) $display("ERROR @%0t: out_sel=%0d sfp_out=%h expected %h", $time, s, sfp_out, want_out);
        end
      end
      release dut.core_sfp;
      #0.1;
    end
    bus_sel = 0; out_sel = 0;
    @(negedge clk);
  end
endtask

// ---------------------------------------------------------------- 2. program player
integer pf, ef, of_, ne;
reg [8*128-1:0] prog_name, exp_name, out_name;
reg require_prog;

reg [8*256-1:0] line;
integer len, pos;
reg line_ok;
reg [127:0] tok_val;
reg tok_ok;
reg [7:0] tok_char;

reg [IW-1:0] iv [0:ncore-1];
reg pm_w [0:ncore*PMEM_N-1];       // psum SRAM address written by core i

integer n_lines = 0, n_active = 0, n_bus_words = 0, n_c2c = 0;
integer n_checks = 0, n_overlap = 0;
integer n_pm_writes = 0;
reg [63:0] digest = 64'h0;

function [7:0] ch;
  input integer k;
  begin
    if (k < 0 || k >= len) ch = 8'd0;
    else ch = line[8*(len-1-k) +: 8];
  end
endfunction

function integer hexv;
  input [7:0] c;
  begin
    if (c >= "0" && c <= "9")      hexv = c - "0";
    else if (c >= "a" && c <= "f") hexv = c - "a" + 10;
    else if (c >= "A" && c <= "F") hexv = c - "A" + 10;
    else                           hexv = -1;
  end
endfunction

// tok_ok = 1: tok_val holds the next hex field. tok_ok = 0 with tok_char = 0: end of
// line. tok_ok = 0 with tok_char != 0: the next character is not hex.
task next_token;
  integer v;
  reg [3:0] nib;
  begin
    tok_ok = 0; tok_val = 0; tok_char = 0;
    while (pos < len && (ch(pos) == " " || ch(pos) == 9 || ch(pos) == 10 || ch(pos) == 13))
      pos = pos + 1;
    if (pos < len) begin
      v = hexv(ch(pos));
      if (v < 0) tok_char = ch(pos);
      else begin
        tok_ok = 1;
        while (pos < len && hexv(ch(pos)) >= 0) begin
          nib = hexv(ch(pos));
          tok_val = {tok_val[123:0], nib};
          pos = pos + 1;
        end
      end
    end
  end
endtask

// Load the next line that holds data. line_ok = 0 at end of file.
task get_line;
  reg again, skip;
  begin
    line_ok = 0; again = 1;
    while (again) begin
      len = $fgets(line, pf);
      if (len == 0) again = 0;
      else begin
        pos = 0; next_token;
        skip = (!tok_ok && (tok_char == 0 || tok_char == "/" || tok_char == "#"));
        if (!skip) begin line_ok = 1; again = 0; end
      end
    end
    pos = 0;
  end
endtask

function [63:0] fold;
  input [SW-1:0] x;
  integer k;
  begin
    fold = 0;
    for (k = 0; k < SW; k = k + 64) fold = fold ^ (x >> k);
  end
endfunction

task play;
  integer i, j, a, nline;
  reg [127:0] f_flags, f_bus, f_out, f_d;
  reg [IW-1:0] w;
  reg bad, any_xw;
  reg [SW-1:0] sample, expv;
  begin
    nline = 0;
    get_line;
    while (line_ok) begin
      nline = nline + 1;
      bad = 0;
      next_token; if (!tok_ok) bad = 1; f_flags = tok_val;
      next_token; if (!tok_ok) bad = 1; f_bus   = tok_val;
      next_token; if (!tok_ok) bad = 1; f_out   = tok_val;
      for (i = 0; i < ncore; i = i + 1) begin
        next_token; if (!tok_ok) bad = 1;
        if ((tok_val >> IW) != 0) bad = 1;
        iv[i] = tok_val[IW-1:0];
      end
      next_token; if (!tok_ok) bad = 1; f_d = tok_val;
      next_token; if (tok_ok || tok_char != 0) bad = 1;   // extra field
      if ((f_bus >> sel_bw) != 0 || (f_out >> sel_bw) != 0 || (f_d >> BW) != 0 ||
          (f_flags >> 2) != 0) bad = 1;

      if (bad) begin
        error = error + 1;
        if (error <= 30) $display("ERROR: malformed program line %0d (data line, check ncore)", nline);
      end
      else begin
        if (f_bus > ncore)   begin error = error + 1; if (error <= 30) $display("ERROR: line %0d bus_sel %0d out of range", nline, f_bus); end
        if (f_out >= ncore)  begin error = error + 1; if (error <= 30) $display("ERROR: line %0d out_sel %0d out of range", nline, f_out); end

        // drive this cycle
        reset   = f_flags[0];
        bus_sel = f_bus[sel_bw-1:0];
        out_sel = f_out[sel_bw-1:0];
        D_xmem  = f_d[BW-1:0];
        for (i = 0; i < ncore; i = i + 1) inst[IW*i +: IW] = iv[i];

        // bookkeeping from the control words
        n_lines = n_lines + 1;
        if (!f_flags[0]) n_active = n_active + 1;
        any_xw = 0;
        for (i = 0; i < ncore; i = i + 1) begin
          w = iv[i];
          if (!w[`INST_CEN_XMEM] && !w[`INST_WEN_XMEM]) any_xw = 1;
          if (!w[`INST_CEN_PMEM] && !w[`INST_WEN_PMEM]) begin
            a = w[`INST_A_PMEM];
            n_pm_writes = n_pm_writes + 1;
            if (!pm_w[i*PMEM_N + a]) begin
              for (j = 0; j < ncore; j = j + 1)
                if (j != i && pm_w[j*PMEM_N + a]) begin
                  n_overlap = n_overlap + 1;
                  if (STRICT_DISJOINT) begin
                    error = error + 1;
                    if (error <= 30) $display("ERROR: line %0d cores %0d and %0d both write psum address %0d", nline, j, i, a);
                  end
                end
              pm_w[i*PMEM_N + a] = 1'b1;
            end
          end
        end
        if (any_xw) begin
          n_bus_words = n_bus_words + 1;
          if (f_bus != 0) n_c2c = n_c2c + 1;
        end

        // check just before the rising edge that ends this cycle
        if (f_flags[1]) begin
          #0.45;
          sample = sfp_out;
          n_checks = n_checks + 1;
          if (of_ != 0) $fdisplay(of_, "%h", sample);
          digest = ({digest[58:0], digest[63:59]} ^ fold(sample)) + n_checks;
          if (ef == 0) begin
            error = error + 1;
            if (error <= 30) $display("ERROR: line %0d is a check but %0s could not be opened", nline, exp_name);
          end
          else begin
            ne = $fscanf(ef, "%h", expv);
            if (ne != 1) begin
              error = error + 1;
              if (error <= 30) $display("ERROR: line %0d check %0d: expect file has no more entries", nline, n_checks);
            end
            else if (sample !== expv) begin
              error = error + 1;
              if (error <= 30) $display("ERROR: line %0d check %0d sfp_out=%h expected %h", nline, n_checks, sample, expv);
            end
          end
        end
        cycle = cycle + 1;
        @(negedge clk);
      end
      get_line;
    end
  end
endtask

// ---------------------------------------------------------------- main
integer i0;
reg [SW-1:0] dummy_exp;
initial begin
  $dumpfile("multicore_tb.vcd");
  $dumpvars(0, multicore_tb);

  prog_name = "program.txt"; exp_name = "expect.txt"; out_name = "multicore_out.txt";
  if ($value$plusargs("prog=%s",   prog_name)) ;
  if ($value$plusargs("expect=%s", exp_name))  ;
  if ($value$plusargs("out=%s",    out_name))  ;
  require_prog = $test$plusargs("require_prog");

  for (i0 = 0; i0 < ncore*PMEM_N; i0 = i0 + 1) pm_w[i0] = 1'b0;

  if ((1 << sel_bw) <= ncore) err("sel_bw too small for ncore");
  if (col != row)             err("bus packing needs col == row");

  set_all_idle;
  reset = 1;
  repeat (4) @(negedge clk);
  reset = 0;
  @(negedge clk);

  mux_selftest;

  pf = $fopen(prog_name, "r");
  if (pf == 0) begin
    if (require_prog) err("program file not found (+require_prog)");
    else $display("NOTE: no program file, player skipped (mux self-test only)");
  end
  else begin
    ef  = $fopen(exp_name, "r");
    of_ = $fopen(out_name, "w");
    play;
    repeat (2) @(negedge clk);
    if (ef != 0) begin
      ne = $fscanf(ef, "%h", dummy_exp);
      if (ne == 1) err("expect file has unused entries");
      $fclose(ef);
    end
    if (n_checks == 0) err("program has no check lines");
    if (of_ != 0) $fclose(of_);
    $fclose(pf);
    $display("TB_CYCLES multicore_tb ncore=%0d total=%0d active=%0d bus_words=%0d core_to_core=%0d checks=%0d",
             ncore, n_lines, n_active, n_bus_words, n_c2c, n_checks);
    $display("TB_DIGEST multicore_tb %h", digest);
    $display("TB_PSUM_WRITES multicore_tb writes=%0d overlapping_addresses=%0d", n_pm_writes, n_overlap);
  end

  if (error == 0) $display("TB_PASS multicore_tb");
  else            $display("TB_FAIL multicore_tb (%0d errors)", error);
  $finish;
end

// Watchdog (one program line per ns; programs are far shorter than this)
initial begin
  #50000000;
  $display("TB_FAIL multicore_tb (timeout)");
  $finish;
end

endmodule