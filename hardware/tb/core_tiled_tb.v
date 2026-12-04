// Created by prof. Mingu Kang @VVIP Lab in UCSD ECE department
// Please do not spread this code without permission
//
// core_tiled_tb.v : channel-tiled course testbench (alpha).          OWNER: Part C
// Derived from tb/core_tb.v (which stays the graded baseline, unchanged). It runs a
// 16 in / 16 out version of the squeezed layer on the UNCHANGED core in WS as
// len_itile x len_otile tiles of 8 x 8 channels: input tile i = input channels
// 8i..8i+7, output tile o = output channels 8o..8o+7. Same 43-bit control word, same
// stage structure, same reset between passes as core_tb.v; what differs:
//   * stage 1 writes every activation tile, tile i at xmem 36*i + nij;
//   * the pass loop is otile, itile, kij (len_otile*len_itile*len_kij passes). Each
//     pass rewrites the 8 weight words at xmem 0x400..0x407, fills L0 with the
//     activations of tile i from xmem 36*i, and stores its 36 OFIFO vectors to pmem
//     at ((len_itile*o + i)*len_kij + kij)*36 + nij (no address reuse);
//   * every pass's psums are checked against psum_itile<i>_otile<o>_kij<k>.txt;
//   * after the passes of output tile o: the template's verification loop
//     (ACC_RELU over len_itile*len_kij words, sfp_out against out_otile<o>.txt),
//     stage 6 (ACC_RAW over the same words, raw sum stored at 0x620 + 16o + onij,
//     checked against accsum_otile<o>.txt / raw_otile<o>.txt) and stage 7 (ACC_RELU
//     of that raw sum, stored at 0x600 + 16o + onij, checked against
//     writeback_otile<o>.txt / out_otile<o>.txt);
//   * a cycle count (clock edges from time 0 to the verdict) and
//     TB_PASS core_tiled_tb / TB_FAIL core_tiled_tb.
// Run from a directory holding the files written by
//   tools/gen_vectors.py --in-ch 16 --out-ch 16 (make core-tiled runs in vectors_c16/).
// +novcd skips the waveform dump (core_tiled_tb.vcd, about 80 MB).
`timescale 1ns/1ps
`include "core_defs.vh"
`include "stub_banner.vh"

`ifndef PSUM_BW
`define PSUM_BW 16
`endif

module core_tiled_tb;

parameter bw = 4;
parameter psum_bw = `PSUM_BW;   // 16: the vectors are 16-bit lanes, pmem is the 128-bit course SRAM
parameter len_kij = 9;
parameter len_onij = 16;
parameter col = 8;
parameter row = 8;
parameter len_nij = 36;
parameter len_itile = 2;
parameter len_otile = 2;

parameter wb_base  = 11'h600;   // stage 7: ReLU at wb_base + len_onij*o + onij
parameter acc_base = 11'h620;   // stage 6: raw sum at acc_base + len_onij*o + onij
parameter w_base   = 11'h400;   // weight words of the current pass

reg clk = 0;
reg reset = 1;

wire [`INST_EXT_BW-1:0] inst_q;
reg [1:0]  inst_w_q = 0;
reg [bw*row-1:0] D_xmem_q = 0;
reg CEN_xmem = 1;
reg WEN_xmem = 1;
reg [10:0] A_xmem = 0;
reg CEN_xmem_q = 1;
reg WEN_xmem_q = 1;
reg [10:0] A_xmem_q = 0;
reg CEN_pmem = 1;
reg WEN_pmem = 1;
reg [10:0] A_pmem = 0;
reg CEN_pmem_q = 1;
reg WEN_pmem_q = 1;
reg [10:0] A_pmem_q = 0;
reg ofifo_rd_q = 0;
reg ififo_wr_q = 0;
reg ififo_rd_q = 0;
reg l0_rd_q = 0;
reg l0_wr_q = 0;
reg execute_q = 0;
reg load_q = 0;
reg acc_q = 0;
reg acc = 0;
reg [2:0] sfu_op_q = `SFU_OP_ACC_RELU;
reg [2:0] sfu_op = `SFU_OP_ACC_RELU;

reg [1:0]  inst_w;
reg [bw*row-1:0] D_xmem;
reg [psum_bw*col-1:0] answer;


reg ofifo_rd;
reg ififo_wr;
reg ififo_rd;
reg l0_rd;
reg l0_wr;
reg execute;
reg load;
reg [8*40:1] w_file_name;
reg [8*40:1] x_file_name;
wire ofifo_valid;
wire [col*psum_bw-1:0] sfp_out;

integer x_file, x_scan_file ; // file_handler
integer w_file, w_scan_file ; // file_handler
integer acc_file, acc_scan_file ; // file_handler
integer out_file, out_scan_file ; // file_handler
integer raw_file, raw_scan_file;
integer captured_data;
integer t, i, j, k, kij, itile, otile;
integer error;

parameter ofifo_timeout = 2000;    // cycles allowed for one OFIFO READ section or wait
parameter watchdog_ns   = 1600000; // whole-run bound (a tiled run is about 12k cycles)

integer p_file, p_scan_file;
integer wb_file, wb_scan_file;
integer as_file, as_scan_file;
integer rd_cnt, wr_cnt, since_rd, steps, n_bad;
integer pass_checks, wb_checks, as_checks, tv_checks, n_bad6, n_badv;
integer pass_base, n_pass_bad;
integer cycles, cyc_passes, cyc_acc;
reg [8*40:1] p_file_name, f_name;
reg [psum_bw*col-1:0] expect_vec, got_vec, out_line;
reg [10:0] wb_addr, as_addr;
reg [psum_bw*col-1:0] expect_raw, raw_expect;

task fatal;
  input [8*80:1] msg;
  begin
    $display("FATAL core_tiled_tb: %0s", msg);
    `STUB_BANNER;
    $display("TB_FAIL core_tiled_tb");
    $finish;
  end
endtask

// Open a vector file and skip its three header tokens.
task open_vec;
  output integer fd;
  input [8*40:1] name;
  integer s;
  begin
    fd = $fopen(name, "r");
    if (fd == 0) begin
      $display("FATAL core_tiled_tb: cannot open %0s (tools/gen_vectors.py --in-ch 16 --out-ch 16)", name);
      `STUB_BANNER;
      $display("TB_FAIL core_tiled_tb");
      $finish;
    end
    s = $fscanf(fd,"%s", captured_data);
    s = $fscanf(fd,"%s", captured_data);
    s = $fscanf(fd,"%s", captured_data);
  end
endtask

initial begin
  #(watchdog_ns);
  $display("FATAL core_tiled_tb: watchdog expired after %0d ns", watchdog_ns);
  `STUB_BANNER;
  $display("TB_FAIL core_tiled_tb");
  $finish;
end

always @(posedge clk) cycles = cycles + 1;

assign inst_q[33] = acc_q;
assign inst_q[32] = CEN_pmem_q;
assign inst_q[31] = WEN_pmem_q;
assign inst_q[30:20] = A_pmem_q;
assign inst_q[19]   = CEN_xmem_q;
assign inst_q[18]   = WEN_xmem_q;
assign inst_q[17:7] = A_xmem_q;
assign inst_q[6]   = ofifo_rd_q;
assign inst_q[5]   = ififo_wr_q;
assign inst_q[4]   = ififo_rd_q;
assign inst_q[3]   = l0_rd_q;
assign inst_q[2]   = l0_wr_q;
assign inst_q[1]   = execute_q;
assign inst_q[0]   = load_q;
assign inst_q[`INST_SFU_OP] = sfu_op_q;
assign inst_q[36:34] = 3'b000;
assign inst_q[42:40] = 3'b000;


core  #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row), .inst_bw(`INST_EXT_BW)) core_instance (
	.clk(clk),
	.inst(inst_q),
	.ofifo_valid(ofifo_valid),
        .D_xmem(D_xmem_q),
        .sfp_out(sfp_out),
	.reset(reset));


initial begin

  inst_w   = 0;
  D_xmem   = 0;
  CEN_xmem = 1;
  WEN_xmem = 1;
  A_xmem   = 0;
  ofifo_rd = 0;
  ififo_wr = 0;
  ififo_rd = 0;
  l0_rd    = 0;
  l0_wr    = 0;
  execute  = 0;
  load     = 0;
  error    = 0;
  pass_checks = 0;
  wb_checks   = 0;
  as_checks   = 0;
  tv_checks   = 0;
  n_pass_bad  = 0;
  cycles      = 0;
  cyc_passes  = 0;
  cyc_acc     = 0;

  if (!$test$plusargs("novcd")) begin
    $dumpfile("core_tiled_tb.vcd");
    $dumpvars(0,core_tiled_tb);
  end
  `STUB_BANNER;
  $display("core_tiled_tb: %0d input tiles x %0d output tiles x %0d kernel positions = %0d WS passes",
           len_itile, len_otile, len_kij, len_itile*len_otile*len_kij);

  //////// Reset /////////
  #0.5 clk = 1'b0;   reset = 1;
  #0.5 clk = 1'b1;

  for (i=0; i<10 ; i=i+1) begin
    #0.5 clk = 1'b0;
    #0.5 clk = 1'b1;
  end

  #0.5 clk = 1'b0;   reset = 0;
  #0.5 clk = 1'b1;

  #0.5 clk = 1'b0;
  #0.5 clk = 1'b1;
  /////////////////////////

  /////// Activation data writing to memory ///////
  // Tiled: tile i (input channels 8i..8i+7) at xmem len_nij*i + nij.
  for (itile=0; itile<len_itile; itile=itile+1) begin
    $sformat(x_file_name, "activation_tile%0d.txt", itile);
    open_vec(x_file, x_file_name);
    for (t=0; t<len_nij; t=t+1) begin
      #0.5 clk = 1'b0;  x_scan_file = $fscanf(x_file,"%32b", D_xmem); WEN_xmem = 0; CEN_xmem = 0; A_xmem = len_nij*itile + t;
        if (x_scan_file != 1) fatal("an activation_tile<i>.txt file is short or malformed");
      #0.5 clk = 1'b1;
    end
    $fclose(x_file);
  end

  #0.5 clk = 1'b0;  WEN_xmem = 1;  CEN_xmem = 1; A_xmem = 0;
  #0.5 clk = 1'b1;
  /////////////////////////////////////////////////


  for (otile=0; otile<len_otile; otile=otile+1) begin  // output tile loop
  k = cycles;
  for (itile=0; itile<len_itile; itile=itile+1) begin  // input tile loop
  for (kij=0; kij<len_kij; kij=kij+1) begin  // kij loop

    pass_base = ((len_itile*otile + itile)*len_kij + kij)*len_nij;
    $sformat(w_file_name, "weight_itile%0d_otile%0d_kij%0d.txt", itile, otile, kij);
    open_vec(w_file, w_file_name);

    #0.5 clk = 1'b0;   reset = 1;
    #0.5 clk = 1'b1;

    for (i=0; i<10 ; i=i+1) begin
      #0.5 clk = 1'b0;
      #0.5 clk = 1'b1;
    end

    #0.5 clk = 1'b0;   reset = 0;
    #0.5 clk = 1'b1;

    #0.5 clk = 1'b0;
    #0.5 clk = 1'b1;


    /////// Kernel data writing to memory ///////

    A_xmem = w_base;

    for (t=0; t<col; t=t+1) begin
      #0.5 clk = 1'b0;  w_scan_file = $fscanf(w_file,"%32b", D_xmem); WEN_xmem = 0; CEN_xmem = 0; if (t>0) A_xmem = A_xmem + 1;
        if (w_scan_file != 1) fatal("a weight_itile<i>_otile<o>_kij<k>.txt file is short or malformed");
      #0.5 clk = 1'b1;
    end
    $fclose(w_file);

    #0.5 clk = 1'b0;  WEN_xmem = 1;  CEN_xmem = 1; A_xmem = 0;
    #0.5 clk = 1'b1;
    /////////////////////////////////////


    /////// Kernel data writing to L0 ///////
    // As core_tb: read the col kernel words from xmem (0x400 upward) into L0, l0_wr
    // one cycle behind the registered SRAM read address.
    A_xmem = w_base;
    for (t=0; t<col+1; t=t+1) begin
      #0.5 clk = 1'b0;
        if (t<col) begin CEN_xmem = 0; WEN_xmem = 1; if (t>0) A_xmem = A_xmem + 1; end
        else       begin CEN_xmem = 1; WEN_xmem = 1; end
        l0_wr = (t>0);
      #0.5 clk = 1'b1;
    end
    #0.5 clk = 1'b0;  l0_wr = 0; A_xmem = 0;
    #0.5 clk = 1'b1;
    /////////////////////////////////////


    /////// Kernel loading to PEs ///////
    for (t=0; t<col; t=t+1) begin
      #0.5 clk = 1'b0;  l0_rd = 1; load = 1;
      #0.5 clk = 1'b1;
    end
    /////////////////////////////////////


    ////// provide some intermission to clear up the kernel loading ///
    #0.5 clk = 1'b0;  load = 0; l0_rd = 0;
    #0.5 clk = 1'b1;

    for (i=0; i<10 ; i=i+1) begin
      #0.5 clk = 1'b0;
      #0.5 clk = 1'b1;
    end
    /////////////////////////////////////


    /////// Activation data writing to L0 ///////
    // Tiled: the len_nij activation words of input tile itile, from xmem len_nij*itile.
    steps = 0;
    while (core_instance.corelet_instance.quiet !== 1'b1 && steps < ofifo_timeout) begin
      #0.5 clk = 1'b0;
      #0.5 clk = 1'b1;
      steps = steps + 1;
    end
    if (core_instance.corelet_instance.quiet !== 1'b1) begin
      $display("ERROR pass otile=%0d itile=%0d kij=%0d: kernel load never went quiet within %0d cycles",
               otile, itile, kij, ofifo_timeout);
      error = 1;
    end
    A_xmem = len_nij*itile;
    for (t=0; t<len_nij+1; t=t+1) begin
      #0.5 clk = 1'b0;
        if (t<len_nij) begin CEN_xmem = 0; WEN_xmem = 1; if (t>0) A_xmem = A_xmem + 1; end
        else           begin CEN_xmem = 1; WEN_xmem = 1; end
        l0_wr = (t>0);
      #0.5 clk = 1'b1;
    end
    #0.5 clk = 1'b0;  l0_wr = 0; A_xmem = 0;
    #0.5 clk = 1'b1;
    /////////////////////////////////////


    /////// Execution ///////
    for (t=0; t<len_nij; t=t+1) begin
      #0.5 clk = 1'b0;  l0_rd = 1; execute = 1;
      #0.5 clk = 1'b1;
    end
    #0.5 clk = 1'b0;  l0_rd = 0; execute = 0;
    #0.5 clk = 1'b1;
    /////////////////////////////////////


    //////// OFIFO READ ////////
    // As core_tb, with the pass's pmem base at pass_base.
    rd_cnt = 0; wr_cnt = 0; since_rd = 3; steps = 0;
    while (wr_cnt < len_nij && steps < ofifo_timeout) begin
      #0.5 clk = 1'b0;
        if (ofifo_rd) begin CEN_pmem = 0; WEN_pmem = 0; A_pmem = pass_base + wr_cnt; wr_cnt = wr_cnt + 1; end
        else          begin CEN_pmem = 1; WEN_pmem = 1; end
        if (rd_cnt < len_nij && ofifo_valid === 1'b1 && since_rd >= 3) begin
          ofifo_rd = 1; rd_cnt = rd_cnt + 1; since_rd = 1;
        end else begin
          ofifo_rd = 0; since_rd = since_rd + 1;
        end
        steps = steps + 1;
      #0.5 clk = 1'b1;
    end
    #0.5 clk = 1'b0;  ofifo_rd = 0; CEN_pmem = 1; WEN_pmem = 1;
    #0.5 clk = 1'b1;
    #0.5 clk = 1'b0;
    #0.5 clk = 1'b1;
    if (wr_cnt < len_nij) begin
      $display("ERROR pass otile=%0d itile=%0d kij=%0d OFIFO READ: stored %0d of %0d vectors in %0d cycles (ofifo_valid=%b)",
               otile, itile, kij, wr_cnt, len_nij, ofifo_timeout, ofifo_valid);
      error = 1;
    end
    /////////////////////////////////////

    // Pass check: the pass psums now in pmem against psum_itile<i>_otile<o>_kij<k>.txt.
    $sformat(p_file_name, "psum_itile%0d_otile%0d_kij%0d.txt", itile, otile, kij);
    open_vec(p_file, p_file_name);
    n_bad = 0;
    for (t=0; t<len_nij; t=t+1) begin
      p_scan_file = $fscanf(p_file,"%128b", expect_vec);
      got_vec = core_instance.pmem_course.pmem_instance.memory[pass_base + t];
      if (p_scan_file != 1 || got_vec !== expect_vec) begin
        if (n_bad == 0)
          $display("PSUM MISMATCH pass otile=%0d itile=%0d kij=%0d pixel nij=%0d pmem addr=%0d\n  expected %h\n  actual   %h",
                   otile, itile, kij, t, pass_base + t, expect_vec, got_vec);
        n_bad = n_bad + 1;
        error = 1;
      end
    end
    $fclose(p_file);
    if (n_bad == 0) $display("pass otile=%0d itile=%0d kij=%0d psum check: %0d vectors matched at pmem %0d..%0d",
                             otile, itile, kij, len_nij, pass_base, pass_base + len_nij - 1);
    else begin
      $display("pass otile=%0d itile=%0d kij=%0d psum check: %0d of %0d vectors MISMATCH", otile, itile, kij, n_bad, len_nij);
      n_pass_bad = n_pass_bad + 1;
    end
    pass_checks = pass_checks + 1;

  end  // end of kij loop
  end  // end of itile loop
  cyc_passes = cyc_passes + (cycles - k);
  k = cycles;


  ////////// Accumulation (template verification loop), output tile otile /////////
  // ACC_RELU over the len_itile*len_kij pass psums of each output pixel
  // (acc_address_otile<o>.txt), sfp_out against out_otile<o>.txt.
  $sformat(f_name, "out_otile%0d.txt", otile);
  open_vec(out_file, f_name);
  $sformat(f_name, "acc_address_otile%0d.txt", otile);
  open_vec(acc_file, f_name);

  $display("############ Verification Start during accumulation, output tile %0d #############", otile);

  n_badv = 0;
  for (i=0; i<len_onij+1; i=i+1) begin

    #0.5 clk = 1'b0;
    #0.5 clk = 1'b1;

    if (i>0) begin
     out_scan_file = $fscanf(out_file,"%128b", answer); // reading from out file to answer
       if (out_scan_file == 1 && sfp_out == answer)
         $display("%2d-th output featuremap Data matched! :D (output tile %0d)", i, otile);
       else begin
         $display("%2d-th output featuremap Data ERROR!! (output tile %0d)", i, otile);
         $display("sfpout: %128b", sfp_out);
         $display("answer: %128b", answer);
         n_badv = n_badv + 1;
         error = 1;
       end
       tv_checks = tv_checks + 1;
    end

    #0.5 clk = 1'b0; reset = 1;
    #0.5 clk = 1'b1;
    #0.5 clk = 1'b0; reset = 0;
    #0.5 clk = 1'b1;

    for (j=0; j<len_itile*len_kij+1; j=j+1) begin

      #0.5 clk = 1'b0;
        if (j<len_itile*len_kij) begin CEN_pmem = 0; WEN_pmem = 1; acc_scan_file = $fscanf(acc_file,"%11b", A_pmem); end
                                 else  begin CEN_pmem = 1; WEN_pmem = 1; end

        if (j>0)  acc = 1;
      #0.5 clk = 1'b1;
    end

    #0.5 clk = 1'b0; acc = 0;
    #0.5 clk = 1'b1;
  end

  $fclose(acc_file);
  $fclose(out_file);
  //////////////////////////////////

  ////////// Stages 6 and 7, output tile otile /////////
  //   stage 6: reset, the len_itile*len_kij pass psums of acc_address_otile<o>.txt with
  //            acc one cycle behind under ACC_RAW, then a pmem write of sfp_out (the
  //            raw sum) at 0x620 + 16o + onij; checked against accsum_otile<o>.txt.
  //   stage 7: reset, one read of that raw sum under ACC_RELU, then a pmem write of
  //            sfp_out at 0x600 + 16o + onij; checked against writeback_otile<o>.txt.
  $sformat(f_name, "acc_address_otile%0d.txt", otile);
  open_vec(acc_file, f_name);
  $sformat(f_name, "accsum_otile%0d.txt", otile);
  open_vec(as_file, f_name);
  $sformat(f_name, "writeback_otile%0d.txt", otile);
  open_vec(wb_file, f_name);
  $sformat(f_name, "out_otile%0d.txt", otile);
  open_vec(out_file, f_name);
  $sformat(f_name, "raw_otile%0d.txt", otile);
  open_vec(raw_file, f_name);

  n_bad6 = 0;
  n_bad  = 0;
  for (i=0; i<len_onij; i=i+1) begin
    as_scan_file  = $fscanf(as_file,"%11b %128b", as_addr, expect_raw);
    wb_scan_file  = $fscanf(wb_file,"%11b %128b", wb_addr, expect_vec);
    out_scan_file = $fscanf(out_file,"%128b", out_line);
    raw_scan_file = $fscanf(raw_file,"%128b", raw_expect);
    if (as_scan_file != 2) fatal("an accsum_otile<o>.txt is short or malformed (regenerate the vectors)");
    if (wb_scan_file != 2 || out_scan_file != 1 || expect_vec !== out_line)
      fatal("writeback_otile<o>.txt does not match out_otile<o>.txt (regenerate the vectors)");
    if (raw_scan_file != 1 || raw_expect !== expect_raw)
      fatal("raw_otile<o>.txt does not match accsum_otile<o>.txt (regenerate the vectors)");
    if (as_addr !== acc_base + len_onij*otile + i || wb_addr !== wb_base + len_onij*otile + i)
      fatal("accsum/writeback addresses are off the tiled pmem map (regenerate the vectors)");

    // ---- stage 6: accumulate the pass psums under ACC_RAW, store the raw sum
    #0.5 clk = 1'b0; reset = 1; sfu_op = `SFU_OP_ACC_RAW;
    #0.5 clk = 1'b1;
    #0.5 clk = 1'b0; reset = 0;
    #0.5 clk = 1'b1;
    for (j=0; j<len_itile*len_kij+1; j=j+1) begin
      #0.5 clk = 1'b0;
        if (j<len_itile*len_kij) begin CEN_pmem = 0; WEN_pmem = 1; acc_scan_file = $fscanf(acc_file,"%11b", A_pmem); end
                                 else  begin CEN_pmem = 1; WEN_pmem = 1; end
        if (j>0)  acc = 1;
      #0.5 clk = 1'b1;
    end
    #0.5 clk = 1'b0; acc = 0; CEN_pmem = 0; WEN_pmem = 0; A_pmem = as_addr;
    #0.5 clk = 1'b1;
    #0.5 clk = 1'b0; CEN_pmem = 1; WEN_pmem = 1;
    #0.5 clk = 1'b1;
    #0.5 clk = 1'b0;
    #0.5 clk = 1'b1;
    got_vec = core_instance.pmem_course.pmem_instance.memory[as_addr];
    if (got_vec !== expect_raw) begin
      if (n_bad6 == 0)
        $display("STAGE 6 RAW-SUM MISMATCH output tile %0d pixel onij=%0d pmem addr=0x%h\n  expected %h\n  actual   %h",
                 otile, i, as_addr, expect_raw, got_vec);
      n_bad6 = n_bad6 + 1;
      error = 1;
    end
    as_checks = as_checks + 1;

    // ---- stage 7: reset, read the stored raw sum back once under ACC_RELU, store
    #0.5 clk = 1'b0; reset = 1; sfu_op = `SFU_OP_ACC_RELU;
    #0.5 clk = 1'b1;
    #0.5 clk = 1'b0; reset = 0;
    #0.5 clk = 1'b1;
    for (j=0; j<2; j=j+1) begin
      #0.5 clk = 1'b0;
        if (j<1) begin CEN_pmem = 0; WEN_pmem = 1; A_pmem = as_addr; end
                 else  begin CEN_pmem = 1; WEN_pmem = 1; end
        if (j>0)  acc = 1;
      #0.5 clk = 1'b1;
    end
    #0.5 clk = 1'b0; acc = 0; CEN_pmem = 0; WEN_pmem = 0; A_pmem = wb_addr;
    #0.5 clk = 1'b1;
    #0.5 clk = 1'b0; CEN_pmem = 1; WEN_pmem = 1;
    #0.5 clk = 1'b1;
    #0.5 clk = 1'b0;
    #0.5 clk = 1'b1;
    got_vec = core_instance.pmem_course.pmem_instance.memory[wb_addr];
    if (got_vec !== expect_vec) begin
      if (n_bad == 0)
        $display("STAGE 7 RELU MISMATCH output tile %0d pixel onij=%0d pmem addr=0x%h\n  expected %h\n  actual   %h",
                 otile, i, wb_addr, expect_vec, got_vec);
      n_bad = n_bad + 1;
      error = 1;
    end
    wb_checks = wb_checks + 1;
  end
  $fclose(acc_file);
  $fclose(as_file);
  $fclose(wb_file);
  $fclose(out_file);
  $fclose(raw_file);
  if (n_badv == 0) $display("Output tile %0d template verification: %0d outputs matched out_otile%0d.txt", otile, len_onij, otile);
  else             $display("Output tile %0d template verification: %0d of %0d outputs MISMATCH", otile, n_badv, len_onij);
  if (n_bad6 == 0) $display("Output tile %0d stage 6 raw-sum store-back check: %0d outputs stored at 0x%0h+onij and matched",
                            otile, len_onij, acc_base + len_onij*otile);
  else             $display("Output tile %0d stage 6 raw-sum store-back check: %0d of %0d outputs MISMATCH", otile, n_bad6, len_onij);
  if (n_bad == 0)  $display("Output tile %0d stage 7 ReLU store-back check: %0d outputs stored at 0x%0h+onij and matched",
                            otile, len_onij, wb_base + len_onij*otile);
  else             $display("Output tile %0d stage 7 ReLU store-back check: %0d of %0d outputs MISMATCH", otile, n_bad, len_onij);
  cyc_acc = cyc_acc + (cycles - k);
  //////////////////////////////////

  end  // end of otile loop

  // Final verdict, only after every check.
  `STUB_BANNER;
  $display("core_tiled_tb checks: %0d/%0d pass psum checks (%0d with mismatches), %0d/%0d template outputs, %0d/%0d stage 6, %0d/%0d stage 7",
           pass_checks, len_otile*len_itile*len_kij, n_pass_bad, tv_checks, len_otile*len_onij,
           as_checks, len_otile*len_onij, wb_checks, len_otile*len_onij);
  $display("core_tiled_tb cycles: %0d total (passes %0d, accumulate + stages 6/7 %0d, setup %0d)",
           cycles, cyc_passes, cyc_acc, cycles - cyc_passes - cyc_acc);
  if (pass_checks != len_otile*len_itile*len_kij || tv_checks != len_otile*len_onij ||
      as_checks != len_otile*len_onij || wb_checks != len_otile*len_onij) error = 1;
  if (error == 0) begin
  	$display("############ No error detected ##############");
  	$display("########### Project Completed !! ############");
  	$display("TB_PASS core_tiled_tb");
  end
  else
  	$display("TB_FAIL core_tiled_tb");

  for (t=0; t<10; t=t+1) begin
    #0.5 clk = 1'b0;
    #0.5 clk = 1'b1;
  end

  #10 $finish;

end

always @ (posedge clk) begin
   inst_w_q   <= inst_w;
   D_xmem_q   <= D_xmem;
   CEN_xmem_q <= CEN_xmem;
   WEN_xmem_q <= WEN_xmem;
   A_pmem_q   <= A_pmem;
   CEN_pmem_q <= CEN_pmem;
   WEN_pmem_q <= WEN_pmem;
   A_xmem_q   <= A_xmem;
   ofifo_rd_q <= ofifo_rd;
   acc_q      <= acc;
   sfu_op_q   <= sfu_op;
   ififo_wr_q <= ififo_wr;
   ififo_rd_q <= ififo_rd;
   l0_rd_q    <= l0_rd;
   l0_wr_q    <= l0_wr ;
   execute_q  <= execute;
   load_q     <= load;
end


endmodule
