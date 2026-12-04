// Created by prof. Mingu Kang @VVIP Lab in UCSD ECE department
// Please do not spread this code without permission 
//
// core_tb.v : course testbench template, completed by Part C.        OWNER: Part C
// This file is the fixed interface of the project: the template's 34-bit inst_q
// layout (bits 0 to 33) and its verification loop stay as given (the untouched
// original is course_templates/core_tb.v). Part C's changes, all marked "Part C":
//   * the word is widened to the 43-bit extension word (core inst_bw = INST_EXT_BW)
//     so stage 6 can select sfu_op = ACC_RAW; every bit above 33 is 0 except a
//     registered sfu_op, which is 0 (ACC_RELU, the template behaviour) everywhere
//     except stage 6;
//   * the five template gaps, by section name: "Kernel data writing to L0",
//     "Kernel loading to PEs", "Activation data writing to L0", "Execution",
//     "OFIFO READ";
//   * acc_file (acc_address.txt) is opened before the accumulation loop, and every
//     file open fails loudly when the file is missing;
//   * a psum check after "OFIFO READ" on every pass (pmem against psum_kij<k>.txt),
//     independent of the SFU;
//   * Part 1 Step 3's two store-backs after the template's verification (T03,
//     interfaces.md 5 and 13.3): stage 6 accumulates each output's 9 pass psums
//     under ACC_RAW and stores the raw sum at 0x610 + onij (checked against
//     accsum.txt and raw.txt); stage 7 resets, reads that sum back once under ACC_RELU and
//     stores the result at 0x600 + onij (checked against writeback.txt / out.txt);
//   * one shared `error` flag, initialised at the start. The template's
//     "No error detected" verdict is moved to the very end, so it prints only when
//     the template comparisons AND every appended check pass;
//   * bounded waits on ofifo_valid and the corelet `quiet` flag, plus a watchdog.
// The always block at the bottom registers every control into inst_q, so the core
// sees each one a cycle after it is set here. Run from a directory holding the
// files written by tools/gen_vectors.py (`make core` runs in vectors/).
`timescale 1ns/1ps
`include "core_defs.vh"
`include "stub_banner.vh"

module core_tb;

parameter bw = 4;
parameter psum_bw = 16;
parameter len_kij = 9;
parameter len_onij = 16;
parameter col = 8;
parameter row = 8;
parameter len_nij = 36;

reg clk = 0;
reg reset = 1;

// Part C (T03): the 43-bit extension word; bits 0..33 below are the template's.
// Signed off by the compiler owner on 2026-11-24 (PR #14, interfaces.md 1): every bit
// above 33 is 0 except sfu_op, which is ACC_RELU (the template behaviour) outside stage 6.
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
reg [8*30:1] stringvar;
reg [8*30:1] w_file_name;
wire ofifo_valid;
wire [col*psum_bw-1:0] sfp_out;

integer x_file, x_scan_file ; // file_handler
integer w_file, w_scan_file ; // file_handler
integer acc_file, acc_scan_file ; // file_handler
integer out_file, out_scan_file ; // file_handler
integer raw_file, raw_scan_file;
integer captured_data; 
integer t, i, j, k, kij;
integer error;

// ---------------------------------------------------------------- Part C additions
parameter ofifo_timeout = 2000;   // cycles allowed for one OFIFO READ section or wait
parameter watchdog_ns   = 400000; // whole-run bound
// SFU write-back addresses (0x600 + onij, interfaces.md 13.3) come from writeback.txt.

integer p_file, p_scan_file;      // psum_kij<k>.txt
integer wb_file, wb_scan_file;    // writeback.txt (stage 7)
integer as_file, as_scan_file;    // accsum.txt (stage 6)
integer rd_cnt, wr_cnt, since_rd, steps, n_bad;
integer pass_checks, wb_checks, as_checks, n_bad6;
reg [8*30:1] p_file_name;
reg [psum_bw*col-1:0] expect_vec, got_vec, out_line;
reg [10:0] wb_addr, as_addr;
reg [psum_bw*col-1:0] expect_raw, raw_expect;

task fatal;
  input [8*80:1] msg;
  begin
    $display("FATAL core_tb: %0s", msg);
    `STUB_BANNER;
    $display("TB_FAIL core_tb");
    $finish;
  end
endtask

initial begin
  #(watchdog_ns);
  $display("FATAL core_tb: watchdog expired after %0d ns", watchdog_ns);
  `STUB_BANNER;
  $display("TB_FAIL core_tb");
  $finish;
end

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


core  #(.bw(bw), .col(col), .row(row), .inst_bw(`INST_EXT_BW)) core_instance (   // Part C (T03): 43-bit word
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
  error    = 0;   // Part C: one shared flag for the template and the appended checks
  pass_checks = 0;
  wb_checks   = 0;
  as_checks   = 0;

  $dumpfile("core_tb.vcd");
  $dumpvars(0,core_tb);
  `STUB_BANNER;

  x_file = $fopen("activation_tile0.txt", "r");
  if (x_file == 0) fatal("cannot open activation_tile0.txt (run make vectors)");   // Part C
  // Following three lines are to remove the first three comment lines of the file
  x_scan_file = $fscanf(x_file,"%s", captured_data);
  x_scan_file = $fscanf(x_file,"%s", captured_data);
  x_scan_file = $fscanf(x_file,"%s", captured_data);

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
  for (t=0; t<len_nij; t=t+1) begin  
    #0.5 clk = 1'b0;  x_scan_file = $fscanf(x_file,"%32b", D_xmem); WEN_xmem = 0; CEN_xmem = 0; if (t>0) A_xmem = A_xmem + 1;
    #0.5 clk = 1'b1;   
  end

  #0.5 clk = 1'b0;  WEN_xmem = 1;  CEN_xmem = 1; A_xmem = 0;
  #0.5 clk = 1'b1; 

  $fclose(x_file);
  /////////////////////////////////////////////////


  for (kij=0; kij<9; kij=kij+1) begin  // kij loop

    case(kij)
     0: w_file_name = "weight_itile0_otile0_kij0.txt";
     1: w_file_name = "weight_itile0_otile0_kij1.txt";
     2: w_file_name = "weight_itile0_otile0_kij2.txt";
     3: w_file_name = "weight_itile0_otile0_kij3.txt";
     4: w_file_name = "weight_itile0_otile0_kij4.txt";
     5: w_file_name = "weight_itile0_otile0_kij5.txt";
     6: w_file_name = "weight_itile0_otile0_kij6.txt";
     7: w_file_name = "weight_itile0_otile0_kij7.txt";
     8: w_file_name = "weight_itile0_otile0_kij8.txt";
    endcase
    

    w_file = $fopen(w_file_name, "r");
    if (w_file == 0) fatal("cannot open a weight_itile0_otile0_kij<k>.txt file");   // Part C
    // Following three lines are to remove the first three comment lines of the file
    w_scan_file = $fscanf(w_file,"%s", captured_data);
    w_scan_file = $fscanf(w_file,"%s", captured_data);
    w_scan_file = $fscanf(w_file,"%s", captured_data);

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

    A_xmem = 11'b10000000000;

    for (t=0; t<col; t=t+1) begin  
      #0.5 clk = 1'b0;  w_scan_file = $fscanf(w_file,"%32b", D_xmem); WEN_xmem = 0; CEN_xmem = 0; if (t>0) A_xmem = A_xmem + 1; 
      #0.5 clk = 1'b1;  
    end

    #0.5 clk = 1'b0;  WEN_xmem = 1;  CEN_xmem = 1; A_xmem = 0;
    #0.5 clk = 1'b1; 
    /////////////////////////////////////



    /////// Kernel data writing to L0 ///////
    // Part C: read the col kernel words from xmem (0x400 upward) into L0. The SRAM
    // read address is registered, so l0_wr follows each read by one cycle.
    A_xmem = 11'b10000000000;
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
    // Part C: pop L0 into the array with load, one word per cycle. Word t is output
    // channel t; each PE keeps the first load token and forwards the rest east
    // (PR #1), so word t lands in column t. The intermission below drops load/l0_rd.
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
    // Part C: wait (bounded) until the kernel words have left L0 and the mesh, then
    // read the len_nij activation words from xmem into L0, l0_wr one cycle behind.
    steps = 0;
    while (core_instance.corelet_instance.quiet !== 1'b1 && steps < ofifo_timeout) begin
      #0.5 clk = 1'b0;
      #0.5 clk = 1'b1;
      steps = steps + 1;
    end
    if (core_instance.corelet_instance.quiet !== 1'b1) begin
      $display("ERROR pass kij=%0d: kernel load never went quiet within %0d cycles", kij, ofifo_timeout);
      error = 1;
    end
    A_xmem = 0;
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
    // Part C: pop L0 into the array with execute for len_nij cycles. Results enter
    // the OFIFO as each column's valid rises; OFIFO READ waits on ofifo_valid.
    for (t=0; t<len_nij; t=t+1) begin
      #0.5 clk = 1'b0;  l0_rd = 1; execute = 1;
      #0.5 clk = 1'b1;
    end
    #0.5 clk = 1'b0;  l0_rd = 0; execute = 0;
    #0.5 clk = 1'b1;
    /////////////////////////////////////



    //////// OFIFO READ ////////
    // Ideally, OFIFO should be read while execution, but we have enough ofifo
    // depth so we can fetch out after execution.
    // Part C: pop a vector whenever ofifo_valid shows one, and store it to pmem at
    // kij*len_nij + n in the cycle after its ofifo_rd (interfaces.md 13.2). Controls
    // reach the core a cycle late and the OFIFO pops a cycle after that, so the next
    // read waits 3 cycles for ofifo_valid to reflect the previous pop.
    rd_cnt = 0; wr_cnt = 0; since_rd = 3; steps = 0;
    while (wr_cnt < len_nij && steps < ofifo_timeout) begin
      #0.5 clk = 1'b0;
        if (ofifo_rd) begin CEN_pmem = 0; WEN_pmem = 0; A_pmem = kij*len_nij + wr_cnt; wr_cnt = wr_cnt + 1; end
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
      $display("ERROR pass kij=%0d OFIFO READ: stored %0d of %0d vectors in %0d cycles (ofifo_valid=%b)",
               kij, wr_cnt, len_nij, ofifo_timeout, ofifo_valid);
      error = 1;
    end
    /////////////////////////////////////

    // Part C check: the pass psums now in pmem against psum_kij<k>.txt (no SFU involved).
    $sformat(p_file_name, "psum_kij%0d.txt", kij);
    p_file = $fopen(p_file_name, "r");
    if (p_file == 0) fatal("cannot open a psum_kij<k>.txt file (run make vectors)");
    p_scan_file = $fscanf(p_file,"%s", captured_data);
    p_scan_file = $fscanf(p_file,"%s", captured_data);
    p_scan_file = $fscanf(p_file,"%s", captured_data);
    n_bad = 0;
    for (t=0; t<len_nij; t=t+1) begin
      p_scan_file = $fscanf(p_file,"%128b", expect_vec);
      got_vec = core_instance.pmem_course.pmem_instance.memory[kij*len_nij + t];
      if (p_scan_file != 1 || got_vec !== expect_vec) begin
        if (n_bad == 0)
          $display("PSUM MISMATCH pass kij=%0d pixel nij=%0d pmem addr=%0d\n  expected %h\n  actual   %h",
                   kij, t, kij*len_nij + t, expect_vec, got_vec);
        n_bad = n_bad + 1;
        error = 1;
      end
    end
    $fclose(p_file);
    if (n_bad == 0) $display("pass kij=%0d psum check: %0d vectors matched", kij, len_nij);
    else            $display("pass kij=%0d psum check: %0d of %0d vectors MISMATCH", kij, n_bad, len_nij);
    pass_checks = pass_checks + 1;


  end  // end of kij loop


  ////////// Accumulation /////////
  out_file = $fopen("out.txt", "r");
  if (out_file == 0) fatal("cannot open out.txt (run make vectors)");   // Part C

  // Following three lines are to remove the first three comment lines of the file
  out_scan_file = $fscanf(out_file,"%s", answer);
  out_scan_file = $fscanf(out_file,"%s", answer);
  out_scan_file = $fscanf(out_file,"%s", answer);
  raw_file = $fopen("raw.txt", "r");
  if (raw_file == 0) fatal("cannot open raw.txt (run make vectors)");
  raw_scan_file = $fscanf(raw_file,"%s", captured_data);
  raw_scan_file = $fscanf(raw_file,"%s", captured_data);
  raw_scan_file = $fscanf(raw_file,"%s", captured_data);

  // Part C: the template's `error = 0;` stood here. It is set at the start instead,
  // so failures in the per-pass psum checks are not forgotten.

  // Part C: the template reads acc_file below but never opens it.
  acc_file = $fopen("acc_address.txt", "r");
  if (acc_file == 0) fatal("cannot open acc_address.txt (run make vectors)");
  acc_scan_file = $fscanf(acc_file,"%s", captured_data);
  acc_scan_file = $fscanf(acc_file,"%s", captured_data);
  acc_scan_file = $fscanf(acc_file,"%s", captured_data);



  $display("############ Verification Start during accumulation #############"); 

  for (i=0; i<len_onij+1; i=i+1) begin 

    #0.5 clk = 1'b0; 
    #0.5 clk = 1'b1; 

    if (i>0) begin
     out_scan_file = $fscanf(out_file,"%128b", answer); // reading from out file to answer
       if (sfp_out == answer)
         $display("%2d-th output featuremap Data matched! :D", i); 
       else begin
         $display("%2d-th output featuremap Data ERROR!!", i); 
         $display("sfpout: %128b", sfp_out);
         $display("answer: %128b", answer);
         error = 1;
       end
    end
   
 
    #0.5 clk = 1'b0; reset = 1;
    #0.5 clk = 1'b1;  
    #0.5 clk = 1'b0; reset = 0; 
    #0.5 clk = 1'b1;  

    for (j=0; j<len_kij+1; j=j+1) begin 

      #0.5 clk = 1'b0;   
        if (j<len_kij) begin CEN_pmem = 0; WEN_pmem = 1; acc_scan_file = $fscanf(acc_file,"%11b", A_pmem); end
                       else  begin CEN_pmem = 1; WEN_pmem = 1; end

        if (j>0)  acc = 1;  
      #0.5 clk = 1'b1;   
    end

    #0.5 clk = 1'b0; acc = 0;
    #0.5 clk = 1'b1; 
  end


  // Part C: the template's "No error detected" verdict stood here. It is moved to
  // the end of the run, after the write-back check.

  $fclose(acc_file);
  //////////////////////////////////

  ////////// Part C (T03): Part 1 Step 3 store-backs, stages 6 and 7 /////////
  // interfaces.md 5 and 13.3. For each output pixel onij:
  //   stage 6: reset, the 9 pass psums of acc_address.txt with acc one cycle behind
  //            under ACC_RAW, then a pmem write of sfp_out (the raw sum) at
  //            0x610 + onij; checked against accsum.txt.
  //   stage 7: reset, one read of that raw sum under ACC_RELU, then a pmem write of
  //            sfp_out (its ReLU) at 0x600 + onij; checked against writeback.txt,
  //            which must equal out.txt.
  // Each write goes in the acc = 0 word right after the last accumulate: no OFIFO
  // read is pending, so pmem_d is sfp_out, valid in that cycle for both ops.
  acc_file = $fopen("acc_address.txt", "r");
  if (acc_file == 0) fatal("cannot reopen acc_address.txt");
  acc_scan_file = $fscanf(acc_file,"%s", captured_data);
  acc_scan_file = $fscanf(acc_file,"%s", captured_data);
  acc_scan_file = $fscanf(acc_file,"%s", captured_data);
  as_file = $fopen("accsum.txt", "r");
  if (as_file == 0) fatal("cannot open accsum.txt (run make vectors)");
  as_scan_file = $fscanf(as_file,"%s", captured_data);
  as_scan_file = $fscanf(as_file,"%s", captured_data);
  as_scan_file = $fscanf(as_file,"%s", captured_data);
  wb_file = $fopen("writeback.txt", "r");
  if (wb_file == 0) fatal("cannot open writeback.txt (run make vectors)");
  wb_scan_file = $fscanf(wb_file,"%s", captured_data);
  wb_scan_file = $fscanf(wb_file,"%s", captured_data);
  wb_scan_file = $fscanf(wb_file,"%s", captured_data);
  out_file = $fopen("out.txt", "r");
  if (out_file == 0) fatal("cannot reopen out.txt");
  out_scan_file = $fscanf(out_file,"%s", answer);
  out_scan_file = $fscanf(out_file,"%s", answer);
  out_scan_file = $fscanf(out_file,"%s", answer);

  n_bad6 = 0;
  n_bad  = 0;
  for (i=0; i<len_onij; i=i+1) begin
    as_scan_file  = $fscanf(as_file,"%11b %128b", as_addr, expect_raw);
    wb_scan_file  = $fscanf(wb_file,"%11b %128b", wb_addr, expect_vec);
    out_scan_file = $fscanf(out_file,"%128b", out_line);
    raw_scan_file = $fscanf(raw_file,"%128b", raw_expect);
    if (as_scan_file != 2) fatal("accsum.txt is short or malformed (regenerate the vectors)");
    if (wb_scan_file != 2 || out_scan_file != 1 || expect_vec !== out_line)
      fatal("writeback.txt does not match out.txt (regenerate the vectors)");
    if (raw_scan_file != 1 || raw_expect !== expect_raw)
      fatal("raw.txt does not match accsum.txt (regenerate the vectors)");

    // ---- stage 6: accumulate the 9 pass psums under ACC_RAW, store the raw sum
    #0.5 clk = 1'b0; reset = 1; sfu_op = `SFU_OP_ACC_RAW;
    #0.5 clk = 1'b1;
    #0.5 clk = 1'b0; reset = 0;
    #0.5 clk = 1'b1;
    for (j=0; j<len_kij+1; j=j+1) begin
      #0.5 clk = 1'b0;
        if (j<len_kij) begin CEN_pmem = 0; WEN_pmem = 1; acc_scan_file = $fscanf(acc_file,"%11b", A_pmem); end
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
        $display("STAGE 6 RAW-SUM MISMATCH output pixel onij=%0d pmem addr=0x%h\n  expected %h\n  actual   %h",
                 i, as_addr, expect_raw, got_vec);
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
        $display("STAGE 7 RELU MISMATCH output pixel onij=%0d pmem addr=0x%h\n  expected %h\n  actual   %h",
                 i, wb_addr, expect_vec, got_vec);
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
  if (n_bad6 == 0) $display("Stage 6 raw-sum store-back check: %0d outputs stored at 0x610+onij and matched", len_onij);
  else             $display("Stage 6 raw-sum store-back check: %0d of %0d outputs MISMATCH", n_bad6, len_onij);
  if (n_bad == 0)  $display("Stage 7 ReLU store-back check: %0d outputs stored at 0x600+onij and matched", len_onij);
  else             $display("Stage 7 ReLU store-back check: %0d of %0d outputs MISMATCH", n_bad, len_onij);
  //////////////////////////////////

  // Final verdict (template wording), only after every check.
  `STUB_BANNER;
  $display("Part C checks run: %0d of %0d pass psum checks, %0d of %0d stage 6 checks, %0d of %0d stage 7 checks",
           pass_checks, len_kij, as_checks, len_onij, wb_checks, len_onij);
  if (pass_checks != len_kij || as_checks != len_onij || wb_checks != len_onij) error = 1;
  if (error == 0) begin
  	$display("############ No error detected ##############");
  	$display("########### Project Completed !! ############");
  	$display("TB_PASS core_tb");
  end
  else
  	$display("TB_FAIL core_tb");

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
   sfu_op_q   <= sfu_op;   // Part C (T03)
   ififo_wr_q <= ififo_wr;
   ififo_rd_q <= ififo_rd;
   l0_rd_q    <= l0_rd;
   l0_wr_q    <= l0_wr ;
   execute_q  <= execute;
   load_q     <= load;
end


endmodule




