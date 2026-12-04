// pe_fused_eq_tb.v : randomized equivalence of the split and fused PE datapaths.  OWNER: Part A
//
// Four configurations (psum_bw 16 and 24, weight_rearm 0 and 1), each with three 8x8
// mac_array instances: fused = 0 (reference, the split datapath), 1 and 2 (mac_tile.v).
// All twelve get the same random stimulus on one clock. In every cycle, after the
// inputs of that cycle have settled, every output port bit of every array (out_s,
// valid) and of every PE (out_s, out_e, inst_e) of the fused instances must equal (===)
// the reference.
//
// Stimulus: WS and OS segments of random length. Mode changes only when the array is
// idle (no load or execute token for row + col + 4 cycles; drain stays random, so a
// drain may be on when the mode changes). Inside a segment, random phases: mixed
// tokens, execute bursts, stalls, drain right after an execute, drain together with an
// execute, eight-cycle drains, act_signed held or toggling every cycle; random in_w and
// in_n (all psum bits); resets of one to three cycles at random times.
//
// Coverage (on the fused = 1 instance of psum_bw 16, weight_rearm 0) must be non-zero:
// a drain while a PE holds a pending non-zero product, a drain together with an execute
// token at a PE, act_signed differing from the sign registered with a pending product of
// a negative activation, OS and WS executes, WS loads, resets, mode changes both ways.
//
//   make unit T=pe_fused_eq_tb                      (15000 cycles, seed 1; also in make units)
//   vvp ... +cycles=250000 +seed=7
// Prints TB_PASS pe_fused_eq_tb or TB_FAIL pe_fused_eq_tb at the end.

`timescale 1ns/1ps

module pe_fused_eq_tb;

  parameter bw  = 4;
  parameter row = 8;
  parameter col = 8;
  localparam PMAX = 24;
  localparam NCFG = 4;          // cfg k: psum_bw = k[0] ? 24 : 16, weight_rearm = k[1]
  localparam IDLE_WAIT = row + col + 4;

  reg clk = 0;
  reg reset = 1;
  reg mode = 0, drain = 0, act_signed = 0;
  reg [1:0] inst_w = 0;
  reg [row*bw-1:0] in_w = 0;
  reg [col*PMAX-1:0] in_n = 0;

  always #5 clk = ~clk;

  // per configuration: mismatch flags of variant 1 and 2 against the reference
  wire [NCFG-1:0] diff1_arr, diff2_arr, diff1_pe, diff2_pe;

  // coverage events (fused = 1 instance of cfg 0), one bit per PE
  wire [row*col-1:0] ev_pend_drain, ev_exec_drain, ev_sign;

  genvar k, r, c;
  generate
    for (k = 0; k < NCFG; k = k + 1) begin : cfg
      localparam PBW = (k % 2) ? 24 : 16;
      localparam RA  = k / 2;
      wire [col*PBW-1:0] out0, out1, out2;
      wire [col-1:0] v0, v1, v2;

      mac_array #(.bw(bw), .psum_bw(PBW), .col(col), .row(row), .weight_rearm(RA), .fused(0)) a0 (
        .clk(clk), .reset(reset), .in_w(in_w), .in_n(in_n[col*PBW-1:0]), .inst_w(inst_w),
        .out_s(out0), .valid(v0), .mode(mode), .drain(drain), .act_signed(act_signed));
      mac_array #(.bw(bw), .psum_bw(PBW), .col(col), .row(row), .weight_rearm(RA), .fused(1)) a1 (
        .clk(clk), .reset(reset), .in_w(in_w), .in_n(in_n[col*PBW-1:0]), .inst_w(inst_w),
        .out_s(out1), .valid(v1), .mode(mode), .drain(drain), .act_signed(act_signed));
      mac_array #(.bw(bw), .psum_bw(PBW), .col(col), .row(row), .weight_rearm(RA), .fused(2)) a2 (
        .clk(clk), .reset(reset), .in_w(in_w), .in_n(in_n[col*PBW-1:0]), .inst_w(inst_w),
        .out_s(out2), .valid(v2), .mode(mode), .drain(drain), .act_signed(act_signed));

      assign diff1_arr[k] = (out1 !== out0) || (v1 !== v0);
      assign diff2_arr[k] = (out2 !== out0) || (v2 !== v0);

      wire [row*col-1:0] d1, d2;
      for (r = 0; r < row; r = r + 1) begin : pr
        for (c = 0; c < col; c = c + 1) begin : pc
          assign d1[r*col+c] =
            (a1.mesh_row[r].row_instance.column[c].tile.out_s  !== a0.mesh_row[r].row_instance.column[c].tile.out_s)  ||
            (a1.mesh_row[r].row_instance.column[c].tile.out_e  !== a0.mesh_row[r].row_instance.column[c].tile.out_e)  ||
            (a1.mesh_row[r].row_instance.column[c].tile.inst_e !== a0.mesh_row[r].row_instance.column[c].tile.inst_e);
          assign d2[r*col+c] =
            (a2.mesh_row[r].row_instance.column[c].tile.out_s  !== a0.mesh_row[r].row_instance.column[c].tile.out_s)  ||
            (a2.mesh_row[r].row_instance.column[c].tile.out_e  !== a0.mesh_row[r].row_instance.column[c].tile.out_e)  ||
            (a2.mesh_row[r].row_instance.column[c].tile.inst_e !== a0.mesh_row[r].row_instance.column[c].tile.inst_e);
        end
      end
      assign diff1_pe[k] = |d1;
      assign diff2_pe[k] = |d2;
    end

    for (r = 0; r < row; r = r + 1) begin : cr
      for (c = 0; c < col; c = c + 1) begin : cc
        wire       pend = cfg[0].a1.mesh_row[r].row_instance.column[c].tile.inst_q[1];
        wire [bw-1:0] aq = cfg[0].a1.mesh_row[r].row_instance.column[c].tile.a_q;
        wire [bw-1:0] wq = cfg[0].a1.mesh_row[r].row_instance.column[c].tile.weight_q;
        wire       asq  = cfg[0].a1.mesh_row[r].row_instance.column[c].tile.g_fused.as_q;
        wire       iw1  = cfg[0].a1.mesh_row[r].row_instance.column[c].tile.inst_w[1];
        assign ev_pend_drain[r*col+c] = mode && drain && pend && (aq != 0) && (wq != 0);
        assign ev_exec_drain[r*col+c] = mode && drain && iw1;
        assign ev_sign[r*col+c]       = mode && pend && (asq != act_signed) && aq[bw-1] && (wq != 0);
      end
    end
  endgenerate

  function integer pct;   // random number in 0..99
    input integer dummy;
    begin
      pct = $unsigned($random(seed)) % 100;
    end
  endfunction

  integer cycles, seed, seed0, n, i;
  integer seg_left, phase, phase_left, reset_left, quiet, sign_mode, drain_left;
  integer err1, err2;
  integer c_pend_drain, c_exec_drain, c_sign, c_os_exec, c_ws_exec, c_ws_load, c_reset;
  integer c_ws2os, c_os2ws, c_drain, c_segments;
  reg want_switch, last_exec;

  initial begin
    if (!$value$plusargs("cycles=%d", cycles)) cycles = 15000;
    if (!$value$plusargs("seed=%d", seed)) seed = 1;
    seed0 = seed;
    err1 = 0; err2 = 0;
    c_pend_drain = 0; c_exec_drain = 0; c_sign = 0; c_os_exec = 0; c_ws_exec = 0; c_ws_load = 0;
    c_reset = 0; c_ws2os = 0; c_os2ws = 0; c_drain = 0; c_segments = 0;
    seg_left = 0; phase = 0; phase_left = 0; reset_left = 2; quiet = 0; sign_mode = 0;
    drain_left = 0; want_switch = 0; last_exec = 0;

    for (n = 0; n < cycles; n = n + 1) begin
      @(negedge clk);

      // ---------------------------------------------------------------- segment / mode
      if (seg_left == 0 && !want_switch) want_switch = 1;
      if (want_switch && quiet >= IDLE_WAIT) begin
        // the array is idle: change mode (or keep it) and start a new segment
        if (pct(0) < 70) begin
          if (mode) c_os2ws = c_os2ws + 1; else c_ws2os = c_ws2os + 1;
          mode = !mode;
        end
        want_switch = 0;
        seg_left = 100 + ($unsigned($random(seed)) % 3000);
        phase_left = 0;
        c_segments = c_segments + 1;
      end
      if (seg_left > 0) seg_left = seg_left - 1;

      if (phase_left == 0) begin
        phase = $unsigned($random(seed)) % 6;
        phase_left = 10 + ($unsigned($random(seed)) % 300);
        sign_mode = $unsigned($random(seed)) % 3;   // 0 held, 1 rare changes, 2 every cycle random
      end
      phase_left = phase_left - 1;

      // ---------------------------------------------------------------- reset
      if (reset_left > 0) begin
        reset = 1; reset_left = reset_left - 1;
      end else if (pct(0) == 0 && pct(0) < 5) begin
        reset = 1; reset_left = $unsigned($random(seed)) % 3;
      end else
        reset = 0;

      // ---------------------------------------------------------------- act_signed
      case (sign_mode)
        0: ;
        1: if (pct(0) < 3) act_signed = !act_signed;
        default: act_signed = $random(seed);
      endcase

      // ---------------------------------------------------------------- tokens, drain
      inst_w = 2'b00;
      if (mode) begin
        case (phase)
          0: begin inst_w[1] = (pct(0) < 50); drain = (pct(0) < 10); end            // mixed
          1: begin inst_w[1] = (pct(0) < 90); drain = (pct(0) < 2);  end            // execute burst
          2: begin inst_w[1] = (pct(0) < 10); drain = (pct(0) < 5);  end            // stalls
          3: begin inst_w[1] = (pct(0) < 50); drain = (pct(0) < 50); end            // drain with / after execute
          4: begin                                                                    // drain right after an execute
               if (drain_left > 0) begin drain = 1; drain_left = drain_left - 1; inst_w[1] = (pct(0) < 20); end
               else if (last_exec && pct(0) < 40) begin drain = 1; drain_left = $unsigned($random(seed)) % 8; end
               else begin drain = 0; inst_w[1] = (pct(0) < 70); end
             end
          default: begin                                                              // eight-cycle drains
               if (drain_left > 0) begin drain = 1; drain_left = drain_left - 1; end
               else if (pct(0) < 5) begin drain = 1; drain_left = 7; end
               else begin drain = 0; inst_w[1] = (pct(0) < 60); end
             end
        endcase
        inst_w[0] = (pct(0) < 10);       // OS ignores load tokens
      end else begin
        drain = (pct(0) < 10);           // WS ignores drain
        case (phase)
          0, 1: inst_w = (pct(0) < 60) ? 2'b01 : ((pct(0) < 50) ? 2'b10 : 2'b00);    // loads then executes
          2:    inst_w = $random(seed);                                               // any token, also 11
          3:    inst_w = (pct(0) < 80) ? 2'b10 : 2'b00;                               // execute burst
          4:    inst_w = (pct(0) < 10) ? {1'b0, 1'b1} << ($unsigned($random(seed)) % 2) : 2'b00; // stalls
          default: inst_w = (pct(0) < 30) ? 2'b01 : ((pct(0) < 70) ? 2'b10 : 2'b00);
        endcase
      end
      if (want_switch) inst_w = 2'b00;  // let the array go idle before the mode changes

      for (i = 0; i < row; i = i + 1) in_w[i*bw +: bw] = $random(seed);
      for (i = 0; i < col; i = i + 1) in_n[i*PMAX +: PMAX] = $random(seed);

      if (inst_w != 2'b00) quiet = 0; else quiet = quiet + 1;
      last_exec = inst_w[1] && !reset;

      // ---------------------------------------------------------------- compare
      #1;
      if ((|diff1_arr) || (|diff1_pe)) begin
        err1 = err1 + 1;
        if (err1 <= 10)
          $display("cycle %0d: fused=1 differs (array cfg %b, PE cfg %b) mode %b drain %b reset %b",
                   n, diff1_arr, diff1_pe, mode, drain, reset);
      end
      if ((|diff2_arr) || (|diff2_pe)) begin
        err2 = err2 + 1;
        if (err2 <= 10)
          $display("cycle %0d: fused=2 differs (array cfg %b, PE cfg %b) mode %b drain %b reset %b",
                   n, diff2_arr, diff2_pe, mode, drain, reset);
      end

      // ---------------------------------------------------------------- coverage
      if (reset) c_reset = c_reset + 1;
      else begin
        if (|ev_pend_drain) c_pend_drain = c_pend_drain + 1;
        if (|ev_exec_drain) c_exec_drain = c_exec_drain + 1;
        if (|ev_sign)       c_sign = c_sign + 1;
        if (mode && drain)  c_drain = c_drain + 1;
        if (mode && inst_w[1] && !drain) c_os_exec = c_os_exec + 1;
        if (!mode && inst_w[1]) c_ws_exec = c_ws_exec + 1;
        if (!mode && inst_w[0]) c_ws_load = c_ws_load + 1;
      end
    end

    $display("pe_fused_eq_tb: %0d cycles, seed %0d, 4 configurations (psum_bw 16/24 x weight_rearm 0/1)", cycles, seed0);
    $display("  coverage (cycles): drain with a pending product %0d, drain with an execute at a PE %0d,", c_pend_drain, c_exec_drain);
    $display("    act_signed changed under a pending negative product %0d, OS executes %0d, OS drains %0d,", c_sign, c_os_exec, c_drain);
    $display("    WS executes %0d, WS loads %0d, resets %0d, mode changes WS->OS %0d OS->WS %0d, segments %0d",
             c_ws_exec, c_ws_load, c_reset, c_ws2os, c_os2ws, c_segments);
    $display("  mismatching cycles: fused=1 %0d, fused=2 %0d", err1, err2);
    if (err1 == 0 && err2 == 0 && c_pend_drain > 0 && c_exec_drain > 0 && c_sign > 0 && c_os_exec > 0 &&
        c_ws_exec > 0 && c_ws_load > 0 && c_reset > 0 && c_ws2os > 0 && c_os2ws > 0)
      $display("TB_PASS pe_fused_eq_tb");
    else
      $display("TB_FAIL pe_fused_eq_tb");
    $finish;
  end

endmodule
