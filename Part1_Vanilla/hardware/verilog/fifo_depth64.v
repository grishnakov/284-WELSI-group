// Created by prof. Mingu Kang @VVIP Lab in UCSD ECE department
// Please do not spread this code without permission 
module fifo_depth64 (rd_clk, wr_clk, in, out, rd, wr, o_full, o_empty, reset);

  parameter bw = 4;
  parameter simd = 1;
  parameter lrf_depth = 1;
  // [ext] Timing options, both cycle-exact (identical behaviour at every clock edge).
  // The defaults keep the course template's combinational read and flags.
  //   reg_head  = 1 : `out` comes from a register instead of the 64:1 read mux.
  //   reg_flags = 1 : o_empty / o_full come from registers instead of pointer compares.
  // Both assume rd_clk and wr_clk are the same clock (true for every instance here).
  parameter reg_head  = 0;
  parameter reg_flags = 0;
  // [ext] Experiment, not the graded configuration (see fpga/README.md):
  //   use_ram = 1 : the 64 entries live in an inferred synchronous block RAM (M9K on
  //                 Cyclone IV) instead of q0..q63; `out` is still q[rd_ptr] in every
  //                 cycle. Takes precedence over reg_head.
  parameter use_ram   = 0;
  // [ext] Experiment, not the graded configuration: with use_ram = 1,
  //   ram_head = 1 : keep a registered head in front of the block RAM, so `out` leaves a
  //                  register instead of the RAM's read data (see g_ram_head below).
  //                  Cycle-exact like use_ram alone. Ignored when use_ram = 0.
  parameter ram_head  = 0;

  input  rd_clk;
  input  wr_clk;
  input  rd;
  input  wr;
  input  reset;
  output o_full;
  output o_empty;
  input  [simd*bw-1:0] in;
  output [simd*bw-1:0] out;

  wire [simd*bw-1:0] out_sub0_0;
  wire [simd*bw-1:0] out_sub0_1;
  wire [simd*bw-1:0] out_sub0_2;
  wire [simd*bw-1:0] out_sub0_3;
  wire [simd*bw-1:0] out_sub1_0;
  wire [simd*bw-1:0] out_sub1_1;
  wire full, empty;

  reg [6:0] rd_ptr = 7'b0000000;
  reg [6:0] wr_ptr = 7'b0000000;

  reg [simd*bw-1:0] q0;
  reg [simd*bw-1:0] q1;
  reg [simd*bw-1:0] q2;
  reg [simd*bw-1:0] q3;
  reg [simd*bw-1:0] q4;
  reg [simd*bw-1:0] q5;
  reg [simd*bw-1:0] q6;
  reg [simd*bw-1:0] q7;
  reg [simd*bw-1:0] q8;
  reg [simd*bw-1:0] q9;
  reg [simd*bw-1:0] q10;
  reg [simd*bw-1:0] q11;
  reg [simd*bw-1:0] q12;
  reg [simd*bw-1:0] q13;
  reg [simd*bw-1:0] q14;
  reg [simd*bw-1:0] q15;
  reg [simd*bw-1:0] q16;
  reg [simd*bw-1:0] q17;
  reg [simd*bw-1:0] q18;
  reg [simd*bw-1:0] q19;
  reg [simd*bw-1:0] q20;
  reg [simd*bw-1:0] q21;
  reg [simd*bw-1:0] q22;
  reg [simd*bw-1:0] q23;
  reg [simd*bw-1:0] q24;
  reg [simd*bw-1:0] q25;
  reg [simd*bw-1:0] q26;
  reg [simd*bw-1:0] q27;
  reg [simd*bw-1:0] q28;
  reg [simd*bw-1:0] q29;
  reg [simd*bw-1:0] q30;
  reg [simd*bw-1:0] q31;
  reg [simd*bw-1:0] q32;
  reg [simd*bw-1:0] q33;
  reg [simd*bw-1:0] q34;
  reg [simd*bw-1:0] q35;
  reg [simd*bw-1:0] q36;
  reg [simd*bw-1:0] q37;
  reg [simd*bw-1:0] q38;
  reg [simd*bw-1:0] q39;
  reg [simd*bw-1:0] q40;
  reg [simd*bw-1:0] q41;
  reg [simd*bw-1:0] q42;
  reg [simd*bw-1:0] q43;
  reg [simd*bw-1:0] q44;
  reg [simd*bw-1:0] q45;
  reg [simd*bw-1:0] q46;
  reg [simd*bw-1:0] q47;
  reg [simd*bw-1:0] q48;
  reg [simd*bw-1:0] q49;
  reg [simd*bw-1:0] q50;
  reg [simd*bw-1:0] q51;
  reg [simd*bw-1:0] q52;
  reg [simd*bw-1:0] q53;
  reg [simd*bw-1:0] q54;
  reg [simd*bw-1:0] q55;
  reg [simd*bw-1:0] q56;
  reg [simd*bw-1:0] q57;
  reg [simd*bw-1:0] q58;
  reg [simd*bw-1:0] q59;
  reg [simd*bw-1:0] q60;
  reg [simd*bw-1:0] q61;
  reg [simd*bw-1:0] q62;
  reg [simd*bw-1:0] q63;

 // [ext] reg_flags: empty_q/full_q are computed from the pointer values the next
 // edge will load (rd_n, wr_n use the same update rules as the pointer always blocks
 // below), so after every edge they equal the compare of the current pointers. The
 // 7-bit compare moves off the paths that use the flags (the ififo output gate, the
 // read enable and the head register below).
 generate
   if (reg_flags) begin : g_reg_flags
     reg empty_q = 1'b1;  // pointers start equal
     reg full_q  = 1'b0;
     wire [6:0] rd_n = reset ? 7'd0 : (((rd == 1) && (empty == 0)) ? rd_ptr + 7'd1 : rd_ptr);
     wire [6:0] wr_n = reset ? 7'd0 : (((wr == 1) && (full  == 0)) ? wr_ptr + 7'd1 : wr_ptr);
     always @ (posedge rd_clk) begin
       empty_q <= (wr_n == rd_n);
       full_q  <= (wr_n[5:0] == rd_n[5:0]) && (wr_n[6] != rd_n[6]);
     end
     assign empty = empty_q;
     assign full  = full_q;
   end
   else begin : g_comb_flags
     assign empty = (wr_ptr == rd_ptr) ? 1'b1 : 1'b0 ;
     assign full  = ((wr_ptr[5:0] == rd_ptr[5:0]) && (wr_ptr[6] != rd_ptr[6])) ? 1'b1 : 1'b0;
   end
 endgenerate

 assign o_full  = full;
 assign o_empty = empty;


  fifo_mux_16_1 #(.bw(bw)) fifo_mux_16_1a (.in0(q0), .in1(q1), .in2(q2), .in3(q3), .in4(q4), .in5(q5), .in6(q6), .in7(q7),
                                                        .in8(q8), .in9(q9), .in10(q10), .in11(q11), .in12(q12), .in13(q13), .in14(q14), .in15(q15),
                        	                        .sel(rd_ptr[3:0]), .out(out_sub0_0));

  fifo_mux_16_1 #(.bw(bw)) fifo_mux_16_1b (.in0(q16), .in1(q17), .in2(q18), .in3(q19), .in4(q20), .in5(q21), .in6(q22), .in7(q23),
                                                        .in8(q24), .in9(q25), .in10(q26), .in11(q27), .in12(q28), .in13(q29), .in14(q30), .in15(q31),
                        	                        .sel(rd_ptr[3:0]), .out(out_sub0_1));

  fifo_mux_16_1 #(.bw(bw)) fifo_mux_16_1c (.in0(q32), .in1(q33), .in2(q34), .in3(q35), .in4(q36), .in5(q37), .in6(q38), .in7(q39),
                                                        .in8(q40), .in9(q41), .in10(q42), .in11(q43), .in12(q44), .in13(q45), .in14(q46), .in15(q47),
                        	                        .sel(rd_ptr[3:0]), .out(out_sub0_2));

  fifo_mux_16_1 #(.bw(bw)) fifo_mux_16_1d (.in0(q48), .in1(q49), .in2(q50), .in3(q51), .in4(q52), .in5(q53), .in6(q54), .in7(q55),
                                                        .in8(q56), .in9(q57), .in10(q58), .in11(q59), .in12(q60), .in13(q61), .in14(q62), .in15(q63),
                        	                        .sel(rd_ptr[3:0]), .out(out_sub0_3));


  fifo_mux_2_1 #(.bw(bw)) fifo_mux_2_1a   (.in0(out_sub0_0), .in1(out_sub0_1), .sel(rd_ptr[4]), .out(out_sub1_0));
  fifo_mux_2_1 #(.bw(bw)) fifo_mux_2_1b   (.in0(out_sub0_2), .in1(out_sub0_3), .sel(rd_ptr[4]), .out(out_sub1_1));
  
  wire [simd*bw-1:0] head_comb;  // q[rd_ptr], the template's combinational read
  fifo_mux_2_1 #(.bw(bw)) fifo_mux_2_1c   (.in0(out_sub1_0), .in1(out_sub1_1), .sel(rd_ptr[5]), .out(head_comb));

  // [ext] reg_head: head_q holds q[rd_ptr] in every cycle, so `out` is the same
  // value the combinational read gives, but it leaves a register and the 64:1 mux is
  // no longer in front of the consumer (the PE multipliers in L0 and IFIFO).
  // head_q loads, at each edge, the entry that will be at the head after the edge:
  //   - reset: rd_ptr becomes 0 and no write happens, so the head is q0;
  //   - a write into the slot that will be the head: the written word (bypass);
  //   - a pop: q[rd_ptr+1], read through a second mux indexed by rd_p1, a register
  //     that always holds rd_ptr+1, so this mux is also register-fed;
  //   - otherwise: q[rd_ptr], unchanged.
  // The write bypass compares wr_ptr with the slot that will be the head, which
  // covers a write into an empty FIFO and the template's overwrite of the head slot
  // when wr is held while full.
  generate
    if (use_ram && ram_head) begin : g_ram_head
      // Block-RAM storage behind a registered head (first-word fall-through). head_q
      // holds q[rd_ptr] in every cycle, as in g_reg_head. The RAM is read with the slot
      // after the head the next edge will hold (rd_n + 1), so in every cycle ram_next
      // holds q[rd_ptr + 1]: the word the head loads on a pop. At each edge head_q
      // loads the word that will be at the head after the edge:
      //   - reset: rd_ptr becomes 0 and no write happens, so the head is q0. A RAM read
      //     port cannot show slot 0 at that edge, so slot0_q shadows every write into
      //     slot 0 and the head loads it (bit-identical to the register FIFO, which shows
      //     the stale q0 while empty after a reset);
      //   - a write into the slot that will be the head: the written word (bypass);
      //   - a pop: ram_next;
      //   - otherwise: unchanged.
      // A Cyclone IV block RAM returns the old word when the slot it reads is written in
      // the same cycle; byp_q / byp_d cover that for the prefetched slot, as in g_ram.
      // The pointers, the flags and the write rule (any wr outside reset, at wr_ptr) are
      // those of the register FIFO. q0..q63 and the read mux are unused and removed.
      (* ramstyle = "M9K" *) reg [simd*bw-1:0] mem [0:63];
      reg  [simd*bw-1:0] rdata_q, byp_d, head_q, slot0_q;
      reg  byp_q;
      wire pop = (rd == 1) && (empty == 0);
      wire [5:0] rd_n  = reset ? 6'd0 : (pop ? rd_ptr[5:0] + 6'd1 : rd_ptr[5:0]);
      wire [5:0] ra    = rd_n + 6'd1;   // the slot after the next head
      wire [simd*bw-1:0] ram_next = byp_q ? byp_d : rdata_q;
      always @ (posedge rd_clk) begin
        if (!reset && (wr == 1)) mem[wr_ptr[5:0]] <= in;
        rdata_q <= mem[ra];
        byp_q   <= !reset && (wr == 1) && (wr_ptr[5:0] == ra);
        byp_d   <= in;
        if (!reset && (wr == 1) && (wr_ptr[5:0] == 6'd0)) slot0_q <= in;
        if (reset)                                     head_q <= slot0_q;
        else if ((wr == 1) && (wr_ptr[5:0] == rd_n))   head_q <= in;
        else if (pop)                                  head_q <= ram_next;
      end
      assign out = head_q;
    end
    else if (use_ram) begin : g_ram
      // The RAM is read with the read pointer the next edge will load (rd_n), so its
      // registered output holds mem[rd_ptr] in the cycle after, which is the value
      // the combinational read gives. Writes use the template's rule (any wr outside
      // reset, at wr_ptr). A Cyclone IV block RAM returns the old word when the same
      // address is written and read in one cycle, so that case is bypassed: byp_q
      // remembers the write and out shows the written word instead. q0..q63 and the
      // read mux are then unused and removed by synthesis.
      (* ramstyle = "M9K" *) reg [simd*bw-1:0] mem [0:63];
      reg  [simd*bw-1:0] rdata_q, byp_d;
      reg  byp_q;
      wire pop = (rd == 1) && (empty == 0);
      wire [5:0] rd_n = reset ? 6'd0 : (pop ? rd_ptr[5:0] + 6'd1 : rd_ptr[5:0]);
      always @ (posedge rd_clk) begin
        if (!reset && (wr == 1)) mem[wr_ptr[5:0]] <= in;
        rdata_q <= mem[rd_n];
        byp_q   <= !reset && (wr == 1) && (wr_ptr[5:0] == rd_n);
        byp_d   <= in;
      end
      assign out = byp_q ? byp_d : rdata_q;
    end
    else if (reg_head) begin : g_reg_head
      reg  [6:0] rd_p1 = 7'b0000001;
      reg  [simd*bw-1:0] head_q;
      wire [simd*bw-1:0] slot [0:63];
      wire pop = (rd == 1) && (empty == 0);
      wire [5:0] next_head = pop ? rd_p1[5:0] : rd_ptr[5:0];
      assign slot[0]  = q0;  assign slot[1]  = q1;  assign slot[2]  = q2;  assign slot[3]  = q3;
      assign slot[4]  = q4;  assign slot[5]  = q5;  assign slot[6]  = q6;  assign slot[7]  = q7;
      assign slot[8]  = q8;  assign slot[9]  = q9;  assign slot[10] = q10; assign slot[11] = q11;
      assign slot[12] = q12; assign slot[13] = q13; assign slot[14] = q14; assign slot[15] = q15;
      assign slot[16] = q16; assign slot[17] = q17; assign slot[18] = q18; assign slot[19] = q19;
      assign slot[20] = q20; assign slot[21] = q21; assign slot[22] = q22; assign slot[23] = q23;
      assign slot[24] = q24; assign slot[25] = q25; assign slot[26] = q26; assign slot[27] = q27;
      assign slot[28] = q28; assign slot[29] = q29; assign slot[30] = q30; assign slot[31] = q31;
      assign slot[32] = q32; assign slot[33] = q33; assign slot[34] = q34; assign slot[35] = q35;
      assign slot[36] = q36; assign slot[37] = q37; assign slot[38] = q38; assign slot[39] = q39;
      assign slot[40] = q40; assign slot[41] = q41; assign slot[42] = q42; assign slot[43] = q43;
      assign slot[44] = q44; assign slot[45] = q45; assign slot[46] = q46; assign slot[47] = q47;
      assign slot[48] = q48; assign slot[49] = q49; assign slot[50] = q50; assign slot[51] = q51;
      assign slot[52] = q52; assign slot[53] = q53; assign slot[54] = q54; assign slot[55] = q55;
      assign slot[56] = q56; assign slot[57] = q57; assign slot[58] = q58; assign slot[59] = q59;
      assign slot[60] = q60; assign slot[61] = q61; assign slot[62] = q62; assign slot[63] = q63;

      always @ (posedge rd_clk) begin
        if (reset) begin
          rd_p1  <= 7'b0000001;
          head_q <= q0;
        end
        else begin
          if (pop) rd_p1 <= rd_p1 + 1;
          if ((wr == 1) && (wr_ptr[5:0] == next_head)) head_q <= in;
          else if (pop)                                 head_q <= slot[rd_p1[5:0]];
          else                                          head_q <= head_comb;
        end
      end
      assign out = head_q;
    end
    else begin : g_comb_head
      assign out = head_comb;
    end
  endgenerate




 always @ (posedge rd_clk) begin
   if (reset) begin
      rd_ptr <= 7'b0000000;
   end
   else if ((rd == 1) && (empty == 0)) begin
      rd_ptr <= rd_ptr + 1;
   end
 end


 always @ (posedge wr_clk) begin
   if (reset) begin
      wr_ptr <= 7'b0000000;
   end
   else begin 
      if ((wr == 1) && (full == 0)) begin
        wr_ptr <= wr_ptr + 1;
      end

      if (wr == 1) begin
        case (wr_ptr[5:0])
         6'b000000   :    q0  <= in ;
         6'b000001   :    q1  <= in ;
         6'b000010   :    q2  <= in ;
         6'b000011   :    q3  <= in ;
         6'b000100   :    q4  <= in ;
         6'b000101   :    q5  <= in ;
         6'b000110   :    q6  <= in ;
         6'b000111   :    q7  <= in ;
         6'b001000   :    q8  <= in ;
         6'b001001   :    q9  <= in ;
         6'b001010   :    q10 <= in ;
         6'b001011   :    q11 <= in ;
         6'b001100   :    q12 <= in ;
         6'b001101   :    q13 <= in ;
         6'b001110   :    q14 <= in ;
         6'b001111   :    q15 <= in ;

         6'b010000   :    q16  <= in ;
         6'b010001   :    q17  <= in ;
         6'b010010   :    q18  <= in ;
         6'b010011   :    q19  <= in ;
         6'b010100   :    q20  <= in ;
         6'b010101   :    q21  <= in ;
         6'b010110   :    q22  <= in ;
         6'b010111   :    q23  <= in ;
         6'b011000   :    q24  <= in ;
         6'b011001   :    q25  <= in ;
         6'b011010   :    q26 <= in ;
         6'b011011   :    q27 <= in ;
         6'b011100   :    q28 <= in ;
         6'b011101   :    q29 <= in ;
         6'b011110   :    q30 <= in ;
         6'b011111   :    q31 <= in ;

         6'b100000   :    q32  <= in ;
         6'b100001   :    q33  <= in ;
         6'b100010   :    q34  <= in ;
         6'b100011   :    q35  <= in ;
         6'b100100   :    q36  <= in ;
         6'b100101   :    q37  <= in ;
         6'b100110   :    q38  <= in ;
         6'b100111   :    q39  <= in ;
         6'b101000   :    q40  <= in ;
         6'b101001   :    q41  <= in ;
         6'b101010   :    q42 <= in ;
         6'b101011   :    q43 <= in ;
         6'b101100   :    q44 <= in ;
         6'b101101   :    q45 <= in ;
         6'b101110   :    q46 <= in ;
         6'b101111   :    q47 <= in ;

         6'b110000   :    q48  <= in ;
         6'b110001   :    q49  <= in ;
         6'b110010   :    q50  <= in ;
         6'b110011   :    q51  <= in ;
         6'b110100   :    q52  <= in ;
         6'b110101   :    q53  <= in ;
         6'b110110   :    q54  <= in ;
         6'b110111   :    q55  <= in ;
         6'b111000   :    q56  <= in ;
         6'b111001   :    q57  <= in ;
         6'b111010   :    q58 <= in ;
         6'b111011   :    q59 <= in ;
         6'b111100   :    q60 <= in ;
         6'b111101   :    q61 <= in ;
         6'b111110   :    q62 <= in ;
         6'b111111   :    q63 <= in ;

        endcase
      end
   end

 end


endmodule
