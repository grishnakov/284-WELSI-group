// sfu.v : special function unit.                                     OWNER: Part B
// New module (the course gives no template). 8 lanes, one per output channel.
// All six operations are implemented. Latency from the last accumulate:
//   ACC_RELU, ACC_RAW, ACC_SHL4, MAXPOOL : valid in the first cycle after it.
//   REQUANT_MAXPOOL : valid in the third cycle after it (see below).
//   REQUANT : valid in the second cycle after it. Each lane registers mult*acc + bias
//             before the shift, round and clamp, so the 24 x 16 multiply sits in a
//             clocked path instead of in front of the SRAM write data. In the first
//             cycle code_out still shows the code of the previous sum.
// Reset clears the sums, the max-pool state and the running max of REQUANT_MAXPOOL,
// but not the REQUANT constants.
//
// Accumulators wrap in two's complement rather than saturate, so a final total
// that fits psum_bw is exact even if a partial total overflowed along the way.
//
// Baseline contract (sfu_op = SFU_OP_ACC_RELU, what the course testbench drives)
//   The testbench reads one psum SRAM word per cycle and raises `acc` one cycle
//   later, so p_q is valid in every cycle where acc = 1.
//     acc = 1 : each lane adds its signed psum_bw slice of p_q to its accumulator.
//     acc = 0 : the accumulator holds; sfp_out shows ReLU(accumulator).
//   The testbench drives 9 accumulate cycles, then samples sfp_out at the very next
//   clock edge, before that edge's register updates land. So sfp_out must be
//   correct in the first cycle after the last accumulate: apply ReLU
//   combinationally on the accumulator (or inside the accumulate cycle), not in an
//   extra registered cycle. The testbench then pulses reset, which must clear the
//   accumulators. Check against the "Accumulation" loop at the end of tb/core_tb.v.
//
// [ext] operations (sfu_op from the extension control word)
//   SFU_OP_ACC_RAW  : as above without ReLU. Used for the classifier logits.
//   SFU_OP_REQUANT  : after accumulation, each lane outputs the next layer's 4-bit
//                     code = clamp(round_half_even((M_c * acc + B_c) >> S), 0, 15).
//                     One formula covers the scale change, batch norm, ReLU and
//                     quantization. M_c, B_c, S come from sfu_params.
//   SFU_OP_MAXPOOL  : while acc = 1 each lane keeps the running maximum of its
//                     unsigned 4-bit slice of x_q (activation codes read from xmem).
//                     Pooling the codes equals pooling before quantization because
//                     the quantizer is monotonic. VGG pools are 2x2, stride 2, no
//                     padding, so a window is four words.
//   SFU_OP_REQUANT_MAXPOOL : requantize + 2x2 max-pool in one window. The op is set per
//                     read (the window mixes it with REQUANT): an accumulate under
//                     REQUANT adds to the sum as usual; an accumulate under
//                     REQUANT_MAXPOOL starts the next pixel: best = max(best, sum) and
//                     sum = this word; a cycle under REQUANT_MAXPOOL without acc folds
//                     the last pixel (best = max(best, sum)). While the op is
//                     REQUANT_MAXPOOL the requantizer reads best instead of sum, so the
//                     code is REQUANT(max over the pixels' sums), valid in the third
//                     cycle after the last accumulate (fold, multiply-add register,
//                     round). It equals the max of the pixels' codes when M_c >= 0
//                     (the code is then non-decreasing in the sum); the compiler checks
//                     that. best is signed and starts at the most negative value.
//   code_out carries the 4-bit result of REQUANT, REQUANT_MAXPOOL or MAXPOOL. corelet writes it to
//   xmem when the control word selects x_src = 1, which is how layers chain
//   without leaving the core. In those two ops sfp_out carries the same codes zero
//   extended in each lane, so the host or another core can read them.
//
//   param_wr = 1 : shift param_d (the D_xmem bus word) into sfu_params.
//
// Width note: psum_bw = 16 is enough for the squeezed layer (max 8640). Full VGG
// layers need 21 signed bits, so full-model runs build the core with psum_bw = 24.

`include "core_defs.vh"

module sfu (clk, reset, acc, sfu_op, p_q, x_q, param_wr, param_d, sfp_out, code_out);

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;
  parameter mult_bw = 16;
  parameter bias_bw = 32;
  parameter shift_bw = 6;

  input  clk;
  input  reset;
  input  acc;
  input  [2:0] sfu_op;
  input  [psum_bw*col-1:0] p_q;      // psum SRAM read data
  input  [bw*col-1:0] x_q;           // activation SRAM read data (max-pool source)
  input  param_wr;
  input  [bw*col-1:0] param_d;       // D_xmem bus, for loading per-channel constants
  output [psum_bw*col-1:0] sfp_out;
  output [bw*col-1:0] code_out;

  wire [mult_bw*col-1:0] mult;
  wire [bias_bw*col-1:0] bias;
  wire [shift_bw-1:0]    shift;

  sfu_params #(.bw(bw), .col(col), .mult_bw(mult_bw), .bias_bw(bias_bw),
               .shift_bw(shift_bw)) sfu_params_instance (
        .clk(clk), .reset(reset), .wr(param_wr), .d(param_d),
        .mult(mult), .bias(bias), .shift(shift));

  localparam RQ_PW = psum_bw + mult_bw;
  localparam RQ_W  = ((RQ_PW > bias_bw) ? RQ_PW : bias_bw) + 1;

  wire op_raw     = (sfu_op == `SFU_OP_ACC_RAW) | (sfu_op == `SFU_OP_ACC_SHL4);
  wire op_shl4    = (sfu_op == `SFU_OP_ACC_SHL4);
  wire op_requant = (sfu_op == `SFU_OP_REQUANT);
  wire op_maxpool = (sfu_op == `SFU_OP_MAXPOOL);
  wire op_rqmax   = (sfu_op == `SFU_OP_REQUANT_MAXPOOL);
  wire op_code    = op_requant | op_rqmax;      // outputs the requantized code
  wire acc_en     = acc & ~op_maxpool;  // MAXPOOL never touches the sums
  wire pool_en    = acc &  op_maxpool;

  genvar i;
  generate
    for (i=0; i<col; i=i+1) begin : lane
      reg  [psum_bw-1:0] sum;
      reg  signed [psum_bw-1:0] best;  // REQUANT_MAXPOOL: max of the folded pixel sums
      reg  [bw-1:0]      max_code;
      wire [psum_bw-1:0] in_lane = p_q[psum_bw*i +: psum_bw];
      wire [psum_bw-1:0] addend  = op_shl4 ? {in_lane[psum_bw-5:0], 4'b0000} : in_lane;
      wire [bw-1:0]      x_lane  = x_q[bw*i +: bw];
      wire negative = sum[psum_bw-1];
      wire [bw-1:0] rq_code;
      wire signed [RQ_W-1:0] rq_v;
      reg  signed [RQ_W-1:0] rq_v_q;   // pipeline register: REQUANT latency 2

      // One requantizer per lane, split by a register after the multiply-add.
      sfu_requant_mac #(.psum_bw(psum_bw), .mult_bw(mult_bw), .bias_bw(bias_bw)) requant_mac (
            .acc(op_rqmax ? best : sum), .mult(mult[mult_bw*i +: mult_bw]),
            .bias(bias[bias_bw*i +: bias_bw]), .v(rq_v));

      always @(posedge clk) rq_v_q <= rq_v;

      sfu_requant_round #(.bw(bw), .W(RQ_W), .shift_bw(shift_bw)) requant_round (
            .v(rq_v_q), .shift(shift), .code(rq_code));

      always @(posedge clk) begin
        if (reset)       sum <= {psum_bw{1'b0}};
        else if (acc_en) sum <= (op_rqmax ? {psum_bw{1'b0}} : sum) + addend;
      end

      always @(posedge clk) begin
        if (reset)                                    best <= {1'b1, {(psum_bw-1){1'b0}}};
        else if (op_rqmax && $signed(sum) > best)     best <= sum;
      end

      always @(posedge clk) begin
        if (reset)                             max_code <= {bw{1'b0}};
        else if (pool_en && x_lane > max_code) max_code <= x_lane;
      end

      // Combinational, so the result is valid in the first cycle after the last acc.
      assign sfp_out[psum_bw*i +: psum_bw] =
             op_maxpool         ? {{(psum_bw-bw){1'b0}}, max_code} :
             op_code            ? {{(psum_bw-bw){1'b0}}, rq_code} :
             op_raw             ? sum :
             negative           ? {psum_bw{1'b0}} : sum;

      assign code_out[bw*i +: bw] = op_maxpool ? max_code :
                                    op_code    ? rq_code  : {bw{1'b0}};
    end
  endgenerate

endmodule
