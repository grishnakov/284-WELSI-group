// sim/stubs/sfu.v : SIMULATION STAND-IN for rtl/sfu/sfu.v.          REAL OWNER: Part B
// Not for synthesis and not Part B's implementation. Selected with
// `make ... STUBS=sfu` (or STUBS=all); the real file is used with STUBS=none.
//
// Assumed interface and timing (docs/interfaces.md 7 and 13.1):
//   * col lanes, each a signed psum_bw accumulator, cleared by reset
//   * while acc = 1 each lane adds its signed slice of p_q at the clock edge
//     (the pmem word addressed one cycle earlier)
//   * sfp_out is combinational from the accumulators: ReLU(sum) for ACC_RELU,
//     sum for ACC_RAW, valid in the first cycle after the last accumulate
// Swap: implement rtl/sfu/sfu.v with this behaviour, then run with STUBS=none
//   (or drop `sfu` from the STUBS list). corelet.v needs no edit.
//
// PENDING(PART-B): REQUANT, MAXPOOL and sfu_params loading are not modelled; those ops behave like ACC_RELU here
//   Assumes: make regress uses the real RTL by default; with STUBS=all the maxpool runs fail here, and chain_requant is SKIPPED
//   Swap: un-skip chain_requant and maxpool in regress/tests.txt and run with STUBS=none once rtl/sfu/sfu.v implements them
//
// PENDING(PART-B): code_out = clamp(ReLU(sum), 0, 15) per lane is a stand-in value, not the REQUANT formula
//   Assumes: the layer-chaining test only checks that xmem stores whatever code_out is (x_src mux), not the code itself
//   Swap: nothing to change in Part C; the real sfu.v supplies the real codes

`include "core_defs.vh"

module sfu (clk, reset, acc, sfu_op, p_q, x_q, param_wr, param_d, sfp_out, code_out);

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;

  input  clk;
  input  reset;
  input  acc;
  input  [2:0] sfu_op;
  input  [psum_bw*col-1:0] p_q;
  input  [bw*col-1:0] x_q;
  input  param_wr;
  input  [bw*col-1:0] param_d;
  output [psum_bw*col-1:0] sfp_out;
  output [bw*col-1:0] code_out;

  genvar i;
  generate
    for (i=0; i<col; i=i+1) begin : lane
      reg  signed [psum_bw-1:0] sum;
      wire signed [psum_bw-1:0] in_lane = p_q[psum_bw*(i+1)-1:psum_bw*i];
      wire neg = sum[psum_bw-1];

      always @(posedge clk) begin
        if (reset)    sum <= {psum_bw{1'b0}};
        else if (acc) sum <= sum + in_lane;
      end

      assign sfp_out[psum_bw*(i+1)-1:psum_bw*i] =
             (sfu_op == `SFU_OP_ACC_RAW) ? sum : (neg ? {psum_bw{1'b0}} : sum);
      assign code_out[bw*(i+1)-1:bw*i] =
             neg ? {bw{1'b0}} :
             (sum > ((1 << bw) - 1)) ? {bw{1'b1}} : sum[bw-1:0];
    end
  endgenerate

endmodule
