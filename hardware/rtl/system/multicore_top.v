// multicore_top.v : `ncore` identical cores on one shared transfer bus. OWNER: Part D
//
// Model
//   * Each core has its own control word, so the testbench (the controller) runs
//     both cores in lockstep from one compiled program. There is no dispatcher,
//     arbiter or event tracker: the compiler schedules every transfer statically.
//   * There is ONE transfer bus, one 32-bit word per cycle. That is the fixed total
//     memory bandwidth every 1-core vs 2-core comparison is measured under. All
//     cores see the bus on their D_xmem input and each core's own xmem write bits
//     decide whether it latches the word, so two cores may latch the same word in
//     one cycle (a free broadcast, useful for shared weights or activations).
//   * bus_sel picks the bus source:
//        0     : the external D_xmem input (host memory)
//        1 + i : core i's output codes (the low bw bits of each sfp_out lane),
//                for moving a layer's output between cores without the host.
//   * out_sel picks which core drives the single external sfp_out.
//
// bus_sel and out_sel are testbench inputs, like the control words. Only the
// corelets go on the FPGA, so the fit check for two cores is a two-corelet build
// (see fpga/README.md).

`include "core_defs.vh"

module multicore_top (clk, reset, inst, D_xmem, bus_sel, out_sel,
                      ofifo_valid, sfp_out);

  parameter bw = 4;
  parameter psum_bw = 16;
  parameter col = 8;
  parameter row = 8;
  parameter ncore = 2;
  parameter inst_bw = `INST_EXT_BW;
  parameter weight_rearm = 0;         // [ext] passed to every core (mac_tile.v)
  parameter sel_bw = 2;               // enough for bus_sel = 0 .. ncore

  input  clk;
  input  reset;
  input  [ncore*inst_bw-1:0] inst;    // core i uses inst[inst_bw*(i+1)-1:inst_bw*i]
  input  [bw*row-1:0] D_xmem;
  input  [sel_bw-1:0] bus_sel;
  input  [sel_bw-1:0] out_sel;
  output [ncore-1:0] ofifo_valid;
  output [psum_bw*col-1:0] sfp_out;

  wire [bw*row-1:0] bus;
  wire [ncore*psum_bw*col-1:0] core_sfp;
  wire [ncore*bw*col-1:0] core_codes;

  genvar i, c;
  generate
    for (i=0; i<ncore; i=i+1) begin : core_num
      core #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row), .inst_bw(inst_bw), .weight_rearm(weight_rearm))
        core_instance (
          .clk(clk), .reset(reset),
          .inst(inst[inst_bw*i +: inst_bw]),
          .D_xmem(bus),
          .ofifo_valid(ofifo_valid[i]),
          .sfp_out(core_sfp[psum_bw*col*i +: psum_bw*col]));

        for (c=0; c<col; c=c+1) begin : lane
          assign core_codes[bw*col*i + bw*c +: bw] = core_sfp[psum_bw*col*i + psum_bw*c +: bw];
        end
    end
  endgenerate

  assign bus     = (bus_sel == 0 || bus_sel > ncore) ? D_xmem : core_codes[bw*col*(bus_sel-1) +: bw*row];
  assign sfp_out = (out_sel >= ncore) ? core_sfp[psum_bw*col-1:0] : core_sfp[psum_bw*col*out_sel +: psum_bw*col];

endmodule
