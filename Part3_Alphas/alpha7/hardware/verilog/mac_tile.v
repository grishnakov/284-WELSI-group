// Created by prof. Mingu Kang @VVIP Lab in UCSD ECE department
// Please do not spread this code without permission
// mac_tile.v : one processing element (PE).                         OWNER: Part A
// Port list = course template (course_templates/mac_tile.v) + [ext] ports.
//
// Template contract (weight stationary, mode = 0)
//   inst_w[0] load    : kernel loading. Weights shift west -> east through in_w/out_e.
//                       The tile keeps the first load token and forwards the rest.
//   inst_w[1] execute : a_q <= in_w, c_q <= in_n, out_s = a_q * b_q + c_q.
//   out_e  = a_q   (activation moves east, one cycle per tile)
//   inst_e = inst_q (instruction moves east with the data)
//
// [ext] contract (output stationary, mode = 1)
//   The tile holds its own psum_bw accumulator instead of passing the sum south.
//   On execute, multiply the incoming operands and register them for adjacent PEs.
//   The north weight arrives in the low bw bits and is forwarded south.
//   Drain shifts the accumulator south with MAC updates disabled.
//   Reset and mode transitions clear all local state.
//
// [ext] act_signed = 1 : interpret the activation as a signed code for a VGG
//   input or a video delta. Hold it stable through the last result capture.
//
// mode, drain and act_signed arrive unskewed. Change mode only when idle.
//
// [ext] fused (default 0 = the datapath above; interfaces.md 5): 1 or 2 = one datapath
//   for both modes. The multiplier always takes the registered operands a_q, weight_q,
//   so OS has no path from in_w / in_n into the multiplier. An OS execute registers its
//   operands (and its act_signed in as_q); their product is added to psum_q one cycle
//   later, gated by the execute token inst_q[1]. With P = inst_q[1] ? a_q * weight_q : 0
//   (the pending product), psum_q(fused = 0) == psum_q(fused) + P in every cycle, and a
//   drain sends psum_q + P south, so every port is cycle-identical to fused = 0 as long
//   as mode changes only while no execute token is in the PE.
//     fused = 1: the drain output selects mac_out (psum_q + product) while a product is pending.
//     fused = 2: the weight operand is gated to 0 unless WS or a product is pending, so
//                mac_out = psum_q + P is both the accumulate and the drain output.
//   `define WELSI_PE_FUSED=<1|2> (make PE_FUSED=<1|2>, or VERILOG_MACRO in Quartus)
//   flips the default here and in mac_row, mac_array and corelet.

module mac_tile (clk, out_s, in_w, out_e, in_n, inst_w, inst_e, reset,
                 mode, drain, act_signed);

parameter bw = 4;
parameter psum_bw = 16;
// [ext] weight_rearm = 1: an execute token re-arms the weight register, so the next load
// tokens (which follow every execute of the previous pass in the same row) load new
// weights without a reset. 0 (default) = the course template: only a reset (or a mode
// change) lets a PE take a new weight. interfaces.md 5.
parameter weight_rearm = 0;
// [ext] fused WS/OS datapath, see the header. 0, 1 or 2 (make PE_FUSED checks the value).
`ifdef WELSI_PE_FUSED
parameter fused = `WELSI_PE_FUSED;
`else
parameter fused = 0;
`endif

output [psum_bw-1:0] out_s;
input  [bw-1:0] in_w; // inst[1]:execute, inst[0]: kernel loading
output [bw-1:0] out_e;
input  [1:0] inst_w;
output [1:0] inst_e;
input  [psum_bw-1:0] in_n;
input  clk;
input  reset;
input  mode;        // [ext] 0 = WS, 1 = OS
input  drain;       // [ext] OS drain shift
input  act_signed;  // [ext] signed activation codes

reg [bw-1:0] a_q, weight_q;
reg [psum_bw-1:0] psum_q;
reg [1:0] inst_q;
reg mode_q, weight_loaded;
wire [bw-1:0] mac_a;
wire [bw-1:0] mac_b;
wire mac_signed;
wire [psum_bw-1:0] mac_out;

assign out_e = a_q;
assign inst_e = inst_q;

mac #(.bw(bw), .psum_bw(psum_bw)) mac_instance (
    .a(mac_a), .b(mac_b), .c(psum_q), .out(mac_out), .act_signed(mac_signed));

generate
if (fused == 0) begin : g_split
// OS multiplies the incoming operands (the course-compatible datapath).
assign mac_a = mode ? in_w : a_q;
assign mac_b = mode ? in_n[bw-1:0] : weight_q;
assign mac_signed = act_signed;
assign out_s = mode ? (drain ? psum_q : {{(psum_bw-bw){1'b0}}, weight_q}) : mac_out;

always @(posedge clk) begin
    mode_q <= reset ? 1'b0 : mode;
    if (reset || mode_q != mode) begin
        a_q <= {bw{1'b0}};
        weight_q <= {bw{1'b0}};
        psum_q <= {psum_bw{1'b0}};
        inst_q <= 2'b00;
        weight_loaded <= 1'b0;
    end else if (mode) begin
        inst_q <= {inst_w[1] && !drain, 1'b0};
        if (drain) begin
            psum_q <= in_n;
        end else if (inst_w[1]) begin
            a_q <= in_w;
            weight_q <= in_n[bw-1:0];
            psum_q <= mac_out;
        end
    end else begin
        inst_q <= inst_w;
        if (weight_rearm != 0 && inst_w[1]) weight_loaded <= 1'b0;
        if (inst_w[0] && !weight_loaded) begin
            weight_q <= in_w;
            weight_loaded <= 1'b1;
            inst_q[0] <= 1'b0;
        end else if (|inst_w) begin
            a_q <= in_w;
        end
        if (inst_w[1]) begin
            psum_q <= in_n;
        end
    end
end

end else begin : g_fused
// Both modes multiply a_q * weight_q. In OS, inst_q[1] marks the product of last cycle's
// execute as pending; it is added to psum_q in this cycle.
reg as_q;   // act_signed of the execute whose operands sit in a_q / weight_q (OS)
wire pending = inst_q[1];
assign mac_a = a_q;
assign mac_signed = mode ? as_q : act_signed;
if (fused == 1) begin : g_outmux
    assign mac_b = weight_q;
    assign out_s = mode ? (drain ? (pending ? mac_out : psum_q) : {{(psum_bw-bw){1'b0}}, weight_q})
                        : mac_out;
end else begin : g_gate
    // OS: product only while one is pending, so mac_out = psum_q + P.
    assign mac_b = (!mode || pending) ? weight_q : {bw{1'b0}};
    assign out_s = (mode && !drain) ? {{(psum_bw-bw){1'b0}}, weight_q} : mac_out;
end

always @(posedge clk) begin
    mode_q <= reset ? 1'b0 : mode;
    if (reset || mode_q != mode) begin
        a_q <= {bw{1'b0}};
        weight_q <= {bw{1'b0}};
        psum_q <= {psum_bw{1'b0}};
        inst_q <= 2'b00;
        weight_loaded <= 1'b0;
        as_q <= 1'b0;
    end else if (mode) begin
        inst_q <= {inst_w[1] && !drain, 1'b0};
        if (drain) begin
            psum_q <= in_n;     // in_n is the complete sum of the PE above (its out_s)
        end else begin
            if (pending) psum_q <= mac_out;
            if (inst_w[1]) begin
                a_q <= in_w;
                weight_q <= in_n[bw-1:0];
                as_q <= act_signed;
            end
        end
    end else begin
        inst_q <= inst_w;
        if (weight_rearm != 0 && inst_w[1]) weight_loaded <= 1'b0;
        if (inst_w[0] && !weight_loaded) begin
            weight_q <= in_w;
            weight_loaded <= 1'b1;
            inst_q[0] <= 1'b0;
        end else if (|inst_w) begin
            a_q <= in_w;
        end
        if (inst_w[1]) begin
            psum_q <= in_n;
        end
    end
end

end
endgenerate

endmodule
