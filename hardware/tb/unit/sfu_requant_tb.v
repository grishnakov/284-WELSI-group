// sfu_requant_tb.v : unit test for one requantization lane.          OWNER: Part B
// Plays tb/unit/sfu_requant_vectors.txt, written by software/qvgg/requant.py
// (requant_code, the bit-exact reference): one "acc mult bias shift expected" line
// per case, decimal. The file covers exact ties both ways, negative products and
// biases, both clamps, extreme operands, shift 0 and every shift the model uses.
//
// The vectors are sized for a 24-bit accumulator, with the extremes repeated at 16 bits.
// A vector whose operand does not fit this DUT's widths is skipped and counted, never
// truncated: a 24-bit acc driven into a 16-bit port would wrap and fail for no reason.
//
//   make unit T=sfu_requant_tb                                  (psum_bw = 24, every vector)
//   make unit T=sfu_requant_tb DEFS=-DPSUM_BW=16 (the course width)
//   vvp ... +VEC=<path>                                          (another vector file)
// Prints TB_PASS sfu_requant_tb or TB_FAIL sfu_requant_tb at the end.
`timescale 1ns/1ps

module sfu_requant_tb;

parameter bw = 4;
`ifndef PSUM_BW
`define PSUM_BW 24
`endif
parameter psum_bw = `PSUM_BW;
parameter mult_bw = 16;
parameter bias_bw = 32;
parameter shift_bw = 6;

reg  signed [psum_bw-1:0] acc = 0;
reg  signed [mult_bw-1:0] mult = 0;
reg  signed [bias_bw-1:0] bias = 0;
reg  [shift_bw-1:0] shift = 0;
wire [bw-1:0] code;

integer error = 0;
integer checks = 0;
integer skipped = 0;
integer fd, n, line_no;
integer a, m, b, s, e;
reg [8*1024-1:0] path;
reg [8*256-1:0]  line;

// True when v is representable as a signed value of the given width (width <= 32;
// a 32-bit integer always fits a 32-bit field).
function fits;
  input integer v;
  input integer width;
  begin
    if (width >= 32) fits = 1'b1;
    else             fits = (v >= -(1 << (width - 1))) && (v <= (1 << (width - 1)) - 1);
  end
endfunction

sfu_requant #(.bw(bw), .psum_bw(psum_bw), .mult_bw(mult_bw),
              .bias_bw(bias_bw), .shift_bw(shift_bw)) dut (
        .acc(acc), .mult(mult), .bias(bias), .shift(shift), .code(code));

initial begin
  if (!$value$plusargs("VEC=%s", path))
    path = "../../tb/unit/sfu_requant_vectors.txt";
  fd = $fopen(path, "r");
  if (fd == 0) begin
    $display("ERROR: cannot open %0s", path);
    $display("TB_FAIL sfu_requant_tb");
    $finish;
  end

  line_no = 0;
  while (!$feof(fd)) begin
    line = 0;
    n = $fgets(line, fd);
    line_no = line_no + 1;
    if (n > 0 && $sscanf(line, "%d %d %d %d %d", a, m, b, s, e) == 5) begin
      if (!fits(a, psum_bw) || !fits(m, mult_bw) || !fits(b, bias_bw) ||
          s < 0 || s > (1 << shift_bw) - 1) begin
        skipped = skipped + 1;
      end
      else begin
        acc = a; mult = m; bias = b; shift = s;
        #1;
        checks = checks + 1;
        if (code !== e[bw-1:0]) begin
          error = error + 1;
          if (error <= 20)
            $display("MISMATCH line %0d: acc=%0d mult=%0d bias=%0d shift=%0d got %0d expected %0d",
                     line_no, a, m, b, s, code, e);
        end
      end
    end
  end
  $fclose(fd);

  $display("sfu_requant_tb: psum_bw=%0d, %0d vectors checked, %0d skipped (an operand wider than this DUT), %0d errors",
           psum_bw, checks, skipped, error);
  if (error == 0 && checks > 0) $display("TB_PASS sfu_requant_tb");
  else                          $display("TB_FAIL sfu_requant_tb");
  $finish;
end

endmodule
