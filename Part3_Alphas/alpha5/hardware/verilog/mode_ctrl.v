// mode_ctrl.v : dataflow mode register with a safe-switch guard.     OWNER: Part C
//
// The testbench is the controller, so the compiler is responsible for requesting a
// mode change only between output tiles. This block is the hardware backstop: it
// stops a badly scheduled program from corrupting live state silently.
//
// Contract
//   mode_req : the mode bit of the current control word.
//   busy     : 1 while a switch would be unsafe. corelet builds it from the FIFO
//              empty flags, the array in-flight counter, an open OS tile, a pending
//              SFU update and the current word's load/execute/drain/acc bits
//              (docs/interfaces.md 13.4).
//   mode     : the mode the datapath uses. It follows mode_req only when busy = 0.
//              Reset value is WS, so a 34-bit template program never leaves WS.
//   mode_err : sticky. Set when mode_req differs from mode while busy = 1. The
//              mode is then kept, so the array never clears live state.
//              Cleared by reset. Testbenches must check it.
//
// Switching does not clear PE state here: the array clears its own registers when
// it sees mode change (PR #1).

module mode_ctrl (clk, reset, mode_req, busy, mode, mode_err);

  input  clk;
  input  reset;
  input  mode_req;
  input  busy;
  output mode;
  output mode_err;

  reg mode_q;
  reg err_q;

  always @(posedge clk) begin
    if (reset) begin
      mode_q <= 1'b0;
      err_q  <= 1'b0;
    end else if (mode_req != mode_q) begin
      if (busy) err_q  <= 1'b1;
      else      mode_q <= mode_req;
    end
  end

  assign mode     = mode_q;
  assign mode_err = err_q;

endmodule
