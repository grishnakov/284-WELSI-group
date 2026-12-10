`timescale 1ns/1ps
`include "welsi_regs.vh"

module core_tb;
  reg clk = 0;
  reg rst = 1;
  reg csr_wr = 0;
  reg [11:0] addr = 0;
  reg [31:0] wdata = 0;
  wire [31:0] rdata;
  wire irq, active, dmar_req, dmaw_req;
  wire [63:0] dmar_addr;
  wire [15:0] dmar_len;
  reg dmar_ack = 0;
  reg dmar_valid = 0;
  localparam [127:0] RESET_BEAT = 128'd1 << `WCMD_RESET;

  always #5 clk = ~clk;

  welsi_dev_top device (
    .clk(clk), .rst(rst), .clk_hz(32'd75760000),
    .csr_wr(csr_wr), .csr_rd(1'b1), .csr_addr(addr),
    .csr_wdata(wdata), .csr_rdata(rdata),
    .dmar_req(dmar_req), .dmar_addr(dmar_addr), .dmar_len(dmar_len),
    .dmar_ack(dmar_ack), .dmar_valid(dmar_valid),
    .dmar_data(RESET_BEAT), .dmar_last(dmar_valid), .dmar_err(1'b0),
    .dmaw_req(dmaw_req), .dmaw_ack(1'b0), .dmaw_err(1'b0),
    .irq(irq), .active(active)
  );

  task write_csr;
    input [9:0] word_addr;
    input [31:0] value;
    begin
      @(negedge clk);
      addr = {word_addr, 2'b00};
      wdata = value;
      csr_wr = 1;
      @(negedge clk);
      csr_wr = 0;
    end
  endtask

  initial #2000 $fatal(1, "PCIe smoke test timed out");

  initial begin
    repeat (2) @(negedge clk);
    rst = 0;
    addr = {`WREG_ID, 2'b00};
    #1;
    if (rdata !== `WELSI_ID_VALUE) $fatal(1, "Unexpected BAR0 device ID");
    addr = {`WREG_VERSION, 2'b00};
    #1;
    if (rdata !== `WELSI_VERSION_VALUE) $fatal(1, "Unexpected BAR0 version");

    // The gated core receives its synchronous reset as a DMA command.
    write_csr(`WREG_PROG_ADDR_LO, 32'h1000);
    write_csr(`WREG_PROG_LEN, 32'd1);
    write_csr(`WREG_CTRL, 32'd1);
    wait (dmar_req);
    @(negedge clk);
    if (dmar_addr !== 64'h1000 || dmar_len !== 16'd1)
      $fatal(1, "Unexpected DMA reset request");
    dmar_ack = 1;
    @(negedge clk);
    dmar_ack = 0;
    dmar_valid = 1;
    @(negedge clk);
    dmar_valid = 0;
    wait (!active);
    addr = {`WREG_CMD_DONE, 2'b00};
    #1;
    if (rdata !== 1) $fatal(1, "DMA reset command was not executed");
    // In a four-state simulator the gated core's mode was unknown before reset.
    write_csr(`WREG_ERR, 32'hf);
    write_csr(`WREG_IRQ_STATUS, 32'd1);
    write_csr(`WREG_PROG_LEN, 32'd0);

    // With no queued commands, the job completes and raises an interrupt without DMA.
    write_csr(`WREG_CTRL, (32'd1 << `WCTRL_START) | (32'd1 << `WCTRL_IRQ_EN));
    addr = {`WREG_STATUS, 2'b00};
    #1;
    if (rdata[2:0] !== 3'b010 || {irq, active, dmar_req, dmaw_req} !== 4'b1000)
      $fatal(1, "Unexpected status, interrupt or DMA after an empty job");
    write_csr(`WREG_IRQ_STATUS, 32'd1);
    if (irq !== 1'b0) $fatal(1, "Interrupt acknowledgement failed");
    $display("TB_PASS core_tb: PCIe BAR0, DMA reset, empty job and interrupt acknowledgement");
    $finish;
  end
endmodule
