// welsi_regs.vh : BAR0 register map and entry layouts for the device RTL.
//
// Verilog copy of pcie/include/welsi_hw.h (the contract). If the two disagree, the
// header wins and this file is wrong. Offsets are word indices (byte offset / 4),
// because the register bus decodes csr_addr[11:2].

`ifndef WELSI_REGS_VH
`define WELSI_REGS_VH

// ---------------------------------------------------------------- registers
`define WREG_ID           10'h000   // 0x000 RO
`define WREG_VERSION      10'h001   // 0x004 RO
`define WREG_CAPS         10'h002   // 0x008 RO
`define WREG_CTRL         10'h003   // 0x00C RW
`define WREG_STATUS       10'h004   // 0x010 RO
`define WREG_ERR          10'h005   // 0x014 RW1C
`define WREG_IRQ_STATUS   10'h006   // 0x018 RW1C
`define WREG_PROG_ADDR_LO 10'h008   // 0x020 RW
`define WREG_PROG_ADDR_HI 10'h009   // 0x024 RW
`define WREG_PROG_LEN     10'h00A   // 0x028 RW
`define WREG_RES_ADDR_LO  10'h00C   // 0x030 RW
`define WREG_RES_ADDR_HI  10'h00D   // 0x034 RW
`define WREG_RES_CAP      10'h00E   // 0x038 RW
`define WREG_RES_COUNT    10'h00F   // 0x03C RO
`define WREG_CMD_DONE     10'h010   // 0x040 RO
`define WREG_CYCLES_LO    10'h012   // 0x048 RO
`define WREG_CYCLES_HI    10'h013   // 0x04C RO, latched when CYCLES_LO is read
`define WREG_CLK_HZ       10'h014   // 0x050 RO, the clk_hz strap (v1.1)
`define WREG_JOB_CLOCKS_LO 10'h016  // 0x058 RO, bus clocks BUSY in the current / last job (v1.1)
`define WREG_JOB_CLOCKS_HI 10'h017  // 0x05C RO, latched when JOB_CLOCKS_LO is read

`define WELSI_ID_VALUE      32'h57454C53   // "WELS"
`define WELSI_VERSION_VALUE 32'h00010001   // 1.1: CLK_HZ, JOB_CLOCKS

// CTRL
`define WCTRL_START       0
`define WCTRL_SOFT_RESET  2
`define WCTRL_IRQ_EN      8
// STATUS
`define WSTAT_BUSY        0
`define WSTAT_DONE        1
`define WSTAT_ERROR       2
`define WSTAT_MODE_ERR    8
`define WSTAT_OFIFO_VALID 9
// ERR
`define WERR_RES_OVERFLOW 0
`define WERR_DMA          1
`define WERR_BAD_CMD      2
`define WERR_MODE         3

// ------------------------------------------------- command entry (128 bits)
// Little-endian struct welsi_cmd { u64 w0; u32 d_xmem; u32 tag; } as one beat.
`define WCMD_W0           63:0
`define WCMD_D            95:64
`define WCMD_TAG          127:96
// w0 fields
`define WCMD_RESET        48
`define WCMD_CAP          53:49      // SFP, XD, XQ, PQ, STAT (bit 49 upward)
`define WCMD_RSVD_MASK    64'hFFC0_F800_0000_0000   // ~(inst[42:0] | RESET | CAP)

// cap bit index inside WCMD_CAP, also the result order within one command
`define WCAP_SFP          0
`define WCAP_XD           1
`define WCAP_XQ           2
`define WCAP_PQ           3
`define WCAP_STAT         4

// -------------------------------------------------- result entry (256 bits)
// struct welsi_res { u8 kind; u8 rsvd[3]; u32 tag; u8 data[24]; }
`define WRES_KIND         7:0
`define WRES_TAG          63:32
`define WRES_DATA         255:64
`define WRES_SFP          8'd1
`define WRES_XD           8'd2
`define WRES_XQ           8'd3
`define WRES_PQ           8'd4
`define WRES_STAT         8'd5

`endif
