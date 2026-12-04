/* welsi_hw.h : the WELSI PCIe device as software sees it.
 *
 * Register map (BAR0), command entries and result entries. This file is the
 * contract between the device RTL (pcie/rtl), the device model (pcie/sim), the
 * vfio-user server (pcie/server), the Linux driver (pcie/driver) and the Python
 * runtime (pcie/python). The prose version is pcie/docs/device.md; if the two
 * disagree, fix both in one commit.
 *
 * Usable from kernel and user space. All multi-byte values are little endian.
 */
#ifndef WELSI_HW_H
#define WELSI_HW_H

/* __u8 / __u32 / __u64, in the kernel and in user space (never typedef them here:
 * on aarch64 the kernel's __u64 is unsigned long long, uint64_t is unsigned long) */
#include <linux/types.h>

/* ---- PCI identity ------------------------------------------------------- */
#define WELSI_PCI_VENDOR_ID   0x1234      /* QEMU's unofficial vendor id */
#define WELSI_PCI_DEVICE_ID   0x0284
#define WELSI_PCI_CLASS       0x120000    /* processing accelerator */
#define WELSI_PCI_REVISION    0x01
#define WELSI_BAR0_SIZE       0x1000      /* 4 KiB of 32-bit registers, memory BAR */
#define WELSI_IRQ_VECTORS     1           /* MSI-X (or MSI) vector 0 */
#define WELSI_MSIX_BAR        2           /* 4 KiB BAR with only the MSI-X table and PBA */

/* ---- BAR0 registers (32 bits each, offsets in bytes) --------------------- */
#define WELSI_REG_ID          0x000  /* RO  WELSI_ID_VALUE */
#define WELSI_REG_VERSION     0x004  /* RO  WELSI_VERSION_VALUE */
#define WELSI_REG_CAPS        0x008  /* RO  [7:0] rows, [15:8] cols, [23:16] psum_bw, [31:24] act bw */
#define WELSI_REG_CTRL        0x00C  /* RW  WELSI_CTRL_* */
#define WELSI_REG_STATUS      0x010  /* RO  WELSI_STATUS_* */
#define WELSI_REG_ERR         0x014  /* RW1C WELSI_ERR_*, sticky */
#define WELSI_REG_IRQ_STATUS  0x018  /* RW1C WELSI_IRQ_* */
#define WELSI_REG_PROG_ADDR_LO 0x020 /* RW  bus address of the command entries */
#define WELSI_REG_PROG_ADDR_HI 0x024
#define WELSI_REG_PROG_LEN    0x028  /* RW  number of command entries in the job */
#define WELSI_REG_RES_ADDR_LO 0x030  /* RW  bus address of the result buffer */
#define WELSI_REG_RES_ADDR_HI 0x034
#define WELSI_REG_RES_CAP     0x038  /* RW  result buffer capacity, in entries */
#define WELSI_REG_RES_COUNT   0x03C  /* RO  result entries written by the current / last job */
#define WELSI_REG_CMD_DONE    0x040  /* RO  command entries executed by the current / last job */
#define WELSI_REG_CYCLES_LO   0x048  /* RO  core clock cycles since power-on / SOFT_RESET */
#define WELSI_REG_CYCLES_HI   0x04C  /* RO  latched when CYCLES_LO is read */
#define WELSI_REG_CLK_HZ      0x050  /* RO  frequency of the bus / core clock in Hz (v1.1) */
#define WELSI_REG_JOB_CLOCKS_LO 0x058 /* RO  bus clocks the current / last job has been BUSY,
                                       *     START to DONE (v1.1). JOB_CLOCKS - CMD_DONE is the
                                       *     time the core clock was gated: waiting for commands
                                       *     from the link, or for results to drain */
#define WELSI_REG_JOB_CLOCKS_HI 0x05C /* RO  latched when JOB_CLOCKS_LO is read */

#define WELSI_ID_VALUE        0x57454C53u /* "WELS" */
#define WELSI_VERSION_VALUE   0x00010001u /* 1.1: CLK_HZ, JOB_CLOCKS */
#define WELSI_CLK_HZ_DEFAULT  74000000u   /* corelet Fmax on the course FPGA (hardware/fpga) */

#define WELSI_CTRL_START      (1u << 0)   /* W1, self-clearing: start a job (ignored while BUSY) */
#define WELSI_CTRL_SOFT_RESET (1u << 2)   /* W1, self-clearing: abort the job, clear ERR, IRQ_STATUS,
                                           * CYCLES and the job counters; the address / length
                                           * registers and IRQ_EN are kept. The core is NOT clocked or
                                           * reset (programs start with their own RESET entries) and
                                           * the SRAM contents are kept. */
#define WELSI_CTRL_IRQ_EN     (1u << 8)   /* RW: raise the interrupt while IRQ_STATUS != 0 */

#define WELSI_STATUS_BUSY     (1u << 0)   /* a job is running */
#define WELSI_STATUS_DONE     (1u << 1)   /* the last job finished (cleared by START) */
#define WELSI_STATUS_ERROR    (1u << 2)   /* ERR != 0 */
#define WELSI_STATUS_MODE_ERR (1u << 8)   /* live value of the corelet's mode_err */
#define WELSI_STATUS_OFIFO_VALID (1u << 9) /* live value of ofifo_valid */

#define WELSI_ERR_RES_OVERFLOW (1u << 0)  /* a capture found the result buffer full; the job stopped */
#define WELSI_ERR_DMA          (1u << 1)  /* a DMA read or write failed; the job stopped */
#define WELSI_ERR_BAD_CMD      (1u << 2)  /* a command entry had a reserved bit set; the job stopped */
#define WELSI_ERR_MODE         (1u << 3)  /* mode_err was seen (informational, the job continues) */

#define WELSI_IRQ_DONE        (1u << 0)   /* set when a job ends, with or without error */

/* ---- Command entry: one per core clock ----------------------------------- */
struct welsi_cmd {
	__u64 w0;      /* WELSI_CMD_* */
	__u32 d_xmem;  /* the 32-bit load bus for this cycle */
	__u32 tag;     /* copied into every result entry this command produces */
};
#define WELSI_CMD_BYTES       16

#define WELSI_CMD_INST_BITS   43                         /* core_defs.vh INST_EXT_BW */
#define WELSI_CMD_INST_MASK   ((1ull << 43) - 1)         /* w0[42:0] = the control word */
#define WELSI_CMD_RESET       (1ull << 48)  /* drive the core's reset during this cycle */
#define WELSI_CMD_CAP_SFP     (1ull << 49)  /* capture sfp_out during this cycle */
#define WELSI_CMD_CAP_XD      (1ull << 50)  /* capture xmem_d during this cycle (SFU code_out when x_src = 1) */
#define WELSI_CMD_CAP_XQ      (1ull << 51)  /* capture xmem_q after this cycle's clock edge (this entry is the read) */
#define WELSI_CMD_CAP_PQ      (1ull << 52)  /* capture pmem_q after this cycle's clock edge (this entry is the read) */
#define WELSI_CMD_CAP_STAT    (1ull << 53)  /* capture {ofifo_valid, mode_err} during this cycle */
#define WELSI_CMD_CAP_MASK    (0x1full << 49)
#define WELSI_CMD_RSVD_MASK   (~(WELSI_CMD_INST_MASK | WELSI_CMD_RESET | WELSI_CMD_CAP_MASK))
                                            /* must be 0, else ERR_BAD_CMD */

/* ---- Result entry: one per capture ---------------------------------------- */
struct welsi_res {
	__u8  kind;      /* WELSI_RES_* */
	__u8  rsvd[3];   /* 0 */
	__u32 tag;       /* tag of the command that asked for the capture */
	__u8  data[24];  /* 192 bits, little endian, lane 0 in the low bits; zero-extended */
};
#define WELSI_RES_BYTES       32

#define WELSI_RES_SFP         1   /* sfp_out: cols lanes of psum_bw bits */
#define WELSI_RES_XD          2   /* xmem_d: 32 bits */
#define WELSI_RES_XQ          3   /* xmem_q: 32 bits */
#define WELSI_RES_PQ          4   /* pmem_q: cols lanes of psum_bw bits */
#define WELSI_RES_STAT        5   /* bit 0 mode_err, bit 1 ofifo_valid */

#endif /* WELSI_HW_H */
