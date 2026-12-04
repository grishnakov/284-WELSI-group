/* welsi_ioctl.h : user API of the Linux driver (/dev/welsi0).
 *
 * One call runs one program of any length. The driver splits it into jobs that fit
 * its DMA buffers (the core keeps its state between jobs, see pcie/docs/device.md),
 * waits for each job's interrupt and copies the results back. Calls on one device
 * are serialized by the driver.
 */
#ifndef WELSI_IOCTL_H
#define WELSI_IOCTL_H

#include <linux/ioctl.h>
#include <linux/types.h>

struct welsi_info {
	__u32 id;          /* WELSI_REG_ID */
	__u32 version;     /* WELSI_REG_VERSION */
	__u32 caps;        /* WELSI_REG_CAPS */
	__u32 irq_mode;    /* 0 polling, 1 INTx, 2 MSI, 3 MSI-X */
	__u32 clk_hz;      /* WELSI_REG_CLK_HZ */
	__u32 link_speed;  /* negotiated PCIe link speed as in LnkSta: 1 = 2.5 GT/s (Gen1) ..
	                    * 4 = 16 GT/s (Gen4), 5 = 32 GT/s; 0 = no link registers */
	__u32 link_width;  /* negotiated lanes; 0 = no link registers */
	__u32 rsvd;
};

struct welsi_run {
	__u64 prog;        /* in:  user pointer to prog_len struct welsi_cmd */
	__u64 res;         /* in:  user pointer to room for res_cap struct welsi_res */
	__u32 prog_len;    /* in:  command entries */
	__u32 res_cap;     /* in:  result entries */
	__u32 res_count;   /* out: result entries written to res */
	__u32 err;         /* out: WELSI_ERR_* accumulated over the run */
	__u64 cycles;      /* out: WELSI_REG_CYCLES after the run (cumulative, not per run) */
	__u32 cmd_done;    /* out: command entries executed */
	__u32 timeout_ms;  /* in:  per job; 0 = driver default */
	__u64 job_clocks;  /* out: WELSI_REG_JOB_CLOCKS summed over the run's jobs: the bus
	                    * clocks the device was BUSY. job_clocks / clk_hz is the device
	                    * time of the run (it excludes the host's time between jobs) */
};

#define WELSI_IOC_MAGIC  'W'
#define WELSI_IOC_INFO   _IOR(WELSI_IOC_MAGIC, 1, struct welsi_info)
#define WELSI_IOC_RUN    _IOWR(WELSI_IOC_MAGIC, 2, struct welsi_run)
#define WELSI_IOC_RESET  _IO(WELSI_IOC_MAGIC, 3)   /* CTRL.SOFT_RESET */

/* WELSI_IOC_RUN returns 0 when every job ran (check err), -ETIMEDOUT if a job did
 * not finish in time, -EIO if the device reported ERR_DMA, ERR_BAD_CMD or
 * ERR_RES_OVERFLOW (res_count, cmd_done and err are still filled in). */

#endif /* WELSI_IOCTL_H */
