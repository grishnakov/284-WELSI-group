// SPDX-License-Identifier: GPL-2.0
/*
 * welsi.c : Linux driver for the WELSI PCIe device (PCI 1234:0284).
 *
 * Contract: pcie/docs/device.md (§3 a job, §6 driver, §7 link and time), pcie/include/welsi_hw.h (registers,
 * entries), pcie/include/welsi_ioctl.h (user API).
 *
 * /dev/welsiN, one per device:
 *   WELSI_IOC_INFO   id, version, caps, interrupt mode, clock (CLK_HZ) and the negotiated PCIe
 *                    link (Link Status of the device's PCI Express capability; 0 / 0 without one)
 *   WELSI_IOC_RUN    run a program of any length: the driver copies it into a DMA-coherent
 *                    buffer one chunk at a time, cutting each chunk so that its capture
 *                    flags fit the result buffer, runs one job per chunk, sleeps on the
 *                    interrupt (or polls STATUS) and copies the results back to user space;
 *                    job_clocks is JOB_CLOCKS summed over the jobs (device.md 7)
 *   WELSI_IOC_RESET  CTRL.SOFT_RESET
 *
 * Interrupts: MSI-X, else MSI, else INTx, else polling (module parameter irq_mode forces
 * one of them). Calls on one device are serialized by a mutex.
 */
#include <linux/bitops.h>
#include <linux/completion.h>
#include <linux/delay.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/idr.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/kref.h>
#include <linux/miscdevice.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/sched/signal.h>
#include <linux/slab.h>
#include <linux/uaccess.h>

#include "welsi_hw.h"
#include "welsi_ioctl.h"

#define DRV_NAME "welsi"

#ifndef PCI_IRQ_INTX
#define PCI_IRQ_INTX PCI_IRQ_LEGACY
#endif

enum { WELSI_IRQ_POLL = 0, WELSI_IRQ_INTX = 1, WELSI_IRQ_MSI = 2, WELSI_IRQ_MSIX = 3 };
static const char *const irq_mode_names[] = { "polling", "INTx", "MSI", "MSI-X" };

static unsigned int chunk_entries = 16384;
module_param(chunk_entries, uint, 0444);
MODULE_PARM_DESC(chunk_entries, "command entries per job / DMA buffer (default 16384 = 256 KiB)");

static unsigned int res_entries = 8192;
module_param(res_entries, uint, 0444);
MODULE_PARM_DESC(res_entries, "result entries per job / DMA buffer (default 8192 = 256 KiB, min 5)");

static unsigned int timeout_ms = 10000;
module_param(timeout_ms, uint, 0644);
MODULE_PARM_DESC(timeout_ms, "default per-job timeout in ms when welsi_run.timeout_ms is 0");

static char *irq_mode = "auto";
module_param(irq_mode, charp, 0444);
MODULE_PARM_DESC(irq_mode, "auto (MSI-X, MSI, INTx, polling), msix, msi, intx or poll");

static DEFINE_IDA(welsi_ida);

struct welsi {
	struct pci_dev *pdev;
	void __iomem *regs;
	struct miscdevice misc;
	char name[16];
	int id;
	struct kref ref;
	struct mutex lock;      /* serializes ioctls and protects dead */
	bool dead;
	struct completion done;
	int mode;               /* WELSI_IRQ_* */
	int irq;                /* Linux irq number, or -1 */
	struct welsi_cmd *prog; /* DMA-coherent command buffer */
	dma_addr_t prog_dma;
	u32 prog_n;
	struct welsi_res *res;  /* DMA-coherent result buffer */
	dma_addr_t res_dma;
	u32 res_n;
	u64 jobs, irqs, missed_irqs;
};

static inline u32 rd(struct welsi *w, u32 off)
{
	return ioread32(w->regs + off);
}

static inline void wr(struct welsi *w, u32 off, u32 val)
{
	iowrite32(val, w->regs + off);
}

static void welsi_free(struct kref *ref)
{
	struct welsi *w = container_of(ref, struct welsi, ref);

	ida_free(&welsi_ida, w->id);
	kfree(w);
}

static irqreturn_t welsi_isr(int irq, void *data)
{
	struct welsi *w = data;
	u32 st = rd(w, WELSI_REG_IRQ_STATUS);

	if (!st || st == ~0u)
		return IRQ_NONE;
	wr(w, WELSI_REG_IRQ_STATUS, st);   /* RW1C: drops the line */
	w->irqs++;
	complete(&w->done);
	return IRQ_HANDLED;
}

static void welsi_soft_reset(struct welsi *w)
{
	wr(w, WELSI_REG_CTRL, WELSI_CTRL_SOFT_RESET);
	wr(w, WELSI_REG_IRQ_STATUS, ~0u);
}

static u64 welsi_cycles(struct welsi *w)
{
	u32 lo = rd(w, WELSI_REG_CYCLES_LO);   /* latches HI */
	u32 hi = rd(w, WELSI_REG_CYCLES_HI);

	return ((u64)hi << 32) | lo;
}

static u64 welsi_job_clocks(struct welsi *w)
{
	u32 lo = rd(w, WELSI_REG_JOB_CLOCKS_LO);   /* latches HI */
	u32 hi = rd(w, WELSI_REG_JOB_CLOCKS_HI);

	return ((u64)hi << 32) | lo;
}

/* Negotiated link from the PCI Express capability's Link Status: speed as encoded there
 * (1 = 2.5 GT/s .. 5 = 32 GT/s) and lanes. 0 / 0 when the function has no link registers
 * (conventional PCI, or a Root Complex Integrated Endpoint). */
static void welsi_link(struct pci_dev *pdev, u32 *speed, u32 *width)
{
	u16 lnksta = 0;

	*speed = 0;
	*width = 0;
	if (!pci_is_pcie(pdev) || pcie_capability_read_word(pdev, PCI_EXP_LNKSTA, &lnksta))
		return;
	*speed = lnksta & PCI_EXP_LNKSTA_CLS;
	*width = (lnksta & PCI_EXP_LNKSTA_NLW) >> PCI_EXP_LNKSTA_NLW_SHIFT;
}

static const char *const link_gts[] = { "?", "2.5", "5", "8", "16", "32", "64" };

/* Runs one job of n entries already in w->prog with result capacity cap.
 * Returns 0 if the job ended (check *err), -ETIMEDOUT or -EINTR otherwise. */
static int welsi_job(struct welsi *w, u32 n, u32 cap, unsigned int tmo_ms,
		     u32 *count, u32 *done, u32 *err, u64 *jclk)
{
	unsigned long deadline;
	u32 st;

	reinit_completion(&w->done);
	wr(w, WELSI_REG_ERR, ~0u);
	wr(w, WELSI_REG_IRQ_STATUS, ~0u);
	wr(w, WELSI_REG_PROG_ADDR_LO, lower_32_bits(w->prog_dma));
	wr(w, WELSI_REG_PROG_ADDR_HI, upper_32_bits(w->prog_dma));
	wr(w, WELSI_REG_PROG_LEN, n);
	wr(w, WELSI_REG_RES_ADDR_LO, lower_32_bits(w->res_dma));
	wr(w, WELSI_REG_RES_ADDR_HI, upper_32_bits(w->res_dma));
	wr(w, WELSI_REG_RES_CAP, cap);
	/* iowrite32 orders the coherent buffer writes before the doorbell */
	wr(w, WELSI_REG_CTRL, WELSI_CTRL_START | (w->mode != WELSI_IRQ_POLL ? WELSI_CTRL_IRQ_EN : 0));
	w->jobs++;

	if (w->mode != WELSI_IRQ_POLL) {
		long t = wait_for_completion_killable_timeout(&w->done, msecs_to_jiffies(tmo_ms));

		if (t < 0) {
			welsi_soft_reset(w);
			return -EINTR;
		}
		st = rd(w, WELSI_REG_STATUS);
		if (t == 0) {
			if (!(st & WELSI_STATUS_DONE) || (st & WELSI_STATUS_BUSY)) {
				dev_warn(&w->pdev->dev, "job timed out after %u ms (STATUS 0x%x)\n",
					 tmo_ms, st);
				welsi_soft_reset(w);
				return -ETIMEDOUT;
			}
			w->missed_irqs++;
			dev_warn_ratelimited(&w->pdev->dev, "job done but no interrupt\n");
		}
	} else {
		unsigned int spins = 0;

		deadline = jiffies + msecs_to_jiffies(tmo_ms);
		for (;;) {
			st = rd(w, WELSI_REG_STATUS);
			if ((st & WELSI_STATUS_DONE) && !(st & WELSI_STATUS_BUSY))
				break;
			if (time_after(jiffies, deadline)) {
				dev_warn(&w->pdev->dev, "job timed out after %u ms (STATUS 0x%x)\n",
					 tmo_ms, st);
				welsi_soft_reset(w);
				return -ETIMEDOUT;
			}
			if (fatal_signal_pending(current)) {
				welsi_soft_reset(w);
				return -EINTR;
			}
			if (++spins > 20)
				usleep_range(50, 200);
			else
				cpu_relax();
		}
		wr(w, WELSI_REG_IRQ_STATUS, ~0u);
	}
	dma_rmb();   /* results are complete once DONE is seen */
	*count = rd(w, WELSI_REG_RES_COUNT);
	*done = rd(w, WELSI_REG_CMD_DONE);
	*err = rd(w, WELSI_REG_ERR);
	*jclk = welsi_job_clocks(w);
	return 0;
}

#define WELSI_ERR_FATAL (WELSI_ERR_RES_OVERFLOW | WELSI_ERR_DMA | WELSI_ERR_BAD_CMD)

static long welsi_ioc_run(struct welsi *w, struct welsi_run __user *uarg)
{
	struct welsi_run r;
	const u8 __user *uprog;
	u8 __user *ures;
	u32 off = 0, total_res = 0, total_cmd = 0, err = 0;
	u64 total_jclk = 0;
	unsigned int tmo;
	long ret = 0;

	if (copy_from_user(&r, uarg, sizeof(r)))
		return -EFAULT;
	uprog = u64_to_user_ptr(r.prog);
	ures = u64_to_user_ptr(r.res);
	tmo = r.timeout_ms ? r.timeout_ms : READ_ONCE(timeout_ms);

	while (off < r.prog_len) {
		u32 n = min(r.prog_len - off, w->prog_n);
		u32 caps = 0, i, room, cap, count, done, e;
		u64 jclk;

		if (copy_from_user(w->prog, uprog + (size_t)off * WELSI_CMD_BYTES,
				   (size_t)n * WELSI_CMD_BYTES)) {
			ret = -EFAULT;
			break;
		}
		/* cut the chunk so its captures fit the result buffer */
		for (i = 0; i < n; i++) {
			u32 c = hweight64(le64_to_cpu(w->prog[i].w0) & WELSI_CMD_CAP_MASK);

			if (caps + c > w->res_n)
				break;
			caps += c;
		}
		n = i;
		/* the user's room bounds RES_CAP: a short buffer ends in ERR_RES_OVERFLOW */
		room = r.res_cap - total_res;
		cap = min(room, w->res_n);

		ret = welsi_job(w, n, cap, tmo, &count, &done, &e, &jclk);
		if (ret)
			break;
		total_jclk += jclk;
		if (count > cap || done > n) {
			dev_err(&w->pdev->dev, "device reported %u results / %u commands for a job of %u / cap %u\n",
				count, done, n, cap);
			ret = -EIO;
			break;
		}
		if (count && copy_to_user(ures + (size_t)total_res * WELSI_RES_BYTES, w->res,
					  (size_t)count * WELSI_RES_BYTES)) {
			ret = -EFAULT;
			break;
		}
		total_res += count;
		total_cmd += done;
		err |= e;
		if (e & WELSI_ERR_FATAL) {
			ret = -EIO;
			break;
		}
		if (done != n) {
			dev_err(&w->pdev->dev, "job ended after %u of %u commands without error\n",
				done, n);
			ret = -EIO;
			break;
		}
		off += n;
	}

	r.res_count = total_res;
	r.cmd_done = total_cmd;
	r.err = err;
	r.cycles = welsi_cycles(w);
	r.job_clocks = total_jclk;
	if (copy_to_user(uarg, &r, sizeof(r)))
		return -EFAULT;
	return ret;
}

static long welsi_ioctl(struct file *f, unsigned int cmd, unsigned long arg)
{
	struct welsi *w = container_of(f->private_data, struct welsi, misc);
	void __user *uarg = (void __user *)arg;
	long ret;

	if (mutex_lock_interruptible(&w->lock))
		return -ERESTARTSYS;
	if (w->dead) {
		ret = -ENODEV;
		goto out;
	}
	switch (cmd) {
	case WELSI_IOC_INFO: {
		struct welsi_info info = {
			.id = rd(w, WELSI_REG_ID),
			.version = rd(w, WELSI_REG_VERSION),
			.caps = rd(w, WELSI_REG_CAPS),
			.irq_mode = w->mode,
			.clk_hz = rd(w, WELSI_REG_CLK_HZ),
		};

		welsi_link(w->pdev, &info.link_speed, &info.link_width);

		ret = copy_to_user(uarg, &info, sizeof(info)) ? -EFAULT : 0;
		break;
	}
	case WELSI_IOC_RUN:
		ret = welsi_ioc_run(w, uarg);
		break;
	case WELSI_IOC_RESET:
		welsi_soft_reset(w);
		ret = 0;
		break;
	default:
		ret = -ENOTTY;
	}
out:
	mutex_unlock(&w->lock);
	return ret;
}

static int welsi_open(struct inode *inode, struct file *f)
{
	/* misc_open() set private_data to our miscdevice and holds misc_mtx, which
	 * misc_deregister() also takes: the device cannot be freed under us here. */
	struct welsi *w = container_of(f->private_data, struct welsi, misc);

	kref_get(&w->ref);
	return 0;
}

static int welsi_release(struct inode *inode, struct file *f)
{
	struct welsi *w = container_of(f->private_data, struct welsi, misc);

	kref_put(&w->ref, welsi_free);
	return 0;
}

static const struct file_operations welsi_fops = {
	.owner = THIS_MODULE,
	.open = welsi_open,
	.release = welsi_release,
	.unlocked_ioctl = welsi_ioctl,
	.compat_ioctl = compat_ptr_ioctl,
	.llseek = noop_llseek,
};

static int welsi_setup_irq(struct welsi *w)
{
	struct pci_dev *pdev = w->pdev;
	static const struct { const char *name; unsigned int flags; } order[] = {
		{ "msix", PCI_IRQ_MSIX }, { "msi", PCI_IRQ_MSI }, { "intx", PCI_IRQ_INTX },
	};
	unsigned int i;
	int ret;

	w->irq = -1;
	w->mode = WELSI_IRQ_POLL;
	if (!strcmp(irq_mode, "poll"))
		return 0;
	for (i = 0; i < ARRAY_SIZE(order); i++) {
		if (strcmp(irq_mode, "auto") && strcmp(irq_mode, order[i].name))
			continue;
		ret = pci_alloc_irq_vectors(pdev, 1, WELSI_IRQ_VECTORS, order[i].flags);
		if (ret < 0) {
			dev_info(&pdev->dev, "%s not available (%d)\n", order[i].name, ret);
			continue;
		}
		w->irq = pci_irq_vector(pdev, 0);
		ret = request_irq(w->irq, welsi_isr,
				  order[i].flags == PCI_IRQ_INTX ? IRQF_SHARED : 0, w->name, w);
		if (ret) {
			dev_info(&pdev->dev, "request_irq for %s failed (%d)\n", order[i].name, ret);
			pci_free_irq_vectors(pdev);
			w->irq = -1;
			continue;
		}
		w->mode = pdev->msix_enabled ? WELSI_IRQ_MSIX :
			  pdev->msi_enabled ? WELSI_IRQ_MSI : WELSI_IRQ_INTX;
		return 0;
	}
	dev_info(&pdev->dev, "no interrupt, polling STATUS\n");
	return 0;
}

static void welsi_teardown_irq(struct welsi *w)
{
	if (w->irq >= 0) {
		free_irq(w->irq, w);
		pci_free_irq_vectors(w->pdev);
		w->irq = -1;
	}
}

static int welsi_probe(struct pci_dev *pdev, const struct pci_device_id *ent)
{
	struct welsi *w;
	u32 id, ver, caps, clk_hz, lspeed, lwidth;
	char link[48];
	int ret;

	if (chunk_entries < 1 || res_entries < 5)
		return -EINVAL;
	w = kzalloc(sizeof(*w), GFP_KERNEL);
	if (!w)
		return -ENOMEM;
	kref_init(&w->ref);
	mutex_init(&w->lock);
	init_completion(&w->done);
	w->pdev = pdev;
	ret = ida_alloc(&welsi_ida, GFP_KERNEL);
	if (ret < 0) {
		kfree(w);
		return ret;
	}
	w->id = ret;
	snprintf(w->name, sizeof(w->name), "welsi%d", w->id);

	ret = pci_enable_device_mem(pdev);
	if (ret)
		goto err_free;
	ret = pci_request_region(pdev, 0, DRV_NAME);
	if (ret)
		goto err_disable;
	if (pci_resource_len(pdev, 0) < WELSI_BAR0_SIZE ||
	    !(pci_resource_flags(pdev, 0) & IORESOURCE_MEM)) {
		dev_err(&pdev->dev, "BAR0 is not a %u-byte memory BAR\n", WELSI_BAR0_SIZE);
		ret = -ENODEV;
		goto err_release;
	}
	w->regs = pci_iomap(pdev, 0, WELSI_BAR0_SIZE);
	if (!w->regs) {
		ret = -ENOMEM;
		goto err_release;
	}
	id = rd(w, WELSI_REG_ID);
	if (id != WELSI_ID_VALUE) {
		dev_err(&pdev->dev, "unexpected ID register 0x%08x\n", id);
		ret = -ENODEV;
		goto err_unmap;
	}
	ver = rd(w, WELSI_REG_VERSION);
	caps = rd(w, WELSI_REG_CAPS);
	clk_hz = rd(w, WELSI_REG_CLK_HZ);
	welsi_link(pdev, &lspeed, &lwidth);
	if (lspeed || lwidth)
		snprintf(link, sizeof(link), "PCIe Gen%u x%u (%s GT/s)", lspeed, lwidth,
			 link_gts[lspeed < ARRAY_SIZE(link_gts) ? lspeed : 0]);
	else
		snprintf(link, sizeof(link), "no PCIe link registers");

	ret = dma_set_mask_and_coherent(&pdev->dev, DMA_BIT_MASK(64));
	if (ret)
		ret = dma_set_mask_and_coherent(&pdev->dev, DMA_BIT_MASK(32));
	if (ret) {
		dev_err(&pdev->dev, "no usable DMA mask\n");
		goto err_unmap;
	}
	pci_set_master(pdev);

	w->prog_n = chunk_entries;
	w->prog = dma_alloc_coherent(&pdev->dev, (size_t)w->prog_n * WELSI_CMD_BYTES,
				     &w->prog_dma, GFP_KERNEL);
	w->res_n = res_entries;
	w->res = dma_alloc_coherent(&pdev->dev, (size_t)w->res_n * WELSI_RES_BYTES,
				    &w->res_dma, GFP_KERNEL);
	if (!w->prog || !w->res) {
		ret = -ENOMEM;
		goto err_dma;
	}

	/* quiet device: no job, no pending interrupt, interrupt disabled */
	wr(w, WELSI_REG_CTRL, WELSI_CTRL_SOFT_RESET);
	wr(w, WELSI_REG_IRQ_STATUS, ~0u);

	ret = welsi_setup_irq(w);
	if (ret)
		goto err_dma;

	pci_set_drvdata(pdev, w);
	w->misc.minor = MISC_DYNAMIC_MINOR;
	w->misc.name = w->name;
	w->misc.fops = &welsi_fops;
	w->misc.parent = &pdev->dev;
	w->misc.mode = 0666;
	ret = misc_register(&w->misc);
	if (ret)
		goto err_irq;

	dev_info(&pdev->dev,
		 "WELSI id 0x%08x version %u.%u, %ux%u array, psum %u bit, act %u bit; link %s, clock %u.%03u MHz; irq mode %s%s; /dev/%s; chunk %u cmds, %u results\n",
		 id, ver >> 16, ver & 0xffff, caps & 0xff, (caps >> 8) & 0xff, (caps >> 16) & 0xff,
		 caps >> 24, link, clk_hz / 1000000, (clk_hz / 1000) % 1000, irq_mode_names[w->mode],
		 w->irq >= 0 ? "" : " (no irq)", w->name, w->prog_n, w->res_n);
	return 0;

err_irq:
	welsi_teardown_irq(w);
err_dma:
	if (w->res)
		dma_free_coherent(&pdev->dev, (size_t)w->res_n * WELSI_RES_BYTES, w->res, w->res_dma);
	if (w->prog)
		dma_free_coherent(&pdev->dev, (size_t)w->prog_n * WELSI_CMD_BYTES, w->prog,
				  w->prog_dma);
	pci_clear_master(pdev);
err_unmap:
	pci_iounmap(pdev, w->regs);
err_release:
	pci_release_region(pdev, 0);
err_disable:
	pci_disable_device(pdev);
err_free:
	kref_put(&w->ref, welsi_free);
	return ret;
}

static void welsi_remove(struct pci_dev *pdev)
{
	struct welsi *w = pci_get_drvdata(pdev);

	misc_deregister(&w->misc);         /* no new opens */
	mutex_lock(&w->lock);              /* wait for a running ioctl */
	w->dead = true;
	wr(w, WELSI_REG_CTRL, WELSI_CTRL_SOFT_RESET);   /* also clears IRQ_EN */
	wr(w, WELSI_REG_IRQ_STATUS, ~0u);
	mutex_unlock(&w->lock);

	welsi_teardown_irq(w);
	dma_free_coherent(&pdev->dev, (size_t)w->res_n * WELSI_RES_BYTES, w->res, w->res_dma);
	dma_free_coherent(&pdev->dev, (size_t)w->prog_n * WELSI_CMD_BYTES, w->prog, w->prog_dma);
	pci_clear_master(pdev);
	pci_iounmap(pdev, w->regs);
	pci_release_region(pdev, 0);
	pci_disable_device(pdev);
	dev_info(&pdev->dev, "removed (%llu jobs, %llu interrupts, %llu missed)\n",
		 w->jobs, w->irqs, w->missed_irqs);
	kref_put(&w->ref, welsi_free);
}

static void welsi_shutdown(struct pci_dev *pdev)
{
	struct welsi *w = pci_get_drvdata(pdev);

	if (w && w->regs)
		wr(w, WELSI_REG_CTRL, WELSI_CTRL_SOFT_RESET);
}

static const struct pci_device_id welsi_ids[] = {
	{ PCI_DEVICE(WELSI_PCI_VENDOR_ID, WELSI_PCI_DEVICE_ID) },
	{ }
};
MODULE_DEVICE_TABLE(pci, welsi_ids);

static struct pci_driver welsi_driver = {
	.name = DRV_NAME,
	.id_table = welsi_ids,
	.probe = welsi_probe,
	.remove = welsi_remove,
	.shutdown = welsi_shutdown,
};
module_pci_driver(welsi_driver);

MODULE_DESCRIPTION("WELSI 8x8 systolic array accelerator (simulated PCIe device)");
MODULE_LICENSE("GPL");
