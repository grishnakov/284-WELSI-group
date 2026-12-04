/* welsi-vfu : vfio-user server that exposes the WELSI device model as PCI 1234:0284.
 *
 *   welsi-vfu [options] SOCKET
 *
 * QEMU attaches it with
 *   -device '{"driver":"vfio-user-pci","socket":{"type":"unix","path":"SOCKET"}}'
 * and guest RAM on a shared memory backend (memory-backend-memfd,share=on), so that
 * DMA goes straight to guest memory through the mappings libvfio-user receives.
 *
 * Config space (pcie/include/welsi_hw.h): ids, class 0x120000, revision, BAR0 = 4 KiB of
 * registers (32-bit memory BAR), BAR2 = 4 KiB holding the MSI-X table (0x000) and PBA
 * (0x800), a PCI Express capability (endpoint), MSI-X (1 vector), MSI (1 vector), INTx.
 *
 * The link (device.md 7): --link genNxW (default gen4x4) and --clk-hz go to the model
 * (welsi_dev_set_link / welsi_dev_set_clk_hz, again after every device reset), and the
 * PCI Express capability advertises the same link: Link Capabilities (max speed, max
 * width), Link Capabilities 2 (supported speeds 2.5 GT/s up to it), Link Status (current
 * speed and width) and Link Control 2 (target speed). QEMU passes these registers through
 * for an Endpoint behind a PCIe root port; on the root bus it would turn the device into a
 * Root Complex Integrated Endpoint and hide them (hw/vfio/pci.c, vfio_setup_pcie_cap), so
 * pcie/scripts/lib/vm.sh puts the device behind a pcie-root-port of the same speed and
 * width. --link none: the model has no limit and the link registers stay 0.
 *
 * The device model is single threaded: everything runs in this one thread. The main
 * loop serves vfio-user messages (config, BAR0, DMA map/unmap, IRQ setup, reset) and,
 * while a job is running, advances the device clock in slices of at most --slice-us
 * microseconds between polls of the socket, so MMIO stays responsive while it runs.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <getopt.h>
#include <inttypes.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <libvfio-user.h>

#include "welsi_dev.h"
#include "welsi_hw.h"

#define MAX_SGS        16
#define MSIX_BAR_IDX   VFU_PCI_DEV_BAR2_REGION_IDX
#define MSIX_BAR_SIZE  0x1000
#define MSIX_PBA_OFF   0x800

enum { IRQ_CAP_MSIX = 1, IRQ_CAP_MSI = 2, IRQ_CAP_INTX = 4 };

static struct server {
	vfu_ctx_t *vfu;
	welsi_dev_t *dev;
	welsi_host_ops_t ops;
	const char *sock;
	int verbose;
	int irq_caps;
	bool express;
	bool persist;
	int link_gen, link_width;  /* the modelled link; gen 0 = no limit */
	uint32_t clk_hz;
	unsigned slice_us;
	unsigned throttle_us;  /* test knob: sleep this long after every 256 clocks */
	int irq_line;          /* the device's interrupt line, as last reported */
	bool intx_masked;
	dma_sg_t *sgl;
	/* stats */
	uint64_t mmio_rd, mmio_wr, dma_rd_bytes, dma_wr_bytes, dma_errs, irqs, clocks,
		 jobs, resets, dma_maps;
} S;

static volatile sig_atomic_t stop_requested;

static void logmsg(int level, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void logmsg(int level, const char *fmt, ...)
{
	va_list ap;
	if (level > S.verbose)
		return;
	fprintf(stderr, "welsi-vfu: ");
	va_start(ap, fmt);
	vfprintf(stderr, fmt, ap);
	va_end(ap);
	fputc('\n', stderr);
}

static void vfu_log_cb(vfu_ctx_t *ctx, int level, const char *msg)
{
	(void)ctx;
	fprintf(stderr, "welsi-vfu: libvfio-user[%d]: %s\n", level, msg);
}

/* ---- host ops given to the device model ---------------------------------------- */

static int dma_xfer(uint64_t addr, void *buf, size_t len, bool write)
{
	struct iovec iov[MAX_SGS];
	int n, prot = write ? PROT_WRITE : PROT_READ;

	if (len == 0)
		return 0;
	n = vfu_addr_to_sgl(S.vfu, (vfu_dma_addr_t)(uintptr_t)addr, len, S.sgl, MAX_SGS, prot);
	if (n <= 0) {
		logmsg(0, "DMA %s 0x%" PRIx64 "+%zu: no mapping (%s)", write ? "write" : "read",
		       addr, len, n == -1 ? strerror(errno) : "too many segments");
		S.dma_errs++;
		return -1;
	}
	if (vfu_sgl_get(S.vfu, S.sgl, iov, n, 0) == 0) {
		uint8_t *p = buf;
		for (int i = 0; i < n; i++) {
			if (write)
				memcpy(iov[i].iov_base, p, iov[i].iov_len);
			else
				memcpy(p, iov[i].iov_base, iov[i].iov_len);
			p += iov[i].iov_len;
		}
		vfu_sgl_put(S.vfu, S.sgl, iov, n);
	} else if (n == 1) {
		/* not mappable (guest RAM not shared): message round trip to the client */
		int r = write ? vfu_sgl_write(S.vfu, S.sgl, 1, buf, 0)
			      : vfu_sgl_read(S.vfu, S.sgl, 1, buf, 0);
		if (r) {
			logmsg(0, "DMA %s 0x%" PRIx64 "+%zu failed: %s", write ? "write" : "read",
			       addr, len, strerror(errno));
			S.dma_errs++;
			return -1;
		}
	} else {
		logmsg(0, "DMA %s 0x%" PRIx64 "+%zu: unmappable and split", write ? "write" : "read",
		       addr, len);
		S.dma_errs++;
		return -1;
	}
	if (write)
		S.dma_wr_bytes += len;
	else
		S.dma_rd_bytes += len;
	return 0;
}

static int host_dma_read(void *o, uint64_t addr, void *buf, size_t len)
{
	(void)o;
	return dma_xfer(addr, buf, len, false);
}

static int host_dma_write(void *o, uint64_t addr, const void *buf, size_t len)
{
	(void)o;
	return dma_xfer(addr, (void *)buf, len, true);
}

static void send_irq(void)
{
	if (vfu_irq_trigger(S.vfu, 0) < 0) {
		/* no eventfd yet: the guest has not enabled any interrupt */
		logmsg(2, "irq trigger: %s", strerror(errno));
		return;
	}
	S.irqs++;
}

static void host_irq(void *o, int level)
{
	(void)o;
	logmsg(3, "irq line %d", level);
	if (level && !S.irq_line && !S.intx_masked)
		send_irq();
	S.irq_line = level;
}

/* INTx is level triggered: QEMU masks it when it fires and unmasks after the guest's
 * EOI. If the line is still high at the unmask, fire again. */
static void intx_state_cb(vfu_ctx_t *ctx, uint32_t start, uint32_t count, bool mask)
{
	(void)ctx;
	(void)start;
	(void)count;
	S.intx_masked = mask;
	if (!mask && S.irq_line)
		send_irq();
}

/* ---- device lifetime ---------------------------------------------------------- */

static int dev_create(void)
{
	S.irq_line = 0;
	S.dev = welsi_dev_create(&S.ops);
	if (!S.dev) {
		logmsg(0, "welsi_dev_create failed");
		return -1;
	}
	if (welsi_dev_set_clk_hz(S.dev, S.clk_hz) || welsi_dev_set_link(S.dev, S.link_gen, S.link_width)) {
		logmsg(0, "the model refused gen %d x%d at %u Hz", S.link_gen, S.link_width, S.clk_hz);
		return -1;
	}
	return 0;
}

/* "gen4x4", "Gen3x2", "none" -> gen, width. Returns 0 or -1. */
static int parse_link(const char *s, int *gen, int *width)
{
	char *e;
	long g, w;

	if (!strcasecmp(s, "none") || !strcmp(s, "0")) {
		*gen = *width = 0;
		return 0;
	}
	if (!strncasecmp(s, "gen", 3))
		s += 3;
	g = strtol(s, &e, 10);
	if (e == s || (*e != 'x' && *e != 'X'))
		return -1;
	s = e + 1;
	w = strtol(s, &e, 10);
	if (e == s || *e || g < 1 || g > 5 || !(w == 1 || w == 2 || w == 4 || w == 8 || w == 16))
		return -1;
	*gen = (int)g;
	*width = (int)w;
	return 0;
}

static const char *link_name(char *buf, size_t n)
{
	static const char *const gts[] = { "", "2.5", "5", "8", "16", "32" };

	if (!S.link_gen)
		snprintf(buf, n, "no link limit");
	else
		snprintf(buf, n, "Gen%d x%d (%s GT/s)", S.link_gen, S.link_width, gts[S.link_gen]);
	return buf;
}

static void dev_reset(const char *why)
{
	logmsg(1, "device reset (%s)", why);
	S.resets++;
	if (S.dev)
		welsi_dev_destroy(S.dev);
	S.dev = NULL;
	if (dev_create())
		exit(1);
}

static int reset_cb(vfu_ctx_t *ctx, vfu_reset_type_t type)
{
	(void)ctx;
	dev_reset(type == VFU_RESET_LOST_CONN ? "client disconnected"
		  : type == VFU_RESET_PCI_FLR ? "FLR" : "client request");
	return 0;
}

static int quiesce_cb(vfu_ctx_t *ctx)
{
	/* Nothing runs concurrently with vfu_run_ctx: the device is quiet whenever
	 * libvfio-user asks. A running job simply continues afterwards. */
	(void)ctx;
	return 0;
}

static void dma_register_cb(vfu_ctx_t *ctx, vfu_dma_info_t *info)
{
	(void)ctx;
	S.dma_maps++;
	logmsg(2, "DMA map iova 0x%" PRIx64 "+0x%zx %s", (uint64_t)(uintptr_t)info->iova.iov_base,
	       info->iova.iov_len, info->vaddr ? "mapped" : "not mappable");
}

static void dma_unregister_cb(vfu_ctx_t *ctx, vfu_dma_info_t *info)
{
	(void)ctx;
	logmsg(2, "DMA unmap iova 0x%" PRIx64 "+0x%zx", (uint64_t)(uintptr_t)info->iova.iov_base,
	       info->iova.iov_len);
}

/* ---- regions ------------------------------------------------------------------ */

static ssize_t bar0_cb(vfu_ctx_t *ctx, char *buf, size_t count, loff_t off, bool is_write)
{
	(void)ctx;
	if (off < 0 || (size_t)off + count > WELSI_BAR0_SIZE) {
		errno = EINVAL;
		return -1;
	}
	if ((count == 4 || count == 8) && (off & 3) == 0) {
		for (size_t i = 0; i < count; i += 4) {
			uint32_t v;
			if (is_write) {
				memcpy(&v, buf + i, 4);
				logmsg(3, "mmio w 0x%03x = 0x%08x", (unsigned)(off + i), v);
				welsi_dev_mmio_write(S.dev, (uint32_t)(off + i), v);
				if (off + i == WELSI_REG_CTRL && (v & WELSI_CTRL_START))
					S.jobs++;
				S.mmio_wr++;
			} else {
				v = welsi_dev_mmio_read(S.dev, (uint32_t)(off + i));
				logmsg(3, "mmio r 0x%03x -> 0x%08x", (unsigned)(off + i), v);
				memcpy(buf + i, &v, 4);
				S.mmio_rd++;
			}
		}
		return count;
	}
	/* Sub-word access: reads return the bytes of the containing register (reading
	 * CYCLES_LO this way still latches HI); writes are ignored. */
	logmsg(1, "mmio %s of %zu bytes at 0x%llx: only 32/64-bit accesses act",
	       is_write ? "write" : "read", count, (long long)off);
	if (!is_write) {
		for (size_t i = 0; i < count; i++) {
			uint32_t a = (uint32_t)(off + i);
			uint32_t v = welsi_dev_mmio_read(S.dev, a & ~3u);
			buf[i] = (char)(v >> (8 * (a & 3)));
		}
	}
	return count;
}

static ssize_t msix_bar_cb(vfu_ctx_t *ctx, char *buf, size_t count, loff_t off, bool is_write)
{
	/* QEMU emulates the MSI-X table and PBA itself; accesses do not normally get here. */
	(void)ctx;
	(void)off;
	if (!is_write)
		memset(buf, 0, count);
	return count;
}

/* ---- setup -------------------------------------------------------------------- */

static void die(const char *what)
{
	fprintf(stderr, "welsi-vfu: %s: %s\n", what, strerror(errno));
	exit(1);
}

static void setup_ctx(void)
{
	vfu_pci_config_space_t *cs;

	S.vfu = vfu_create_ctx(VFU_TRANS_SOCK, S.sock, LIBVFIO_USER_FLAG_ATTACH_NB, &S,
			       VFU_DEV_TYPE_PCI);
	if (!S.vfu)
		die("vfu_create_ctx");
	if (vfu_setup_log(S.vfu, vfu_log_cb, S.verbose >= 3 ? LOG_DEBUG
				: S.verbose >= 1 ? LOG_INFO : LOG_ERR) < 0)
		die("vfu_setup_log");
	if (vfu_pci_init(S.vfu, S.express ? VFU_PCI_TYPE_EXPRESS : VFU_PCI_TYPE_CONVENTIONAL,
			 PCI_HEADER_TYPE_NORMAL, 0) < 0)
		die("vfu_pci_init");
	vfu_pci_set_id(S.vfu, WELSI_PCI_VENDOR_ID, WELSI_PCI_DEVICE_ID,
		       WELSI_PCI_VENDOR_ID, WELSI_PCI_DEVICE_ID);
	vfu_pci_set_class(S.vfu, (WELSI_PCI_CLASS >> 16) & 0xff, (WELSI_PCI_CLASS >> 8) & 0xff,
			  WELSI_PCI_CLASS & 0xff);
	cs = vfu_pci_get_config_space(S.vfu);
	cs->hdr.rid = WELSI_PCI_REVISION;
	cs->hdr.intr.ipin = (S.irq_caps & IRQ_CAP_INTX) ? 1 : 0;

	if (S.express) {
		struct pxcap px;
		memset(&px, 0, sizeof(px));
		px.hdr.id = PCI_CAP_ID_EXP;
		px.pxcaps.ver = 2;
		px.pxcaps.dpt = 0;     /* PCI Express endpoint */
		px.pxdcap.flrc = 1;    /* function level reset -> reset_cb, a fresh device */
		if (S.link_gen) {
			/* speeds are encoded as the bit number in the Supported Link Speeds vector:
			 * 1 = 2.5 GT/s .. 5 = 32 GT/s; widths as the lane count */
			uint32_t lnk = (uint32_t)S.link_gen | ((uint32_t)S.link_width << 4);
			px.pxlcap.stuff = lnk;                                 /* MLS, MLW; no ASPM */
			px.pxls.stuff = (uint16_t)lnk;                         /* CLS, NLW */
			px.pxlcap2.stuff = ((1u << S.link_gen) - 1) << 1;     /* SLS vector */
			px.pxlc2.stuff = (uint16_t)S.link_gen;                 /* target link speed */
		}
		if (vfu_pci_add_capability(S.vfu, 0, 0, &px) < 0)
			die("add PCIe capability");
	}
	if (S.irq_caps & IRQ_CAP_MSIX) {
		struct msixcap mx;
		memset(&mx, 0, sizeof(mx));
		mx.hdr.id = PCI_CAP_ID_MSIX;
		mx.mxc.ts = WELSI_IRQ_VECTORS - 1;
		mx.mtab.tbir = MSIX_BAR_IDX;
		mx.mtab.to = 0;
		mx.mpba.pbir = MSIX_BAR_IDX;
		mx.mpba.pbao = MSIX_PBA_OFF >> 3;
		if (vfu_pci_add_capability(S.vfu, 0, 0, &mx) < 0)
			die("add MSI-X capability");
		if (vfu_setup_region(S.vfu, MSIX_BAR_IDX, MSIX_BAR_SIZE, msix_bar_cb,
				     VFU_REGION_FLAG_RW | VFU_REGION_FLAG_MEM, NULL, 0, -1, 0) < 0)
			die("setup BAR2 (MSI-X)");
		if (vfu_setup_device_nr_irqs(S.vfu, VFU_DEV_MSIX_IRQ, WELSI_IRQ_VECTORS) < 0)
			die("MSI-X vectors");
	}
	if (S.irq_caps & IRQ_CAP_MSI) {
		struct msicap msi;
		memset(&msi, 0, sizeof(msi));
		msi.hdr.id = PCI_CAP_ID_MSI;
		msi.mc.mmc = 0;        /* 1 vector */
		msi.mc.c64 = 1;
		if (vfu_pci_add_capability(S.vfu, 0, 0, &msi) < 0)
			die("add MSI capability");
		if (vfu_setup_device_nr_irqs(S.vfu, VFU_DEV_MSI_IRQ, WELSI_IRQ_VECTORS) < 0)
			die("MSI vectors");
	}
	if (S.irq_caps & IRQ_CAP_INTX) {
		if (vfu_setup_device_nr_irqs(S.vfu, VFU_DEV_INTX_IRQ, 1) < 0)
			die("INTx");
		if (vfu_setup_irq_state_callback(S.vfu, VFU_DEV_INTX_IRQ, intx_state_cb) < 0)
			die("INTx state callback");
	}
	if (vfu_setup_region(S.vfu, VFU_PCI_DEV_BAR0_REGION_IDX, WELSI_BAR0_SIZE, bar0_cb,
			     VFU_REGION_FLAG_RW | VFU_REGION_FLAG_MEM, NULL, 0, -1, 0) < 0)
		die("setup BAR0");
	if (vfu_setup_device_reset_cb(S.vfu, reset_cb) < 0)
		die("reset callback");
	vfu_setup_device_quiesce_cb(S.vfu, quiesce_cb);
	if (vfu_setup_device_dma(S.vfu, LIBVFIO_USER_MAX_DMA_REGIONS, dma_register_cb,
				 dma_unregister_cb) < 0)
		die("DMA callbacks");
	if (vfu_realize_ctx(S.vfu) < 0)
		die("vfu_realize_ctx");
}

static uint64_t now_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

static void on_signal(int sig)
{
	(void)sig;
	stop_requested = 1;
}

/* Waits for a client. Returns 0 when attached, -1 when asked to stop. */
static int attach(void)
{
	logmsg(1, "waiting for a client on %s", S.sock);
	for (;;) {
		struct pollfd p = { .fd = vfu_get_poll_fd(S.vfu), .events = POLLIN };
		if (stop_requested)
			return -1;
		if (vfu_attach_ctx(S.vfu) == 0)
			break;
		if (errno != EAGAIN && errno != EWOULDBLOCK)
			die("vfu_attach_ctx");
		if (poll(&p, 1, 1000) < 0 && errno != EINTR)
			die("poll");
	}
	logmsg(1, "client attached");
	return 0;
}

static void print_stats(void)
{
	logmsg(1, "stats: jobs %" PRIu64 ", mmio r/w %" PRIu64 "/%" PRIu64 ", dma r/w %" PRIu64
	       "/%" PRIu64 " bytes, dma errors %" PRIu64 ", irqs %" PRIu64 ", clocks %" PRIu64
	       ", resets %" PRIu64 ", dma maps %" PRIu64,
	       S.jobs, S.mmio_rd, S.mmio_wr, S.dma_rd_bytes, S.dma_wr_bytes, S.dma_errs, S.irqs,
	       S.clocks, S.resets, S.dma_maps);
}

/* Serves one client until it disconnects. Returns 0 on disconnect, -1 on stop. */
static int serve(void)
{
	const uint64_t slice_ns = (uint64_t)S.slice_us * 1000;

	for (;;) {
		int busy, r;
		struct pollfd p;

		if (stop_requested)
			return -1;
		busy = welsi_dev_busy(S.dev);
		p.fd = vfu_get_poll_fd(S.vfu);
		p.events = POLLIN;
		p.revents = 0;
		r = poll(&p, 1, busy ? 0 : 1000);
		if (r < 0 && errno != EINTR)
			die("poll");
		if (r > 0) {
			do {
				r = vfu_run_ctx(S.vfu);
			} while (r > 0);
			if (r < 0) {
				if (errno == ENOTCONN || errno == ESHUTDOWN || errno == ECONNRESET) {
					logmsg(1, "client disconnected");
					return 0;
				}
				if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EBUSY &&
				    errno != EINTR)
					logmsg(0, "vfu_run_ctx: %s", strerror(errno));
			}
		}
		if (welsi_dev_busy(S.dev)) {
			uint64_t t0 = now_ns();
			do {
				S.clocks += welsi_dev_step(S.dev, 256);
				if (S.throttle_us)
					usleep(S.throttle_us);
			} while (welsi_dev_busy(S.dev) && now_ns() - t0 < slice_ns);
		}
	}
}

static void usage(FILE *f)
{
	fprintf(f,
		"usage: welsi-vfu [options] SOCKET\n"
		"  -i, --irq LIST      interrupt capabilities to expose: any of msix,msi,intx\n"
		"                      (comma separated; default msix,msi,intx)\n"
		"  -c, --conventional  conventional PCI device (default: PCI Express endpoint)\n"
		"  -l, --link LINK     modelled PCIe link, genNxW (N 1..5, W 1|2|4|8|16) or none\n"
		"                      (no limit); also advertised in the PCIe capability (default gen4x4)\n"
		"  -k, --clk-hz HZ     bus / core clock of the model (default %u)\n"
		"  -s, --slice-us N    longest device run between socket polls (default 200)\n"
		"  -t, --throttle-us N sleep N us after every 256 device clocks (tests timeouts)\n"
		"  -p, --persist       after a client disconnects, wait for the next one\n"
		"  -v, --verbose       more logging (repeat: -vv DMA/IRQ setup, -vvv every access)\n"
		"  -h, --help\n", WELSI_CLK_HZ_DEFAULT);
}

int main(int argc, char **argv)
{
	static const struct option opts[] = {
		{ "irq", required_argument, 0, 'i' },
		{ "conventional", no_argument, 0, 'c' },
		{ "link", required_argument, 0, 'l' },
		{ "clk-hz", required_argument, 0, 'k' },
		{ "slice-us", required_argument, 0, 's' },
		{ "persist", no_argument, 0, 'p' },
		{ "throttle-us", required_argument, 0, 't' },
		{ "verbose", no_argument, 0, 'v' },
		{ "help", no_argument, 0, 'h' },
		{ 0, 0, 0, 0 },
	};
	struct sigaction sa;
	int c;

	S.irq_caps = IRQ_CAP_MSIX | IRQ_CAP_MSI | IRQ_CAP_INTX;
	S.express = true;
	S.slice_us = 200;
	S.link_gen = 4;
	S.link_width = 4;
	S.clk_hz = WELSI_CLK_HZ_DEFAULT;
	while ((c = getopt_long(argc, argv, "i:cl:k:s:t:pvh", opts, NULL)) != -1) {
		switch (c) {
		case 'i': {
			char *list = strdup(optarg), *tok, *save = NULL;
			S.irq_caps = 0;
			for (tok = strtok_r(list, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
				if (!strcmp(tok, "msix"))
					S.irq_caps |= IRQ_CAP_MSIX;
				else if (!strcmp(tok, "msi"))
					S.irq_caps |= IRQ_CAP_MSI;
				else if (!strcmp(tok, "intx"))
					S.irq_caps |= IRQ_CAP_INTX;
				else if (strcmp(tok, "none")) {
					fprintf(stderr, "welsi-vfu: unknown irq type '%s'\n", tok);
					return 2;
				}
			}
			free(list);
			break;
		}
		case 'c': S.express = false; break;
		case 'l':
			if (parse_link(optarg, &S.link_gen, &S.link_width)) {
				fprintf(stderr, "welsi-vfu: bad --link '%s' (genNxW, N 1..5, W 1|2|4|8|16, or none)\n",
					optarg);
				return 2;
			}
			break;
		case 'k': {
			char *e;
			double hz = strtod(optarg, &e);
			if (*e || hz < 1 || hz > 4294967295.0) {
				fprintf(stderr, "welsi-vfu: bad --clk-hz '%s'\n", optarg);
				return 2;
			}
			S.clk_hz = (uint32_t)(hz + 0.5);
			break;
		}
		case 's': S.slice_us = (unsigned)strtoul(optarg, NULL, 0); break;
		case 'p': S.persist = true; break;
		case 't': S.throttle_us = (unsigned)strtoul(optarg, NULL, 0); break;
		case 'v': S.verbose++; break;
		case 'h': usage(stdout); return 0;
		default: usage(stderr); return 2;
		}
	}
	if (optind != argc - 1) {
		usage(stderr);
		return 2;
	}
	S.sock = argv[optind];
	if (S.slice_us == 0)
		S.slice_us = 1;

	memset(&sa, 0, sizeof(sa));
	sa.sa_handler = on_signal;
	sigaction(SIGINT, &sa, NULL);
	sigaction(SIGTERM, &sa, NULL);
	signal(SIGPIPE, SIG_IGN);

	S.ops.opaque = &S;
	S.ops.dma_read = host_dma_read;
	S.ops.dma_write = host_dma_write;
	S.ops.irq = host_irq;
	S.sgl = calloc(MAX_SGS, dma_sg_size());
	if (!S.sgl || dev_create())
		return 1;

	unlink(S.sock);
	setup_ctx();
	{
		char ln[48];
		logmsg(1, "listening on %s (irq caps:%s%s%s, %s, link %s, clock %u Hz)", S.sock,
		       S.irq_caps & IRQ_CAP_MSIX ? " msix" : "", S.irq_caps & IRQ_CAP_MSI ? " msi" : "",
		       S.irq_caps & IRQ_CAP_INTX ? " intx" : "", S.express ? "PCIe" : "PCI",
		       link_name(ln, sizeof(ln)), S.clk_hz);
	}

	for (;;) {
		if (attach() < 0)
			break;
		if (serve() < 0 || !S.persist)
			break;
	}
	print_stats();
	vfu_destroy_ctx(S.vfu);
	unlink(S.sock);
	welsi_dev_destroy(S.dev);
	free(S.sgl);
	return 0;
}
