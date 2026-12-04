/* stub_dev.c : behavioural stand-in for libwelsidev (welsi_dev.h).
 *
 * Implements the register map and the job flow of pcie/docs/device.md §3 for real:
 * DMA-reads the command entries, plays one per core clock, counts CYCLES / CMD_DONE,
 * DMA-writes one result entry per capture flag (in the order SFP, XD, XQ, PQ, STAT),
 * raises the interrupt, and takes the error paths (RES_OVERFLOW, DMA, BAD_CMD).
 *
 * It computes nothing. The 24 data bytes of every result entry are a fixed function
 * of the command (see stub_result_data), so tests can predict them:
 *
 *   data[0..7]   = w0 (little endian)
 *   data[8..11]  = d_xmem
 *   data[12]     = kind
 *   data[13..23] = 0
 *
 * STATUS.MODE_ERR / OFIFO_VALID are always 0 and ERR_MODE never rises.
 *
 * v1.1: CLK_HZ reports welsi_dev_set_clk_hz's value; JOB_CLOCKS counts the step() clocks of
 * a job (this stand-in plays one entry per clock and moves a whole burst in one, so its
 * time means nothing); welsi_dev_set_link validates and stores the link, it models no
 * bandwidth.
 */
#include <stdlib.h>
#include <string.h>

#include "welsi_dev.h"
#include "welsi_hw.h"

#define FETCH_BURST 64   /* entries per DMA read, like a small prefetch FIFO */

struct welsi_dev {
	welsi_host_ops_t ops;
	/* registers */
	uint32_t ctrl;       /* only IRQ_EN is stored */
	uint32_t status;     /* BUSY | DONE */
	uint32_t err;
	uint32_t irq_status;
	uint64_t prog_addr, res_addr;
	uint32_t prog_len, res_cap, res_count, cmd_done;
	uint64_t cycles;
	uint32_t cycles_hi_latch;
	uint64_t job_clocks;
	uint32_t job_clocks_hi_latch;
	uint32_t clk_hz;
	int link_gen, link_width;
	int irq_line;
	/* job state */
	uint32_t j_prog_len, j_res_cap; /* latched at START */
	uint64_t j_prog_addr, j_res_addr;
	uint32_t fetched;               /* entries fetched so far */
	struct welsi_cmd fifo[FETCH_BURST];
	uint32_t fifo_n, fifo_pos;
};

static void update_irq(welsi_dev_t *d)
{
	int line = (d->ctrl & WELSI_CTRL_IRQ_EN) && d->irq_status != 0;
	if (line != d->irq_line) {
		d->irq_line = line;
		if (d->ops.irq)
			d->ops.irq(d->ops.opaque, line);
	}
}

static void finish_job(welsi_dev_t *d, uint32_t err)
{
	d->err |= err;
	d->status &= ~WELSI_STATUS_BUSY;
	d->status |= WELSI_STATUS_DONE;
	d->irq_status |= WELSI_IRQ_DONE;
	update_irq(d);
}

static void soft_reset(welsi_dev_t *d)
{
	d->status = 0;
	d->err = 0;
	d->irq_status = 0;
	d->res_count = 0;
	d->cmd_done = 0;
	d->cycles = 0;
	d->cycles_hi_latch = 0;
	d->job_clocks = 0;
	d->fifo_n = d->fifo_pos = 0;
	d->fetched = 0;
	update_irq(d);
}

static void start_job(welsi_dev_t *d)
{
	if (d->status & WELSI_STATUS_BUSY)
		return;
	d->status = WELSI_STATUS_BUSY;
	d->res_count = 0;
	d->cmd_done = 0;
	d->job_clocks = 0;
	d->j_prog_addr = d->prog_addr;
	d->j_prog_len = d->prog_len;
	d->j_res_addr = d->res_addr;
	d->j_res_cap = d->res_cap;
	d->fetched = 0;
	d->fifo_n = d->fifo_pos = 0;
	if (d->j_prog_len == 0)
		finish_job(d, 0);
}

welsi_dev_t *welsi_dev_create(const welsi_host_ops_t *ops)
{
	welsi_dev_t *d = calloc(1, sizeof(*d));
	if (!d)
		return NULL;
	if (ops)
		d->ops = *ops;
	d->clk_hz = WELSI_CLK_HZ_DEFAULT;
	d->link_gen = 4;
	d->link_width = 4;
	return d;
}

int welsi_dev_set_link(welsi_dev_t *d, int gen, int width)
{
	if (!d || gen < 0 || gen > 5 ||
	    (gen && width != 1 && width != 2 && width != 4 && width != 8 && width != 16))
		return -1;
	d->link_gen = gen;
	d->link_width = gen ? width : 0;
	return 0;
}

int welsi_dev_set_clk_hz(welsi_dev_t *d, uint32_t hz)
{
	if (!d || hz == 0)
		return -1;
	d->clk_hz = hz;
	return 0;
}

void welsi_dev_destroy(welsi_dev_t *d)
{
	free(d);
}

uint32_t welsi_dev_mmio_read(welsi_dev_t *d, uint32_t off)
{
	switch (off) {
	case WELSI_REG_ID:          return WELSI_ID_VALUE;
	case WELSI_REG_VERSION:     return WELSI_VERSION_VALUE;
	case WELSI_REG_CAPS:        return 8u | (8u << 8) | (24u << 16) | (4u << 24);
	case WELSI_REG_CTRL:        return d->ctrl & WELSI_CTRL_IRQ_EN;
	case WELSI_REG_STATUS:      return d->status | (d->err ? WELSI_STATUS_ERROR : 0);
	case WELSI_REG_ERR:         return d->err;
	case WELSI_REG_IRQ_STATUS:  return d->irq_status;
	case WELSI_REG_PROG_ADDR_LO: return (uint32_t)d->prog_addr;
	case WELSI_REG_PROG_ADDR_HI: return (uint32_t)(d->prog_addr >> 32);
	case WELSI_REG_PROG_LEN:    return d->prog_len;
	case WELSI_REG_RES_ADDR_LO: return (uint32_t)d->res_addr;
	case WELSI_REG_RES_ADDR_HI: return (uint32_t)(d->res_addr >> 32);
	case WELSI_REG_RES_CAP:     return d->res_cap;
	case WELSI_REG_RES_COUNT:   return d->res_count;
	case WELSI_REG_CMD_DONE:    return d->cmd_done;
	case WELSI_REG_CYCLES_LO:
		d->cycles_hi_latch = (uint32_t)(d->cycles >> 32);
		return (uint32_t)d->cycles;
	case WELSI_REG_CYCLES_HI:   return d->cycles_hi_latch;
	case WELSI_REG_CLK_HZ:      return d->clk_hz;
	case WELSI_REG_JOB_CLOCKS_LO:
		d->job_clocks_hi_latch = (uint32_t)(d->job_clocks >> 32);
		return (uint32_t)d->job_clocks;
	case WELSI_REG_JOB_CLOCKS_HI: return d->job_clocks_hi_latch;
	default:                    return 0;
	}
}

void welsi_dev_mmio_write(welsi_dev_t *d, uint32_t off, uint32_t val)
{
	switch (off) {
	case WELSI_REG_CTRL:
		d->ctrl = val & WELSI_CTRL_IRQ_EN;
		if (val & WELSI_CTRL_SOFT_RESET)
			soft_reset(d);
		else if (val & WELSI_CTRL_START)
			start_job(d);
		update_irq(d);
		break;
	case WELSI_REG_ERR:
		d->err &= ~val;
		break;
	case WELSI_REG_IRQ_STATUS:
		d->irq_status &= ~val;
		update_irq(d);
		break;
	case WELSI_REG_PROG_ADDR_LO:
		d->prog_addr = (d->prog_addr & ~0xffffffffull) | val;
		break;
	case WELSI_REG_PROG_ADDR_HI:
		d->prog_addr = (d->prog_addr & 0xffffffffull) | ((uint64_t)val << 32);
		break;
	case WELSI_REG_PROG_LEN:
		d->prog_len = val;
		break;
	case WELSI_REG_RES_ADDR_LO:
		d->res_addr = (d->res_addr & ~0xffffffffull) | val;
		break;
	case WELSI_REG_RES_ADDR_HI:
		d->res_addr = (d->res_addr & 0xffffffffull) | ((uint64_t)val << 32);
		break;
	case WELSI_REG_RES_CAP:
		d->res_cap = val;
		break;
	default:
		break;
	}
}

int welsi_dev_busy(welsi_dev_t *d)
{
	return (d->status & WELSI_STATUS_BUSY) != 0;
}

static void stub_result_data(const struct welsi_cmd *c, uint8_t kind, uint8_t *data)
{
	memset(data, 0, 24);
	memcpy(data, &c->w0, 8);
	memcpy(data + 8, &c->d_xmem, 4);
	data[12] = kind;
}

/* Plays one entry. Returns 0 to continue, or the error that ends the job. */
static uint32_t play(welsi_dev_t *d, const struct welsi_cmd *c)
{
	static const struct { uint64_t flag; uint8_t kind; } caps[] = {
		{ WELSI_CMD_CAP_SFP,  WELSI_RES_SFP },
		{ WELSI_CMD_CAP_XD,   WELSI_RES_XD },
		{ WELSI_CMD_CAP_XQ,   WELSI_RES_XQ },
		{ WELSI_CMD_CAP_PQ,   WELSI_RES_PQ },
		{ WELSI_CMD_CAP_STAT, WELSI_RES_STAT },
	};
	if (c->w0 & WELSI_CMD_RSVD_MASK)
		return WELSI_ERR_BAD_CMD;          /* not played */
	d->cycles++;
	d->cmd_done++;
	for (unsigned i = 0; i < sizeof(caps) / sizeof(caps[0]); i++) {
		struct welsi_res r;
		if (!(c->w0 & caps[i].flag))
			continue;
		if (d->res_count >= d->j_res_cap)
			return WELSI_ERR_RES_OVERFLOW; /* this capture is lost */
		memset(&r, 0, sizeof(r));
		r.kind = caps[i].kind;
		r.tag = c->tag;
		stub_result_data(c, r.kind, r.data);
		if (!d->ops.dma_write ||
		    d->ops.dma_write(d->ops.opaque,
				     d->j_res_addr + (uint64_t)WELSI_RES_BYTES * d->res_count,
				     &r, sizeof(r)))
			return WELSI_ERR_DMA;
		d->res_count++;
	}
	return 0;
}

uint64_t welsi_dev_step(welsi_dev_t *d, uint64_t max_clocks)
{
	uint64_t n = 0;
	while (n < max_clocks && (d->status & WELSI_STATUS_BUSY)) {
		uint32_t e;
		n++;
		d->job_clocks++;
		if (d->fifo_pos == d->fifo_n) {
			uint32_t left = d->j_prog_len - d->fetched;
			uint32_t k = left < FETCH_BURST ? left : FETCH_BURST;
			if (k == 0) {
				finish_job(d, 0);
				break;
			}
			/* one bus clock per burst */
			if (!d->ops.dma_read ||
			    d->ops.dma_read(d->ops.opaque,
					    d->j_prog_addr + (uint64_t)WELSI_CMD_BYTES * d->fetched,
					    d->fifo, (size_t)k * WELSI_CMD_BYTES)) {
				finish_job(d, WELSI_ERR_DMA);
				break;
			}
			d->fetched += k;
			d->fifo_n = k;
			d->fifo_pos = 0;
			continue;
		}
		e = play(d, &d->fifo[d->fifo_pos++]);
		if (e) {
			finish_job(d, e);
			break;
		}
		if (d->cmd_done == d->j_prog_len) {
			finish_job(d, 0);
			break;
		}
	}
	return n;
}

/* In-process convenience: local buffers stand in for host memory. */
struct local_bus {
	const uint8_t *prog;
	size_t prog_bytes;
	uint8_t *res;
	size_t res_bytes;
};

#define LOCAL_PROG_BASE 0x100000000ull
#define LOCAL_RES_BASE  0x200000000ull

static int local_read(void *o, uint64_t addr, void *buf, size_t len)
{
	struct local_bus *b = o;
	if (addr < LOCAL_PROG_BASE || addr - LOCAL_PROG_BASE + len > b->prog_bytes)
		return -1;
	memcpy(buf, b->prog + (addr - LOCAL_PROG_BASE), len);
	return 0;
}

static int local_write(void *o, uint64_t addr, const void *buf, size_t len)
{
	struct local_bus *b = o;
	if (addr < LOCAL_RES_BASE || addr - LOCAL_RES_BASE + len > b->res_bytes)
		return -1;
	memcpy(b->res + (addr - LOCAL_RES_BASE), buf, len);
	return 0;
}

static void local_irq(void *o, int level)
{
	(void)o;
	(void)level;
}

int welsi_dev_run_local(welsi_dev_t *d, const void *prog, uint32_t n,
			void *res, uint32_t cap, uint32_t *count, uint32_t *err)
{
	struct local_bus b = { prog, (size_t)n * WELSI_CMD_BYTES, res, (size_t)cap * WELSI_RES_BYTES };
	welsi_host_ops_t saved = d->ops;
	welsi_host_ops_t ops = { &b, local_read, local_write, local_irq };

	if ((n && !prog) || (cap && !res) || welsi_dev_busy(d))
		return -1;
	d->ops = ops;
	welsi_dev_mmio_write(d, WELSI_REG_ERR, 0xffffffffu);
	welsi_dev_mmio_write(d, WELSI_REG_IRQ_STATUS, 0xffffffffu);
	welsi_dev_mmio_write(d, WELSI_REG_PROG_ADDR_LO, (uint32_t)LOCAL_PROG_BASE);
	welsi_dev_mmio_write(d, WELSI_REG_PROG_ADDR_HI, (uint32_t)(LOCAL_PROG_BASE >> 32));
	welsi_dev_mmio_write(d, WELSI_REG_PROG_LEN, n);
	welsi_dev_mmio_write(d, WELSI_REG_RES_ADDR_LO, (uint32_t)LOCAL_RES_BASE);
	welsi_dev_mmio_write(d, WELSI_REG_RES_ADDR_HI, (uint32_t)(LOCAL_RES_BASE >> 32));
	welsi_dev_mmio_write(d, WELSI_REG_RES_CAP, cap);
	welsi_dev_mmio_write(d, WELSI_REG_CTRL, WELSI_CTRL_START);
	while (welsi_dev_busy(d))
		welsi_dev_step(d, 1u << 20);
	if (count)
		*count = d->res_count;
	if (err)
		*err = d->err;
	welsi_dev_mmio_write(d, WELSI_REG_IRQ_STATUS, 0xffffffffu);
	d->ops = saved;
	return 0;
}
