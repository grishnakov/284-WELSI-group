/* welsi_dev.h : C API of the device model (libwelsidev).
 *
 * The model is the Verilated device RTL (pcie/rtl/welsi_dev_top.v: registers, DMA
 * state machines, sequencer, clock gate, corelet, SRAMs, capture) plus a behavioural
 * stand-in for the PCIe hard IP: MMIO in, DMA requests out, one interrupt line out.
 *
 * Two users:
 *   pcie/server  the vfio-user server that QEMU attaches as a PCI device
 *   pcie/python  SimTransport, which loads the library with ctypes (no QEMU)
 *
 * Not thread safe: call everything for one device from one thread, or lock outside.
 */
#ifndef WELSI_DEV_H
#define WELSI_DEV_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct welsi_dev welsi_dev_t;

/* Host side of the bus, supplied by the embedder. addr is a bus (guest physical /
 * IOVA) address. dma_read / dma_write return 0 on success; anything else makes the
 * device set ERR_DMA and stop the job. irq(level) is called when the interrupt line
 * changes: 1 when it rises (send the MSI), 0 when it falls. */
typedef struct {
	void *opaque;
	int  (*dma_read)(void *opaque, uint64_t addr, void *buf, size_t len);
	int  (*dma_write)(void *opaque, uint64_t addr, const void *buf, size_t len);
	void (*irq)(void *opaque, int level);
} welsi_host_ops_t;

welsi_dev_t *welsi_dev_create(const welsi_host_ops_t *ops);
void         welsi_dev_destroy(welsi_dev_t *dev);

/* The same with a chosen partial-sum width. Each library is built for one width
 * (libwelsidev.so 24, libwelsidev16.so 16) and returns NULL for any other. */
welsi_dev_t *welsi_dev_create_bw(const welsi_host_ops_t *ops, int psum_bw);

/* Bus clocks advanced since creation (the core clock count is the CYCLES register). */
uint64_t     welsi_dev_bus_clocks(welsi_dev_t *dev);

/* The modelled PCIe link (pcie/docs/device.md section 7). gen 1..5, width 1, 2, 4, 8 or
 * 16; gen 0 = no limit (DMA data moves in zero time, as before v1.1). Limits how many
 * bytes the DMA paths move per bus clock, in each direction. Default: Gen4 x4.
 * Call before the first job, or between jobs. Returns 0, or -1 for a bad value. */
int      welsi_dev_set_link(welsi_dev_t *dev, int gen, int width);

/* The bus clock frequency reported in CLK_HZ and used to turn link bytes per second
 * into bytes per bus clock. Default WELSI_CLK_HZ_DEFAULT. */
int      welsi_dev_set_clk_hz(welsi_dev_t *dev, uint32_t hz);

/* BAR0 access. off is a byte offset, a multiple of 4, below WELSI_BAR0_SIZE.
 * Valid at any time, also while a job runs. */
uint32_t welsi_dev_mmio_read(welsi_dev_t *dev, uint32_t off);
void     welsi_dev_mmio_write(welsi_dev_t *dev, uint32_t off, uint32_t val);

/* 1 while the device has work that needs clocks (a job is running). */
int      welsi_dev_busy(welsi_dev_t *dev);

/* Advance the bus clock by at most max_clocks, stopping early once the device is
 * idle. Returns the number of clocks advanced. Callbacks run from inside this call. */
uint64_t welsi_dev_step(welsi_dev_t *dev, uint64_t max_clocks);

/* Convenience for in-process use: run one job from local buffers through the same
 * register and DMA path, to completion. prog is n entries of struct welsi_cmd, res has
 * room for cap entries of struct welsi_res. *count receives RES_COUNT, *err receives
 * ERR. Returns 0 if the job ran (check *err), -1 on a usage error. Temporarily replaces
 * the host ops; do not mix with a job started through the registers. */
int      welsi_dev_run_local(welsi_dev_t *dev, const void *prog, uint32_t n,
                             void *res, uint32_t cap, uint32_t *count, uint32_t *err);

#ifdef __cplusplus
}
#endif

#endif /* WELSI_DEV_H */
