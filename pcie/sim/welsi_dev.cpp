// welsi_dev.cpp : C API of the device model (pcie/include/welsi_dev.h).
//
// Built with WELSI_HAVE_24 and / or WELSI_HAVE_16 (which Verilated builds are linked
// in) and WELSI_DEFAULT_BW (what welsi_dev_create gives): libwelsidev.so = 24,
// libwelsidev16.so = 16, welsi-play = both.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

#include "verilated.h"
#include "dev_model.h"

#ifndef WELSI_DEFAULT_BW
#define WELSI_DEFAULT_BW 24
#endif

#define API extern "C" __attribute__((visibility("default")))

// $WELSI_LINK (e.g. gen1x1, none) and $WELSI_CLK_HZ, read at create time, so that every
// embedder (welsi-vfu, welsi-play, Python) can be overridden without a new option. A bad
// value is reported on stderr and ignored. Explicit welsi_dev_set_* calls come after this.
static void apply_env(welsi_dev *d) {
  const char *hz = std::getenv("WELSI_CLK_HZ");
  if (hz && *hz) {
    char *e;
    double v = std::strtod(hz, &e);     // 74000000, 74e6
    if (*e || v < 1 || v > 4294967295.0 || d->set_clk_hz(uint32_t(v + 0.5)) != 0)
      std::fprintf(stderr, "libwelsidev: ignoring WELSI_CLK_HZ=%s (1 .. 4294967295 Hz)\n", hz);
  }
  const char *ln = std::getenv("WELSI_LINK");
  if (ln && *ln) {
    int g, w;
    if (welsi_parse_link(ln, &g, &w) != 0 || d->set_link(g, w) != 0)
      std::fprintf(stderr, "libwelsidev: ignoring WELSI_LINK=%s (gen1..5 x 1|2|4|8|16, or none)\n", ln);
  }
}

API welsi_dev_t *welsi_dev_create_bw(const welsi_host_ops_t *ops, int psum_bw) {
  welsi_dev *d = nullptr;
  try {
#ifdef WELSI_HAVE_24
    if (psum_bw == 24) d = welsi_make_dev24(ops);
#endif
#ifdef WELSI_HAVE_16
    if (psum_bw == 16) d = welsi_make_dev16(ops);
#endif
  } catch (const std::bad_alloc &) {
  }
  (void)ops;
  (void)psum_bw;
  if (d) apply_env(d);
  return d;
}

API welsi_dev_t *welsi_dev_create(const welsi_host_ops_t *ops) {
  return welsi_dev_create_bw(ops, WELSI_DEFAULT_BW);
}

API void welsi_dev_destroy(welsi_dev_t *dev) { delete dev; }

API uint32_t welsi_dev_mmio_read(welsi_dev_t *dev, uint32_t off) {
  return dev ? dev->mmio_read(off) : 0;
}

API void welsi_dev_mmio_write(welsi_dev_t *dev, uint32_t off, uint32_t val) {
  if (dev) dev->mmio_write(off, val);
}

API int welsi_dev_busy(welsi_dev_t *dev) { return dev ? dev->busy() : 0; }

API uint64_t welsi_dev_step(welsi_dev_t *dev, uint64_t max_clocks) {
  return dev ? dev->step(max_clocks) : 0;
}

API uint64_t welsi_dev_bus_clocks(welsi_dev_t *dev) { return dev ? dev->bus_clocks() : 0; }

API int welsi_dev_set_link(welsi_dev_t *dev, int gen, int width) {
  return dev ? dev->set_link(gen, width) : -1;
}

API int welsi_dev_set_clk_hz(welsi_dev_t *dev, uint32_t hz) {
  return dev ? dev->set_clk_hz(hz) : -1;
}

API int welsi_dev_run_local(welsi_dev_t *dev, const void *prog, uint32_t n, void *res,
                            uint32_t cap, uint32_t *count, uint32_t *err) {
  if (!dev) return -1;
  return dev->run_local(prog, n, res, cap, count, err);
}

// ---------------------------------------------------------------- run_local
namespace {
// Bus addresses of the two local buffers. Anything else is a failed DMA.
const uint64_t kProgBase = 0x0000100000000000ull;
const uint64_t kResBase  = 0x0000200000000000ull;

struct LocalBufs {
  const uint8_t *prog;
  size_t prog_len;
  uint8_t *res;
  size_t res_len;
};

bool in_range(uint64_t addr, size_t len, uint64_t base, size_t size) {
  return addr >= base && addr - base <= size && len <= size - (addr - base);
}

int local_read(void *opaque, uint64_t addr, void *buf, size_t len) {
  const LocalBufs *b = static_cast<const LocalBufs *>(opaque);
  if (!in_range(addr, len, kProgBase, b->prog_len)) return -1;
  std::memcpy(buf, b->prog + (addr - kProgBase), len);
  return 0;
}

int local_write(void *opaque, uint64_t addr, const void *buf, size_t len) {
  const LocalBufs *b = static_cast<const LocalBufs *>(opaque);
  if (!in_range(addr, len, kResBase, b->res_len)) return -1;
  std::memcpy(b->res + (addr - kResBase), buf, len);
  return 0;
}

void local_irq(void *, int) {}
}  // namespace

int welsi_dev::run_local(const void *prog, uint32_t n, void *res, uint32_t cap,
                         uint32_t *count, uint32_t *err) {
  if ((n && !prog) || (cap && !res) || busy()) return -1;
  if (mmio_read(WELSI_REG_STATUS) & WELSI_STATUS_BUSY) return -1;

  LocalBufs bufs = {static_cast<const uint8_t *>(prog), size_t(n) * WELSI_CMD_BYTES,
                    static_cast<uint8_t *>(res), size_t(cap) * WELSI_RES_BYTES};
  welsi_host_ops_t saved = ops_;
  int saved_reported = reported_;
  ops_.opaque = &bufs;
  ops_.dma_read = local_read;
  ops_.dma_write = local_write;
  ops_.irq = local_irq;

  mmio_write(WELSI_REG_ERR, 0xF);                  // ERR is sticky: report this job's only
  mmio_write(WELSI_REG_PROG_ADDR_LO, uint32_t(kProgBase));
  mmio_write(WELSI_REG_PROG_ADDR_HI, uint32_t(kProgBase >> 32));
  mmio_write(WELSI_REG_PROG_LEN, n);
  mmio_write(WELSI_REG_RES_ADDR_LO, uint32_t(kResBase));
  mmio_write(WELSI_REG_RES_ADDR_HI, uint32_t(kResBase >> 32));
  mmio_write(WELSI_REG_RES_CAP, cap);
  uint32_t ctrl = mmio_read(WELSI_REG_CTRL) & WELSI_CTRL_IRQ_EN;
  mmio_write(WELSI_REG_CTRL, ctrl | WELSI_CTRL_START);
  while (busy()) step(1u << 20);

  if (count) *count = mmio_read(WELSI_REG_RES_COUNT);
  if (err) *err = mmio_read(WELSI_REG_ERR);

  ops_ = saved;
  reported_ = saved_reported;
  irq_line(level_);                                 // tell the real host about a change
  return 0;
}
