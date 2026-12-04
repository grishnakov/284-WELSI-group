// dev_model.h : the device model behind welsi_dev.h.
//
// struct welsi_dev is the model-independent part (host ops, interrupt line tracking,
// run_local). WelsiDev<V> wraps one Verilated build of pcie/rtl/welsi_dev_top.v (V is
// Vwelsi24 or Vwelsi16) and is the PCIe hard-IP stand-in: it turns BAR0 accesses into
// register-bus cycles, serves the RTL's DMA requests through the host ops and reports
// interrupt line changes, and limits the DMA data per bus clock to what the modelled
// PCIe link carries (link_model.h, device.md 7). Everything else is RTL.
#ifndef WELSI_DEV_MODEL_H
#define WELSI_DEV_MODEL_H

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "link_model.h"
#include "welsi_dev.h"
#include "welsi_hw.h"

struct welsi_dev {
  explicit welsi_dev(const welsi_host_ops_t *ops) {
    if (ops) ops_ = *ops;
    else std::memset(&ops_, 0, sizeof ops_);
  }
  virtual ~welsi_dev() {}

  virtual uint32_t mmio_read(uint32_t off) = 0;
  virtual void     mmio_write(uint32_t off, uint32_t val) = 0;
  virtual int      busy() const = 0;
  virtual uint64_t step(uint64_t max_clocks) = 0;
  virtual int      psum_bw() const = 0;
  virtual uint64_t bus_clocks() const = 0;   // bus clocks since create (statistics)
  virtual int      set_link(int gen, int width) = 0;
  virtual int      set_clk_hz(uint32_t hz) = 0;

  int run_local(const void *prog, uint32_t n, void *res, uint32_t cap,
                uint32_t *count, uint32_t *err);

 protected:
  int host_dma_read(uint64_t addr, void *buf, size_t len) {
    return ops_.dma_read ? ops_.dma_read(ops_.opaque, addr, buf, len) : -1;
  }
  int host_dma_write(uint64_t addr, const void *buf, size_t len) {
    return ops_.dma_write ? ops_.dma_write(ops_.opaque, addr, buf, len) : -1;
  }
  // The RTL's irq output after a clock; calls ops.irq only on a change.
  void irq_line(int level) {
    level_ = level;
    if (level != reported_) {
      reported_ = level;
      if (ops_.irq) ops_.irq(ops_.opaque, level);
    }
  }

  welsi_host_ops_t ops_;
  int level_ = 0;      // current line level
  int reported_ = 0;   // level last reported through ops_.irq
};

// One Verilated top. Inputs are set while the bus clock is low, then one rising and
// one falling edge are evaluated. The clock gate's latch is transparent while clk is
// low, so after changing an input that feeds the gate enable (the register bus: a
// SOFT_RESET write blocks the entry of that cycle) the model is evaluated once more
// with clk low before the rising edge.
template <class V>
class WelsiDev : public welsi_dev {
 public:
  WelsiDev(const welsi_host_ops_t *ops, int psum_bw)
      : welsi_dev(ops), psum_bw_(psum_bw), ctx_(new VerilatedContext) {
    ctx_->debug(0);
    ctx_->randReset(0);              // power-on state: every register and SRAM word 0
    top_.reset(new V(ctx_.get(), "welsi"));
    V &t = *top_;
    t.clk = 0;
    t.rst = 1;
    t.csr_wr = 0;
    t.csr_rd = 0;
    t.csr_addr = 0;
    t.csr_wdata = 0;
    t.dmar_ack = 0;
    t.dmar_valid = 0;
    t.dmar_last = 0;
    t.dmar_err = 0;
    t.dmaw_ack = 0;
    t.dmaw_err = 0;
    t.clk_hz = WELSI_CLK_HZ_DEFAULT;
    link_.configure(4, 4, WELSI_CLK_HZ_DEFAULT);
    t.eval();
    for (int i = 0; i < 4; i++) tick();
    t.rst = 0;
    t.eval();
    tick();
  }
  ~WelsiDev() override { top_->final(); }

  int psum_bw() const override { return psum_bw_; }
  uint64_t bus_clocks() const override { return clocks_; }

  int busy() const override { return top_->active || rd_have_; }

  int set_link(int gen, int width) override {
    if (!LinkModel::valid(gen, width)) return -1;
    link_.configure(gen, width, link_.clk_hz);
    return 0;
  }

  int set_clk_hz(uint32_t hz) override {
    if (hz == 0) return -1;
    link_.configure(link_.gen, link_.width, hz);
    top_->clk_hz = hz;
    top_->eval();
    return 0;
  }

  uint64_t step(uint64_t max_clocks) override {
    uint64_t n = 0;
    while (n < max_clocks && busy()) {
      tick();
      n++;
    }
    return n;
  }

  uint32_t mmio_read(uint32_t off) override {
    if ((off & 3) || off >= WELSI_BAR0_SIZE) return 0;
    V &t = *top_;
    t.csr_rd = 1;
    t.csr_addr = off;
    t.eval();
    uint32_t v = t.csr_rdata;
    tick();                          // the read cycle (CYCLES_HI is latched at its edge)
    t.csr_rd = 0;
    return v;
  }

  void mmio_write(uint32_t off, uint32_t val) override {
    if ((off & 3) || off >= WELSI_BAR0_SIZE) return;
    V &t = *top_;
    t.csr_wr = 1;
    t.csr_addr = off;
    t.csr_wdata = val;
    t.eval();                        // gate enable sees the write (clk low)
    tick();
    t.csr_wr = 0;
    t.csr_wdata = 0;
    t.eval();
  }

 private:
  // One bus clock. The DMA responses for this cycle are computed from the outputs
  // left by the previous edge, so the RTL samples them at this cycle's rising edge.
  // The link budgets are refilled first; a beat or a write that the budget does not cover
  // waits for a later clock (the RTL holds dmaw_req, and takes read beats when they come).
  void tick() {
    V &t = *top_;
    link_.refill();
    t.dmar_ack = 0;
    t.dmar_valid = 0;
    t.dmar_last = 0;
    t.dmar_err = 0;
    if (rd_have_ && (rd_err_ || link_.take(link_.down, WELSI_CMD_BYTES))) {
      t.dmar_valid = 1;              // deliver one beat of the accepted read
      if (rd_err_) {
        t.dmar_err = 1;
        t.dmar_last = 1;
        rd_have_ = false;
      } else {
        const uint8_t *p = &rd_buf_[size_t(rd_idx_) * WELSI_CMD_BYTES];
        for (int i = 0; i < 4; i++) {
          uint32_t w;
          std::memcpy(&w, p + 4 * i, 4);
          t.dmar_data[i] = w;
        }
        rd_idx_++;
        if (rd_idx_ == rd_beats_) {
          t.dmar_last = 1;
          rd_have_ = false;
        }
      }
    } else if (!rd_have_ && t.dmar_req) {   // accept a request: one dma_read for the burst
      rd_beats_ = t.dmar_len;
      rd_idx_ = 0;
      rd_buf_.resize(size_t(rd_beats_) * WELSI_CMD_BYTES);
      rd_err_ = host_dma_read(t.dmar_addr, rd_buf_.data(), rd_buf_.size()) != 0;
      rd_have_ = rd_beats_ != 0 || rd_err_;
      t.dmar_ack = 1;
    }
    t.dmaw_ack = 0;
    t.dmaw_err = 0;
    if (t.dmaw_req && link_.take(link_.up, WELSI_RES_BYTES)) {   // one result entry per write
      uint8_t b[WELSI_RES_BYTES];
      for (int i = 0; i < 8; i++) {
        uint32_t w = t.dmaw_data[i];
        std::memcpy(b + 4 * i, &w, 4);
      }
      t.dmaw_err = host_dma_write(t.dmaw_addr, b, sizeof b) != 0;
      t.dmaw_ack = 1;
    }
    t.clk = 1;
    t.eval();
    t.clk = 0;
    t.eval();
    clocks_++;
    if (t.active && !was_active_) link_.fill();   // a job starts: the link was idle
    was_active_ = t.active;
    irq_line(t.irq);
  }

  int psum_bw_;
  std::unique_ptr<VerilatedContext> ctx_;
  std::unique_ptr<V> top_;
  uint64_t clocks_ = 0;
  LinkModel link_;
  bool was_active_ = false;
  std::vector<uint8_t> rd_buf_;
  uint32_t rd_beats_ = 0, rd_idx_ = 0;
  bool rd_have_ = false, rd_err_ = false;
};

// Factories, one per Verilated build (model.cpp). welsi_dev.cpp picks one.
welsi_dev *welsi_make_dev24(const welsi_host_ops_t *ops);
welsi_dev *welsi_make_dev16(const welsi_host_ops_t *ops);

extern "C" {
// Like welsi_dev_create, for a given psum_bw (16 or 24). NULL if this library does
// not contain that build (libwelsidev.so: 24 only; libwelsidev16.so: 16 only).
welsi_dev_t *welsi_dev_create_bw(const welsi_host_ops_t *ops, int psum_bw);
// Bus clocks since create (diagnostics: welsi-play's simulation speed).
uint64_t welsi_dev_bus_clocks(welsi_dev_t *dev);
}

#endif
