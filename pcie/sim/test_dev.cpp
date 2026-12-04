// test_dev.cpp : behaviour tests of the device (registers, jobs, DMA, errors, interrupt).
//
//   test_dev PSUM_BW prog.bin res.bin
//
// prog.bin / res.bin are a translated program and the results it produces as one job
// (welsi-play --dump-bin / --dump-res, test.sh makes them). Every test drives the device
// only through welsi_dev.h, as the vfio-user server does, with a host model that can fail
// DMA accesses on request. Prints one line per test and exits 1 if any failed.
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "welsi_dev.h"
#include "welsi_hw.h"

extern "C" welsi_dev_t *welsi_dev_create_bw(const welsi_host_ops_t *ops, int psum_bw);
extern "C" uint64_t welsi_dev_bus_clocks(welsi_dev_t *dev);

namespace {

const uint64_t PB = 0x0000000123400000ull;     // bus address of the program
const uint64_t RB = 0x0000007000000000ull;     // bus address of the result buffer

int g_fail = 0, g_checks = 0;
std::string g_test;
#define CHECK(c) check_((c), #c, __LINE__)
void check_(bool ok, const char *what, int line) {
  g_checks++;
  if (!ok) {
    g_fail++;
    std::printf("  FAILED %s: %s (test_dev.cpp:%d)\n", g_test.c_str(), what, line);
  }
}

struct Host {
  std::vector<welsi_cmd> prog;
  std::vector<welsi_res> res;
  std::vector<int> edges;               // irq levels as reported
  int level = 0;
  uint64_t reads = 0, writes = 0, write_attempts = 0;
  uint64_t fail_read_from = UINT64_MAX;   // fail reads that touch this entry or later
  uint64_t fail_write_at = UINT64_MAX;    // fail the n-th write attempt (0-based) and after
  bool bad_access = false;
};

int h_read(void *o, uint64_t a, void *buf, size_t len) {
  Host *h = static_cast<Host *>(o);
  size_t size = h->prog.size() * 16;
  if (a < PB || a - PB > size || len > size - (a - PB) || len % 16) { h->bad_access = true; return -1; }
  if ((a - PB + len) / 16 > h->fail_read_from) return -1;
  std::memcpy(buf, reinterpret_cast<uint8_t *>(h->prog.data()) + (a - PB), len);
  h->reads++;
  return 0;
}

int h_write(void *o, uint64_t a, const void *buf, size_t len) {
  Host *h = static_cast<Host *>(o);
  uint64_t n = h->write_attempts++;
  size_t size = h->res.size() * 32;
  if (a < RB || a - RB > size || len > size - (a - RB) || len != 32) { h->bad_access = true; return -1; }
  if (n >= h->fail_write_at) return -1;
  std::memcpy(reinterpret_cast<uint8_t *>(h->res.data()) + (a - RB), buf, len);
  h->writes++;
  return 0;
}

void h_irq(void *o, int level) {
  Host *h = static_cast<Host *>(o);
  if (level == h->level) h->bad_access = true;   // calls must be changes
  h->level = level;
  h->edges.push_back(level);
}

int caps_of(const welsi_cmd &c) { return __builtin_popcountll(c.w0 & WELSI_CMD_CAP_MASK); }

struct Fixture {
  int bw;
  std::vector<welsi_cmd> prog;
  std::vector<welsi_res> ref;
};
Fixture F;

struct Dev {
  Host h;
  welsi_host_ops_t ops;
  welsi_dev_t *d;
  explicit Dev(int bw = F.bw) {
    h.prog = F.prog;
    h.res.assign(F.ref.size() + 8, welsi_res{});
    ops = {&h, h_read, h_write, h_irq};
    d = welsi_dev_create_bw(&ops, bw);
  }
  ~Dev() { welsi_dev_destroy(d); }
  uint32_t rd(uint32_t off) { return welsi_dev_mmio_read(d, off); }
  void wr(uint32_t off, uint32_t v) { welsi_dev_mmio_write(d, off, v); }
  void setup(uint64_t first, uint64_t n, uint64_t res_first, uint32_t cap) {
    uint64_t pa = PB + 16 * first, ra = RB + 32 * res_first;
    wr(WELSI_REG_PROG_ADDR_LO, uint32_t(pa));
    wr(WELSI_REG_PROG_ADDR_HI, uint32_t(pa >> 32));
    wr(WELSI_REG_PROG_LEN, uint32_t(n));
    wr(WELSI_REG_RES_ADDR_LO, uint32_t(ra));
    wr(WELSI_REG_RES_ADDR_HI, uint32_t(ra >> 32));
    wr(WELSI_REG_RES_CAP, cap);
  }
  void start(bool irq_en = true) {
    wr(WELSI_REG_CTRL, WELSI_CTRL_START | (irq_en ? WELSI_CTRL_IRQ_EN : 0));
  }
  void finish() {
    while (welsi_dev_busy(d)) welsi_dev_step(d, 1 << 20);
  }
  // one job [first, first+n) with results at res_first; returns RES_COUNT
  uint32_t job(uint64_t first, uint64_t n, uint64_t res_first, uint32_t cap, bool irq_en = true) {
    setup(first, n, res_first, cap);
    start(irq_en);
    finish();
    return rd(WELSI_REG_RES_COUNT);
  }
  uint64_t cycles() {
    uint64_t lo = rd(WELSI_REG_CYCLES_LO);
    return lo | (uint64_t(rd(WELSI_REG_CYCLES_HI)) << 32);
  }
  uint64_t job_clocks() {
    uint64_t lo = rd(WELSI_REG_JOB_CLOCKS_LO);
    return lo | (uint64_t(rd(WELSI_REG_JOB_CLOCKS_HI)) << 32);
  }
  bool results_match(size_t count, size_t ref_first = 0) {
    if (ref_first + count > F.ref.size()) return false;
    return std::memcmp(h.res.data(), F.ref.data() + ref_first, count * 32) == 0;
  }
};

uint32_t caps_in(uint64_t b, uint64_t e) {
  uint32_t n = 0;
  for (uint64_t k = b; k < e; k++) n += caps_of(F.prog[k]);
  return n;
}

void run_test(const char *name, const std::function<void()> &fn) {
  g_test = name;
  int before = g_fail;
  fn();
  std::printf("%-40s %s\n", name, g_fail == before ? "PASS" : "FAIL");
}

// ---------------------------------------------------------------- tests
void t_identity() {
  Dev x;
  CHECK(x.d != nullptr);
  CHECK(x.rd(WELSI_REG_ID) == WELSI_ID_VALUE);
  CHECK(x.rd(WELSI_REG_VERSION) == WELSI_VERSION_VALUE);
  uint32_t caps = x.rd(WELSI_REG_CAPS);
  CHECK((caps & 0xff) == 8 && ((caps >> 8) & 0xff) == 8);
  CHECK(((caps >> 16) & 0xff) == uint32_t(F.bw) && (caps >> 24) == 4);
  CHECK(x.rd(WELSI_REG_CTRL) == 0 && x.rd(WELSI_REG_STATUS) == 0 && x.rd(WELSI_REG_ERR) == 0);
  CHECK(x.rd(0xffc) == 0);                     // unmapped
  CHECK(welsi_dev_busy(x.d) == 0);
  CHECK(welsi_dev_step(x.d, 1000) == 0);       // idle: no clocks burnt
  x.wr(WELSI_REG_PROG_LEN, 0x12345678);
  x.wr(WELSI_REG_RES_ADDR_HI, 0xabcdef01);
  CHECK(x.rd(WELSI_REG_PROG_LEN) == 0x12345678 && x.rd(WELSI_REG_RES_ADDR_HI) == 0xabcdef01);
  x.wr(WELSI_REG_STATUS, 0xffffffff);          // RO
  x.wr(WELSI_REG_CYCLES_LO, 0xffffffff);
  CHECK(x.rd(WELSI_REG_STATUS) == 0 && x.cycles() == 0);
  CHECK(x.h.edges.empty() && x.h.reads == 0 && x.h.writes == 0);
  welsi_dev_t *def = welsi_dev_create(nullptr);   // the default build is psum_bw 24
  CHECK(def && ((welsi_dev_mmio_read(def, WELSI_REG_CAPS) >> 16) & 0xff) == 24);
  welsi_dev_destroy(def);
}

void t_one_job() {
  Dev x;
  size_t n = F.prog.size();
  uint32_t cnt = x.job(0, n, 0, uint32_t(F.ref.size()));
  CHECK(cnt == F.ref.size());
  CHECK(x.results_match(F.ref.size()));
  CHECK(x.rd(WELSI_REG_STATUS) == WELSI_STATUS_DONE ||
        (x.rd(WELSI_REG_STATUS) & ~(WELSI_STATUS_MODE_ERR | WELSI_STATUS_OFIFO_VALID)) == WELSI_STATUS_DONE);
  CHECK(x.rd(WELSI_REG_CMD_DONE) == n);
  CHECK(x.cycles() == n);
  CHECK((x.rd(WELSI_REG_ERR) & ~WELSI_ERR_MODE) == 0);
  CHECK(x.h.edges == std::vector<int>({1}));
  CHECK(!x.h.bad_access);
}

void t_splits() {
  size_t n = F.prog.size();
  for (int seed = 1; seed <= 6; seed++) {
    Dev x;
    std::mt19937 rng(seed);
    size_t b = 0, r = 0, jobs = 0;
    size_t maxlen = seed <= 3 ? 7 : 400;      // many tiny jobs, then medium ones
    while (b < n) {
      size_t len = std::min(n - b, size_t(1 + rng() % maxlen));
      uint32_t cap = caps_in(b, b + len);
      uint32_t cnt = x.job(b, len, r, cap);
      CHECK(cnt == cap);
      CHECK(x.rd(WELSI_REG_CMD_DONE) == len);
      x.wr(WELSI_REG_IRQ_STATUS, WELSI_IRQ_DONE);
      b += len;
      r += cnt;
      jobs++;
    }
    CHECK(r == F.ref.size());
    CHECK(x.results_match(F.ref.size()));
    CHECK(x.cycles() == n);                    // CYCLES runs across jobs
    CHECK(x.h.edges.size() == 2 * jobs);
    CHECK(!x.h.bad_access);
  }
  Dev x;                                       // one entry per job, the first 400 entries
  size_t r = 0;
  for (size_t k = 0; k < std::min<size_t>(400, n); k++) {
    r += x.job(k, 1, r, caps_of(F.prog[k]));
    x.wr(WELSI_REG_IRQ_STATUS, 1);
  }
  CHECK(x.results_match(r));
}

void t_back_to_back() {
  // two jobs split in the middle of the program: the core keeps its state (PE weights,
  // FIFOs, SFU, SRAMs) across the gap, and the gap is long (the host idles in between)
  size_t n = F.prog.size(), k = n / 2;
  Dev x;
  uint32_t c1 = x.job(0, k, 0, caps_in(0, k));
  for (int i = 0; i < 50; i++) x.rd(WELSI_REG_STATUS);        // idle bus clocks
  welsi_dev_step(x.d, 100000);
  uint32_t c2 = x.job(k, n - k, c1, caps_in(k, n));
  CHECK(c1 + c2 == F.ref.size());
  CHECK(x.results_match(F.ref.size()));
  CHECK(x.cycles() == n);
}

void t_prog_len_0() {
  Dev x;
  x.setup(0, 0, 0, 0);
  x.start(true);
  CHECK(x.rd(WELSI_REG_STATUS) == WELSI_STATUS_DONE);  // finished at once: never busy
  CHECK(welsi_dev_busy(x.d) == 0);
  CHECK(x.rd(WELSI_REG_IRQ_STATUS) == WELSI_IRQ_DONE);
  CHECK(x.h.edges == std::vector<int>({1}));
  CHECK(x.rd(WELSI_REG_CMD_DONE) == 0 && x.rd(WELSI_REG_RES_COUNT) == 0 && x.cycles() == 0);
  CHECK(x.h.reads == 0 && x.h.writes == 0);
}

void t_res_overflow() {
  size_t n = F.prog.size();
  // (a) the buffer is full when an entry with one capture arrives
  size_t e1 = SIZE_MAX, seen = 0, e2 = SIZE_MAX;
  for (size_t k = 0; k < n; k++) {
    if (caps_of(F.prog[k]) == 1 && ++seen == 3 && e1 == SIZE_MAX) e1 = k;
    if (caps_of(F.prog[k]) >= 2 && e2 == SIZE_MAX) e2 = k;
  }
  CHECK(e1 != SIZE_MAX);
  if (e1 != SIZE_MAX) {
    Dev x;
    uint32_t cap = caps_in(0, e1);
    uint32_t cnt = x.job(0, n, 0, cap);
    CHECK(x.rd(WELSI_REG_ERR) & WELSI_ERR_RES_OVERFLOW);
    CHECK(x.rd(WELSI_REG_STATUS) & WELSI_STATUS_ERROR);
    CHECK(x.rd(WELSI_REG_STATUS) & WELSI_STATUS_DONE);
    CHECK(cnt == cap && x.results_match(cnt));
    CHECK(x.rd(WELSI_REG_CMD_DONE) == e1 + 1);  // the entry is played, its capture lost
    CHECK(x.h.edges == std::vector<int>({1}));
  }
  // (b) an entry with several captures and room for only the first of them
  if (e2 != SIZE_MAX) {
    Dev x;
    uint32_t cap = caps_in(0, e2) + 1;
    uint32_t cnt = x.job(0, n, 0, cap);
    CHECK(x.rd(WELSI_REG_ERR) & WELSI_ERR_RES_OVERFLOW);
    CHECK(cnt == cap && x.results_match(cnt));
    CHECK(x.rd(WELSI_REG_CMD_DONE) == e2 + 1);
  } else {
    std::printf("  note: no entry with two captures in this program; (b) skipped\n");
  }
  // (d) synthetic: one idle entry with all five capture flags, room for two: SFP and XD
  //     are written (result order), XQ / PQ / STAT are lost, the entry is played
  {
    Dev x;
    const uint64_t idle = (1ull << 19) | (1ull << 18) | (1ull << 32) | (1ull << 31);
    x.h.prog.assign(3, welsi_cmd{idle, 0, 0});
    x.h.prog[1] = welsi_cmd{idle | WELSI_CMD_CAP_MASK, 0, 11};
    x.h.prog[2] = welsi_cmd{idle | WELSI_CMD_CAP_SFP, 0, 12};
    x.h.res.assign(8, welsi_res{});
    uint32_t cnt = x.job(0, 3, 0, 2);
    CHECK(cnt == 2 && x.rd(WELSI_REG_ERR) == WELSI_ERR_RES_OVERFLOW);
    CHECK(x.h.res[0].kind == WELSI_RES_SFP && x.h.res[0].tag == 11);
    CHECK(x.h.res[1].kind == WELSI_RES_XD && x.h.res[1].tag == 11);
    CHECK(x.h.res[2].kind == 0);
    CHECK(x.rd(WELSI_REG_CMD_DONE) == 2 && x.cycles() == 2);
  }
  // (c) RES_CAP = 0
  {
    Dev x;
    size_t first = 0;
    while (first < n && caps_of(F.prog[first]) == 0) first++;
    uint32_t cnt = x.job(0, n, 0, 0);
    CHECK(cnt == 0 && x.h.writes == 0);
    CHECK(x.rd(WELSI_REG_ERR) == WELSI_ERR_RES_OVERFLOW);
    CHECK(x.rd(WELSI_REG_CMD_DONE) == first + 1);
  }
}

void t_bad_cmd() {
  size_t n = F.prog.size();
  const int bits[] = {43, 47, 54, 63};
  for (int bi = 0; bi < 4; bi++) {
    size_t k = bi == 0 ? 0 : n / (bi + 1);
    Dev x;
    x.h.prog[k].w0 |= 1ull << bits[bi];
    uint32_t cnt = x.job(0, n, 0, uint32_t(F.ref.size()));
    CHECK(x.rd(WELSI_REG_ERR) == WELSI_ERR_BAD_CMD);
    CHECK(x.rd(WELSI_REG_CMD_DONE) == k);       // the bad entry is not played
    CHECK(x.cycles() == k);
    CHECK(cnt == caps_in(0, k) && x.results_match(cnt));
    CHECK(x.rd(WELSI_REG_STATUS) & WELSI_STATUS_DONE);
    CHECK(x.h.edges == std::vector<int>({1}));
  }
  {
    Dev x;                                      // the reserved bits of the whole word
    x.h.prog[0].w0 = WELSI_CMD_RSVD_MASK;
    x.job(0, n, 0, 8);
    CHECK(x.rd(WELSI_REG_ERR) == WELSI_ERR_BAD_CMD && x.rd(WELSI_REG_CMD_DONE) == 0);
  }
  {
    Dev x;                                      // every legal bit set is accepted
    x.h.prog.assign(1, welsi_cmd{~WELSI_CMD_RSVD_MASK, 0xffffffffu, 7});
    x.h.res.assign(8, welsi_res{});
    uint32_t cnt = x.job(0, 1, 0, 5);
    CHECK(x.rd(WELSI_REG_ERR) == 0 && cnt == 5 && x.rd(WELSI_REG_CMD_DONE) == 1);
    const uint8_t kinds[] = {WELSI_RES_SFP, WELSI_RES_XD, WELSI_RES_XQ, WELSI_RES_PQ, WELSI_RES_STAT};
    for (int i = 0; i < 5; i++) CHECK(x.h.res[i].kind == kinds[i] && x.h.res[i].tag == 7);
  }
}

void t_dma_errors() {
  size_t n = F.prog.size();
  {
    Dev x;                                      // a read that covers entry k fails
    size_t k = n / 2;
    x.h.fail_read_from = k;
    uint32_t cnt = x.job(0, n, 0, uint32_t(F.ref.size()));
    uint32_t done = x.rd(WELSI_REG_CMD_DONE);
    CHECK(x.rd(WELSI_REG_ERR) == WELSI_ERR_DMA);
    CHECK(done <= k && done + 100 >= k);        // stopped near the failed burst
    CHECK(cnt == caps_in(0, done) && x.results_match(cnt));
    CHECK(x.rd(WELSI_REG_STATUS) & WELSI_STATUS_DONE);
    CHECK(x.h.edges == std::vector<int>({1}));
    CHECK(welsi_dev_busy(x.d) == 0);
  }
  {
    Dev x;                                      // the very first read fails
    x.h.fail_read_from = 0;
    uint32_t cnt = x.job(0, n, 0, uint32_t(F.ref.size()));
    CHECK(x.rd(WELSI_REG_ERR) == WELSI_ERR_DMA && cnt == 0 && x.rd(WELSI_REG_CMD_DONE) == 0);
  }
  if (F.ref.size() >= 12) {
    Dev x;                                      // the 10th result write fails
    x.h.fail_write_at = 9;
    uint32_t cnt = x.job(0, n, 0, uint32_t(F.ref.size()));
    CHECK(x.rd(WELSI_REG_ERR) == WELSI_ERR_DMA);
    CHECK(cnt == 9 && x.results_match(9));
    CHECK(x.h.write_attempts == 10);            // nothing is written after the failure
    CHECK(x.rd(WELSI_REG_CMD_DONE) < n);
    CHECK(x.h.edges == std::vector<int>({1}));
  }
  {
    Dev x;                                      // ERR is sticky and W1C, and START does
    x.h.fail_read_from = 0;                     // not clear it
    x.job(0, n, 0, uint32_t(F.ref.size()));
    x.h.fail_read_from = UINT64_MAX;
    x.wr(WELSI_REG_IRQ_STATUS, 1);
    x.job(0, n, 0, uint32_t(F.ref.size()));
    CHECK(x.rd(WELSI_REG_ERR) & WELSI_ERR_DMA);
    CHECK(x.results_match(F.ref.size()));
    x.wr(WELSI_REG_ERR, 0);                     // writing 0 clears nothing
    CHECK(x.rd(WELSI_REG_ERR) & WELSI_ERR_DMA);
    x.wr(WELSI_REG_ERR, WELSI_ERR_DMA);
    CHECK((x.rd(WELSI_REG_ERR) & WELSI_ERR_DMA) == 0);
    CHECK((x.rd(WELSI_REG_STATUS) & WELSI_STATUS_ERROR) == ((x.rd(WELSI_REG_ERR) != 0) ? WELSI_STATUS_ERROR : 0u));
  }
}

void t_irq() {
  size_t n = std::min<size_t>(F.prog.size(), 300);
  Dev x;
  x.job(0, n, 0, caps_in(0, n), false);         // IRQ_EN = 0: no interrupt
  CHECK(x.h.edges.empty());
  CHECK(x.rd(WELSI_REG_IRQ_STATUS) == WELSI_IRQ_DONE);
  CHECK(x.rd(WELSI_REG_STATUS) & WELSI_STATUS_DONE);
  x.wr(WELSI_REG_CTRL, WELSI_CTRL_IRQ_EN);       // enabling with a pending status raises it
  CHECK(x.h.edges == std::vector<int>({1}) && x.rd(WELSI_REG_CTRL) == WELSI_CTRL_IRQ_EN);
  x.wr(WELSI_REG_IRQ_STATUS, 0);                 // W1C: writing 0 changes nothing
  CHECK(x.h.edges.size() == 1 && x.h.level == 1);
  x.wr(WELSI_REG_IRQ_STATUS, WELSI_IRQ_DONE);    // W1C clears it, the line falls
  CHECK(x.h.edges == std::vector<int>({1, 0}) && x.rd(WELSI_REG_IRQ_STATUS) == 0);
  // a job with IRQ_EN: the line stays low while busy and rises once at the end
  x.setup(0, n, 0, caps_in(0, n));
  x.start(true);
  bool low_while_busy = true;
  while (welsi_dev_busy(x.d)) {
    if (x.h.level) low_while_busy = false;
    if (!(x.rd(WELSI_REG_STATUS) & WELSI_STATUS_BUSY)) break;
    welsi_dev_step(x.d, 3);
  }
  x.finish();
  CHECK(low_while_busy);
  CHECK(x.h.edges == std::vector<int>({1, 0, 1}));
  x.wr(WELSI_REG_CTRL, 0);                       // masking drops the line, status stays
  CHECK(x.h.edges == std::vector<int>({1, 0, 1, 0}) && x.rd(WELSI_REG_IRQ_STATUS) == 1);
  x.wr(WELSI_REG_CTRL, WELSI_CTRL_IRQ_EN);
  x.wr(WELSI_REG_CTRL, WELSI_CTRL_IRQ_EN);       // no change, no call
  CHECK(x.h.edges == std::vector<int>({1, 0, 1, 0, 1}));
  x.wr(WELSI_REG_IRQ_STATUS, 0xffffffff);
  CHECK(x.h.edges == std::vector<int>({1, 0, 1, 0, 1, 0}));
  CHECK(!x.h.bad_access);
}

void t_soft_reset() {
  size_t n = F.prog.size();
  {
    Dev x;
    x.setup(0, n, 0, uint32_t(F.ref.size()));
    x.start(true);
    welsi_dev_step(x.d, n / 2);
    CHECK(x.rd(WELSI_REG_STATUS) & WELSI_STATUS_BUSY);
    CHECK(x.rd(WELSI_REG_CMD_DONE) > 0);
    uint64_t w0 = x.h.write_attempts;
    x.wr(WELSI_REG_CTRL, WELSI_CTRL_SOFT_RESET | WELSI_CTRL_IRQ_EN);
    // a result write the device had already presented may complete in the reset's own clock
    // (as an accepted read burst drains); after that clock nothing is written
    uint64_t w = x.h.write_attempts;
    CHECK(w <= w0 + 1);
    CHECK((x.rd(WELSI_REG_STATUS) & (WELSI_STATUS_BUSY | WELSI_STATUS_DONE | WELSI_STATUS_ERROR)) == 0);
    CHECK(x.rd(WELSI_REG_ERR) == 0 && x.rd(WELSI_REG_IRQ_STATUS) == 0);
    CHECK(x.cycles() == 0 && x.rd(WELSI_REG_CMD_DONE) == 0 && x.rd(WELSI_REG_RES_COUNT) == 0);
    CHECK(x.rd(WELSI_REG_CTRL) == WELSI_CTRL_IRQ_EN);
    CHECK(x.rd(WELSI_REG_PROG_LEN) == n);       // configuration registers are kept
    welsi_dev_step(x.d, 1000);
    CHECK(welsi_dev_busy(x.d) == 0);
    CHECK(x.h.write_attempts == w);             // nothing written after the reset
    CHECK(x.h.edges.empty());                   // aborted: no interrupt
    CHECK(x.cycles() == 0);                     // the core was not clocked
    // the device works again; the program begins with its own RESET entries
    std::fill(x.h.res.begin(), x.h.res.end(), welsi_res{});
    uint32_t cnt = x.job(0, n, 0, uint32_t(F.ref.size()));
    CHECK(cnt == F.ref.size() && x.results_match(cnt));
    CHECK(x.cycles() == n);
    CHECK(x.h.edges == std::vector<int>({1}));
  }
  {
    Dev x;                                      // reset while a DMA read is in flight:
    x.setup(0, n, 0, uint32_t(F.ref.size()));   // its beats are dropped, then a new job
    x.start(true);                              // runs from its own program
    welsi_dev_step(x.d, 3);
    x.wr(WELSI_REG_CTRL, WELSI_CTRL_SOFT_RESET);
    CHECK((x.rd(WELSI_REG_STATUS) & WELSI_STATUS_BUSY) == 0);
    uint64_t clocks = welsi_dev_step(x.d, 1000);
    CHECK(clocks < 100 && welsi_dev_busy(x.d) == 0);
    CHECK(x.rd(WELSI_REG_CMD_DONE) == 0 && x.cycles() == 0);
    uint32_t cnt = x.job(0, n, 0, uint32_t(F.ref.size()));
    CHECK(cnt == F.ref.size() && x.results_match(cnt) && x.cycles() == n);
  }
  {
    Dev x;                                      // START and SOFT_RESET together: reset only
    x.setup(0, n, 0, uint32_t(F.ref.size()));
    x.wr(WELSI_REG_CTRL, WELSI_CTRL_START | WELSI_CTRL_SOFT_RESET);
    CHECK(welsi_dev_busy(x.d) == 0 && x.rd(WELSI_REG_STATUS) == 0);
  }
}

void t_mmio_while_busy() {
  size_t n = F.prog.size();
  Dev x;
  x.setup(0, n, 0, uint32_t(F.ref.size()));
  x.start(true);
  uint32_t last_done = 0, last_cnt = 0;
  bool mono = true, busy_ok = true, cyc_ok = true;
  int reads = 0;
  while (welsi_dev_busy(x.d)) {
    uint32_t st = x.rd(WELSI_REG_STATUS);
    uint32_t done = x.rd(WELSI_REG_CMD_DONE);
    uint32_t cyc = x.rd(WELSI_REG_CYCLES_LO);
    uint32_t cnt = x.rd(WELSI_REG_RES_COUNT);
    x.rd(WELSI_REG_PROG_ADDR_LO);
    reads += 5;
    if (done < last_done || cnt < last_cnt) mono = false;
    if (!(st & WELSI_STATUS_BUSY) && done != n) busy_ok = false;
    if (cyc < done) cyc_ok = false;             // CYCLES (read after) >= CMD_DONE
    last_done = done;
    last_cnt = cnt;
    welsi_dev_step(x.d, 5);
  }
  CHECK(mono && busy_ok && cyc_ok && reads > 100);
  CHECK(x.rd(WELSI_REG_CMD_DONE) == n && x.cycles() == n);
  CHECK(x.rd(WELSI_REG_RES_COUNT) == F.ref.size() && x.results_match(F.ref.size()));
  // START while busy is ignored
  Dev y;
  y.setup(0, n, 0, uint32_t(F.ref.size()));
  y.start(true);
  welsi_dev_step(y.d, 100);
  y.wr(WELSI_REG_PROG_LEN, 5);
  y.start(true);
  y.finish();
  CHECK(y.rd(WELSI_REG_CMD_DONE) == n && y.results_match(F.ref.size()));
  CHECK(y.h.edges == std::vector<int>({1}));
}

void t_cycles_latch() {
  Dev x;
  size_t n = std::min<size_t>(F.prog.size(), 500);
  x.job(0, n, 0, caps_in(0, n));
  CHECK(x.rd(WELSI_REG_CYCLES_HI) == 0);
  CHECK(x.rd(WELSI_REG_CYCLES_LO) == n && x.rd(WELSI_REG_CYCLES_HI) == 0);
  x.wr(WELSI_REG_CTRL, WELSI_CTRL_SOFT_RESET);
  CHECK(x.rd(WELSI_REG_CYCLES_LO) == 0);
}

void t_run_local() {
  Dev x;
  x.wr(WELSI_REG_CTRL, WELSI_CTRL_IRQ_EN);
  std::vector<welsi_res> res(F.ref.size() + 4);
  uint32_t count = 0, err = 99;
  int rc = welsi_dev_run_local(x.d, F.prog.data(), uint32_t(F.prog.size()), res.data(),
                               uint32_t(res.size()), &count, &err);
  CHECK(rc == 0 && count == F.ref.size() && (err & ~WELSI_ERR_MODE) == 0);
  CHECK(std::memcmp(res.data(), F.ref.data(), F.ref.size() * 32) == 0);
  CHECK(x.h.reads == 0 && x.h.writes == 0);     // the host ops were not used...
  CHECK(x.h.edges == std::vector<int>({1}));    // ...but the host sees the line rise
  x.wr(WELSI_REG_IRQ_STATUS, 1);
  CHECK(x.h.edges == std::vector<int>({1, 0}));
  uint32_t cnt = x.job(0, F.prog.size(), 0, uint32_t(F.ref.size()));   // ops restored
  CHECK(cnt == F.ref.size() && x.results_match(cnt) && x.h.reads > 0);
  CHECK(welsi_dev_run_local(x.d, nullptr, 3, res.data(), 1, &count, &err) == -1);
  CHECK(welsi_dev_run_local(x.d, F.prog.data(), 3, nullptr, 1, &count, &err) == -1);
  CHECK(welsi_dev_run_local(x.d, nullptr, 0, nullptr, 0, &count, &err) == 0 && count == 0);
  CHECK(welsi_dev_run_local(nullptr, nullptr, 0, nullptr, 0, &count, &err) == -1);
}

// ---------------------------------------------------------------- v1.1: clock and link
// Usable bytes per bus clock of a link, computed here independently of the model
// (device.md 7): lane rate after line coding x lanes x 256 / (256 + 24), / CLK_HZ.
double bytes_per_clock(int gen, int width, double hz) {
  static const double lane[6] = {0, 2.5e9 * 8 / 10 / 8, 5e9 * 8 / 10 / 8, 8e9 * 128 / 130 / 8,
                                 16e9 * 128 / 130 / 8, 32e9 * 128 / 130 / 8};
  return lane[gen] * width * 256.0 / 280.0 / hz;
}

struct LinkCase {
  const char *name;
  int gen, width;
};
const LinkCase kLinks[] = {{"none", 0, 0},   {"gen1x1", 1, 1}, {"gen1x4", 1, 4},
                           {"gen3x1", 3, 1}, {"gen4x1", 4, 1}, {"gen4x4", 4, 4},
                           {"gen5x16", 5, 16}};

// one job of the whole program `prog` on a fresh device with this link and clock;
// returns JOB_CLOCKS, fills res
uint64_t link_job(const std::vector<welsi_cmd> &prog, size_t nres, int gen, int width, uint32_t hz,
                  std::vector<welsi_res> *res, uint32_t *done_out = nullptr) {
  Dev x;
  x.h.prog = prog;
  x.h.res.assign(nres + 1, welsi_res{});
  CHECK(welsi_dev_set_clk_hz(x.d, hz) == 0);
  CHECK(welsi_dev_set_link(x.d, gen, width) == 0);
  uint32_t cnt = x.job(0, prog.size(), 0, uint32_t(nres));
  CHECK(cnt == nres);
  uint32_t done = x.rd(WELSI_REG_CMD_DONE);
  CHECK(done == prog.size() && x.cycles() == prog.size());
  CHECK((x.rd(WELSI_REG_ERR) & ~WELSI_ERR_MODE) == 0);
  CHECK(x.h.edges == std::vector<int>({1}) && !x.h.bad_access);
  if (done_out) *done_out = done;
  if (res) *res = x.h.res;
  return x.job_clocks();
}

void t_clock_regs() {
  Dev x;
  CHECK(x.rd(WELSI_REG_CLK_HZ) == WELSI_CLK_HZ_DEFAULT);
  CHECK(x.job_clocks() == 0);
  CHECK(welsi_dev_set_clk_hz(x.d, 0) == -1 && x.rd(WELSI_REG_CLK_HZ) == WELSI_CLK_HZ_DEFAULT);
  CHECK(welsi_dev_set_clk_hz(x.d, 33333333) == 0 && x.rd(WELSI_REG_CLK_HZ) == 33333333u);
  CHECK(welsi_dev_set_clk_hz(x.d, 0xffffffffu) == 0 && x.rd(WELSI_REG_CLK_HZ) == 0xffffffffu);
  CHECK(welsi_dev_set_clk_hz(x.d, WELSI_CLK_HZ_DEFAULT) == 0);
  x.wr(WELSI_REG_CLK_HZ, 5);                    // RO
  x.wr(WELSI_REG_JOB_CLOCKS_LO, 5);
  CHECK(x.rd(WELSI_REG_CLK_HZ) == WELSI_CLK_HZ_DEFAULT && x.job_clocks() == 0);
  for (int g = -1; g <= 6; g++)
    for (int w = -1; w <= 17; w++) {
      bool ok = g == 0 || (g >= 1 && g <= 5 && (w == 1 || w == 2 || w == 4 || w == 8 || w == 16));
      CHECK((welsi_dev_set_link(x.d, g, w) == 0) == ok);
    }
  CHECK(welsi_dev_set_link(nullptr, 4, 4) == -1 && welsi_dev_set_clk_hz(nullptr, 1) == -1);
  CHECK(welsi_dev_set_link(x.d, 4, 4) == 0);
  // JOB_CLOCKS: bus clocks BUSY, >= CMD_DONE, kept after DONE, reset by START and
  // SOFT_RESET; HI latched by a LO read
  size_t n = std::min<size_t>(F.prog.size(), 500);
  x.job(0, n, 0, caps_in(0, n));
  uint64_t jc = x.job_clocks();
  // one clock per entry, a 2-clock gap per read burst, and up to two clocks per capture (the
  // capture register holds one capture at a time; XQ / PQ take one more clock to sample)
  CHECK(jc >= n && jc < n + n / 4 + 2 * caps_in(0, n) + 64);
  for (int i = 0; i < 20; i++) x.rd(WELSI_REG_STATUS);   // idle clocks are not counted
  welsi_dev_step(x.d, 1000);
  CHECK(x.job_clocks() == jc && x.rd(WELSI_REG_JOB_CLOCKS_HI) == 0);
  x.wr(WELSI_REG_IRQ_STATUS, 1);
  x.setup(0, 0, 0, 0);                           // START (of an empty job) resets it
  x.start(true);
  CHECK(x.job_clocks() == 0);
  x.wr(WELSI_REG_IRQ_STATUS, 1);
  x.setup(0, n, 0, caps_in(0, n));               // counts while BUSY, mid-job
  x.start(true);
  welsi_dev_step(x.d, 50);
  uint64_t mid = x.job_clocks();
  CHECK(mid >= 50 && mid < 60);                  // the steps + the MMIO cycles of the reads
  x.wr(WELSI_REG_CTRL, WELSI_CTRL_SOFT_RESET);   // SOFT_RESET clears it
  CHECK(x.job_clocks() == 0);
  welsi_dev_step(x.d, 1000);
  CHECK(x.job_clocks() == 0);
}

// The link model on the fixture program and on two synthetic programs whose analytic
// times are known: results byte-identical under every link and clock, JOB_CLOCKS follows the
// link's bytes per clock.
void t_link_model() {
  const uint32_t hz = WELSI_CLK_HZ_DEFAULT;
  // (1) the fixture program under every link: identical results, monotonic times
  std::vector<welsi_res> ref_res;
  uint64_t jc_none = link_job(F.prog, F.ref.size(), 0, 0, hz, &ref_res);
  CHECK(std::memcmp(ref_res.data(), F.ref.data(), F.ref.size() * 32) == 0);
  size_t n = F.prog.size(), r = F.ref.size();
  std::printf("  %-8s %9s %9s %9s %10s  (program: %zu entries, %zu results, %.0f MHz)\n", "link",
              "B/clock", "jobclk", "analytic", "ms", n, r, hz / 1e6);
  for (const LinkCase &l : kLinks) {
    std::vector<welsi_res> res;
    uint64_t jc = l.gen ? link_job(F.prog, r, l.gen, l.width, hz, &res) : jc_none;
    if (l.gen) CHECK(std::memcmp(res.data(), ref_res.data(), res.size() * 32) == 0);
    CHECK(jc >= jc_none);
    double bpc = l.gen ? bytes_per_clock(l.gen, l.width, hz) : 0;
    // both directions are budgeted separately and run concurrently, so the busier one sets
    // the time (less the 512 bytes banked by the idle link) when it carries at least twice the
    // bytes of the other; when they are close (dense captures) they overlap only in part, and the
    // time lies between the busier one's and both together. Never faster than with no limit.
    double down = 16.0 * n, up = 32.0 * r;
    double want = l.gen ? std::max((std::max(down, up) - 512) / bpc, double(jc_none)) : double(jc_none);
    double most = l.gen ? std::max((down + up - 512) / bpc, double(jc_none)) : double(jc_none);
    bool one_bound = std::max(down, up) >= 2 * std::min(down, up);
    bool ok = one_bound ? std::fabs(double(jc) - want) <= 0.01 * want + 16
                        : double(jc) >= 0.99 * want - 16 && double(jc) <= 1.01 * most + 16;
    CHECK(ok);
    if (l.gen && bpc >= 32 + 16) CHECK(jc == jc_none);   // the link never binds: same clocks
    std::printf("  %-8s %9.3f %9" PRIu64 " %9.0f %10.4f%s%s\n", l.name, bpc, jc, want, 1e3 * double(jc) / hz,
                one_bound || !l.gen ? "" : ("  (both directions busy: analytic .. " + std::to_string(long(most)) + ")").c_str(),
                ok ? "" : "  <-- off");
  }

  // (2) synthetic: N idle entries, the last one with CAP_STAT (command-bound)
  const uint64_t idle = (1ull << 19) | (1ull << 18) | (1ull << 32) | (1ull << 31);
  const size_t N = 3000;
  std::vector<welsi_cmd> a(N, welsi_cmd{idle, 0, 0});
  for (size_t k = 0; k < N; k++) a[k].tag = uint32_t(k);
  a[N - 1].w0 |= WELSI_CMD_CAP_STAT;
  std::vector<welsi_res> ra, rb;
  uint64_t a_none = link_job(a, 1, 0, 0, hz, &ra);
  // no limit: one entry per clock, a 2-clock gap per 32-entry read burst, a few clocks to start
  CHECK(a_none >= N && a_none <= N + 2 * ((N + 31) / 32) + 16);
  CHECK(link_job(a, 1, 4, 4, hz, &rb) == a_none && std::memcmp(ra.data(), rb.data(), 32) == 0);
  struct { int gen, width; uint32_t hz; } ca[] = {
      {1, 1, hz}, {1, 4, hz}, {3, 1, hz}, {2, 1, hz}, {1, 1, 250000000u}, {1, 1, 33333333u},
      {3, 2, 123456789u}, {1, 1, 1000000000u}, {2, 2, 12345678u}, {5, 16, 4000000000u}};
  for (auto &c : ca) {
    double bpc = bytes_per_clock(c.gen, c.width, c.hz);
    uint64_t jc = link_job(a, 1, c.gen, c.width, c.hz, &rb);
    CHECK(std::memcmp(ra.data(), rb.data(), 32) == 0);
    double want = bpc >= 16 ? double(a_none) : (16.0 * N - 512) / bpc;   // the first burst is banked
    bool ok = std::fabs(double(jc) - want) <= 0.01 * want + 16;
    CHECK(ok);
    std::printf("  idle x%zu, gen%dx%d at %u Hz: %.3f B/clock, job clocks %" PRIu64 ", analytic %.0f%s\n", N,
                c.gen, c.width, c.hz, bpc, jc, want, ok ? "" : "  <-- off");
  }

  // (3) synthetic: M entries with all five capture flags (result-bound: 160 bytes up per
  //     16 bytes down)
  const size_t M = 600;
  std::vector<welsi_cmd> b(M, welsi_cmd{idle | WELSI_CMD_CAP_MASK, 0x12345678u, 0});
  for (size_t k = 0; k < M; k++) b[k].tag = uint32_t(k);
  std::vector<welsi_res> rbn, rbl;
  uint64_t b_none = link_job(b, 5 * M, 0, 0, hz, &rbn);
  CHECK(b_none >= 5 * M && b_none <= 7 * M + 32);   // capture, XQ/PQ sample, 5 pushes per entry
  CHECK(link_job(b, 5 * M, 4, 4, hz, &rbl) == b_none && std::memcmp(rbn.data(), rbl.data(), 5 * M * 32) == 0);
  for (auto &c : ca) {
    double bpc = bytes_per_clock(c.gen, c.width, c.hz);
    uint64_t jc = link_job(b, 5 * M, c.gen, c.width, c.hz, &rbl);
    CHECK(std::memcmp(rbn.data(), rbl.data(), 5 * M * 32) == 0);
    double want = bpc >= 32 ? double(b_none) : (32.0 * 5 * M - 512) / bpc;
    bool ok = std::fabs(double(jc) - want) <= 0.01 * want + 16;
    CHECK(ok);
    std::printf("  5 captures x%zu, gen%dx%d at %u Hz: job clocks %" PRIu64 ", analytic %.0f%s\n", M, c.gen,
                c.width, c.hz, jc, want, ok ? "" : "  <-- off");
  }

  // (4) the link and the clock may change between jobs; results stay those of the program
  {
    Dev x;
    size_t k = n / 2, rr = 0;
    CHECK(welsi_dev_set_link(x.d, 1, 1) == 0);
    rr += x.job(0, k, 0, caps_in(0, k));
    uint64_t j1 = x.job_clocks();
    x.wr(WELSI_REG_IRQ_STATUS, 1);
    CHECK(welsi_dev_set_link(x.d, 0, 0) == 0 && welsi_dev_set_clk_hz(x.d, 1000000) == 0);
    rr += x.job(k, n - k, rr, caps_in(k, n));
    uint64_t j2 = x.job_clocks();
    CHECK(rr == F.ref.size() && x.results_match(rr) && x.cycles() == n);
    CHECK(j1 > 3 * k && j2 < 2 * (n - k) + 64);
  }
  // (5) a job's time does not depend on the jobs before it: the budgets are full at START
  {
    Dev x;
    size_t k = std::min<size_t>(n, 800);
    CHECK(welsi_dev_set_link(x.d, 1, 1) == 0);
    x.job(0, k, 0, caps_in(0, k));
    uint64_t j1 = x.job_clocks();
    x.wr(WELSI_REG_IRQ_STATUS, 1);
    x.job(0, k, 0, caps_in(0, k));
    CHECK(x.job_clocks() == j1 && j1 > 4 * k);
  }
}

// $WELSI_LINK / $WELSI_CLK_HZ are read when a device is created
void t_link_env() {
  const uint64_t idle = (1ull << 19) | (1ull << 18) | (1ull << 32) | (1ull << 31);
  std::vector<welsi_cmd> a(1000, welsi_cmd{idle, 0, 0});
  a.back().w0 |= WELSI_CMD_CAP_STAT;
  uint64_t want = link_job(a, 1, 1, 1, 50000000u, nullptr);
  setenv("WELSI_LINK", "Gen1x1", 1);
  setenv("WELSI_CLK_HZ", "50e6", 1);
  {
    Dev x;
    x.h.prog = a;
    x.h.res.assign(2, welsi_res{});
    CHECK(x.rd(WELSI_REG_CLK_HZ) == 50000000u);
    x.job(0, a.size(), 0, 1);
    CHECK(x.job_clocks() == want);
  }
  setenv("WELSI_LINK", "gen9x3", 1);            // bad values: ignored (with a message)
  setenv("WELSI_CLK_HZ", "fast", 1);
  {
    Dev x;
    CHECK(x.rd(WELSI_REG_CLK_HZ) == WELSI_CLK_HZ_DEFAULT);
  }
  setenv("WELSI_LINK", "none", 1);
  unsetenv("WELSI_CLK_HZ");
  {
    Dev x;
    x.h.prog = a;
    x.h.res.assign(2, welsi_res{});
    x.job(0, a.size(), 0, 1);
    CHECK(x.job_clocks() < a.size() + 100);
  }
  unsetenv("WELSI_LINK");
}

std::vector<uint8_t> slurp(const char *path) {
  std::vector<uint8_t> v;
  FILE *f = std::fopen(path, "rb");
  if (!f) {
    std::fprintf(stderr, "test_dev: cannot open %s\n", path);
    std::exit(2);
  }
  uint8_t b[65536];
  size_t k;
  while ((k = std::fread(b, 1, sizeof b, f)) > 0) v.insert(v.end(), b, b + k);
  std::fclose(f);
  return v;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: test_dev PSUM_BW prog.bin res.bin\n");
    return 2;
  }
  F.bw = std::atoi(argv[1]);
  std::vector<uint8_t> p = slurp(argv[2]), r = slurp(argv[3]);
  F.prog.resize(p.size() / 16);
  std::memcpy(F.prog.data(), p.data(), F.prog.size() * 16);
  F.ref.resize(r.size() / 32);
  std::memcpy(F.ref.data(), r.data(), F.ref.size() * 32);
  std::printf("test_dev: %zu entries, %zu results, psum_bw %d (%s)\n", F.prog.size(),
              F.ref.size(), F.bw, argv[2]);

  run_test("registers, identity, idle", t_identity);
  run_test("one job = reference", t_one_job);
  run_test("random splits = one job", t_splits);
  run_test("back-to-back jobs keep core state", t_back_to_back);
  run_test("PROG_LEN = 0", t_prog_len_0);
  run_test("RES_OVERFLOW", t_res_overflow);
  run_test("BAD_CMD", t_bad_cmd);
  run_test("DMA errors (read, write), ERR W1C", t_dma_errors);
  run_test("IRQ_EN, IRQ_STATUS W1C, irq edges", t_irq);
  run_test("SOFT_RESET mid-job", t_soft_reset);
  run_test("MMIO while busy, START while busy", t_mmio_while_busy);
  run_test("CYCLES, CYCLES_HI latch", t_cycles_latch);
  run_test("run_local", t_run_local);
  run_test("CLK_HZ, JOB_CLOCKS, set_link (v1.1)", t_clock_regs);
  run_test("link model: times, identical results", t_link_model);
  run_test("$WELSI_LINK / $WELSI_CLK_HZ", t_link_env);
  std::printf("test_dev: %d checks, %d failed\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
