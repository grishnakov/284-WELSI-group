// link_model.h : the PCIe link model of the hard-IP stand-in (device.md 7), and link names.
//
// The stand-in keeps one byte budget per direction (command data toward the device,
// result data toward the host). Every bus clock both budgets
// grow by the link's usable bytes per second / CLK_HZ, kept exactly as a fraction:
// LinkModel counts in units of 1 / (den * 280 * clk_hz) byte, so a clock adds
// width * lane_num * 256 units and a byte costs den * 280 * clk_hz units, where
// lane_num / den is one lane's bytes per second after line coding and 256 / 280 the
// packet efficiency. A DMA read beat (16 bytes) is delivered to the RTL, and a result
// write (32 bytes) acknowledged, only when its direction's budget covers it. A budget
// holds at most one read burst (512 bytes) or one clock's refill + one result entry,
// whichever is more, so an idle link does not bank more credit than that. The host's time
// between jobs is not modelled, so the stand-in fills both budgets when a job starts (the
// link was idle before it): a job's time does not depend on the jobs before it.
// gen 0 = no limit.
#ifndef WELSI_LINK_MODEL_H
#define WELSI_LINK_MODEL_H

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "welsi_hw.h"

// Parses a link name: "gen4x4", "Gen3x2", "g1x1", "4x4", "none" / "off" / "0" (no limit).
// Returns 0 and sets gen / width, or -1.
inline int welsi_parse_link(const char *s, int *gen, int *width) {
  if (!s) return -1;
  char b[32];
  size_t n = 0;
  for (; s[n] && n < sizeof b - 1; n++) b[n] = char(s[n] >= 'A' && s[n] <= 'Z' ? s[n] + 32 : s[n]);
  b[n] = 0;
  if (!std::strcmp(b, "none") || !std::strcmp(b, "off") || !std::strcmp(b, "0") ||
      !std::strcmp(b, "unlimited")) {
    *gen = 0;
    *width = 0;
    return 0;
  }
  const char *p = b;
  if (!std::strncmp(p, "gen", 3)) p += 3;
  else if (*p == 'g') p++;
  char *e;
  long g = std::strtol(p, &e, 10);
  if (e == p || *e != 'x') return -1;
  p = e + 1;
  long w = std::strtol(p, &e, 10);
  if (e == p || *e) return -1;
  if (g < 1 || g > 5 || !(w == 1 || w == 2 || w == 4 || w == 8 || w == 16)) return -1;
  *gen = int(g);
  *width = int(w);
  return 0;
}

// The byte budgets of device.md 7 (see the top of this file).
struct LinkModel {
  int gen = 4, width = 4;
  uint32_t clk_hz = WELSI_CLK_HZ_DEFAULT;
  uint64_t inc = 0;        // units added per bus clock
  uint64_t byte = 0;       // units per byte
  uint64_t cap = 0;        // budget limit, units
  uint64_t down = 0, up = 0;   // budgets: toward the device (reads), toward the host (writes)

  static bool valid(int g, int w) {
    return g == 0 || (g >= 1 && g <= 5 && (w == 1 || w == 2 || w == 4 || w == 8 || w == 16));
  }
  bool unlimited() const { return gen == 0; }
  void configure(int g, int w, uint32_t hz) {
    gen = g;
    width = g ? w : 0;
    clk_hz = hz;
    if (!g) return;
    // one lane, bytes per second = num / den: 2.5 GT/s 8b/10b = 250e6; 8 GT/s 128b/130b =
    // 8e9 * 128 / 130 / 8 = 128e9 / 130; Gen4 and Gen5 double that
    static const uint64_t num[6] = {0, 250000000ull, 500000000ull, 128000000000ull,
                                    256000000000ull, 512000000000ull};
    static const uint64_t den[6] = {1, 1, 1, 130, 130, 130};
    inc = uint64_t(w) * num[g] * 256;
    byte = den[g] * 280 * uint64_t(hz);
    uint64_t burst = 512 * byte, clock = inc + WELSI_RES_BYTES * byte;
    cap = burst > clock ? burst : clock;
    fill();                        // an idle link starts with a full budget
  }
  void fill() { down = up = cap; }
  void refill() {
    if (gen == 0) return;
    down = cap - down <= inc ? cap : down + inc;
    up = cap - up <= inc ? cap : up + inc;
  }
  bool take(uint64_t &budget, unsigned bytes) {
    if (gen == 0) return true;
    uint64_t need = bytes * byte;
    if (budget < need) return false;
    budget -= need;
    return true;
  }
  // usable bytes per second in each direction (for reports)
  double bytes_per_second() const {
    return gen ? double(inc) * double(clk_hz) / double(byte) : 0.0;
  }
};

#endif
