// ncore_vplay.cpp : Verilator player for ncore_top (via tb/ncore_vtop.v).   OWNER: Part D
//
// The fast twin of tb/ncore_prog_tb.v: same program.txt / expect.txt format, same checks, same
// timing, same report lines (cycles, checks, counters, TB_PASS/TB_FAIL ncore_prog_tb) and the same
// xmem_c<i>.hex dumps, so tools/ncore_layer.py reads either. `make nprog-fast DIR= NCORE= PSUM_BW=`.
//
// Timing (as the Icarus player): a line is applied at the falling edge; its checks look at the
// state after the rising edge that ended the previous cycle plus the new inputs; the physical
// monitors and mode_err are sampled just before each rising edge; one rising edge with reset = 1
// and an idle word precedes the program; two idle cycles follow it; cycles = lines + 2.
// Checks done: CHECK_SFP, CHECK_PMEM, CHECK_XMEM, CHECK_XSRC, CHECK_MODE_ERR on every core;
// "#! quiet" points (+static), the six physical monitors and the SFU constants' 2-cycle rule
// (+static or +phys), OFIFO empty at a
// mode change, mode_err never seen unless expected, WAIT bits refused, "#! rearm" refused on a
// default core. Difference: Verilator is 2-state, so an X that Icarus would flag (e.g. an
// unwritten memory word compared against an expectation) reads as 0 here.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <chrono>
#include "Vncore_vtop.h"
#include "verilated.h"

#ifndef NCORE
#define NCORE 2
#endif
#ifndef PSUM_BW
#define PSUM_BW 24
#endif
#ifndef WEIGHT_REARM
#define WEIGHT_REARM 0
#endif

static const int N = NCORE, OW = PSUM_BW * 8, OWM = 256, DW = 32;
// control word bits (rtl/core_defs.vh)
enum { B_LOAD = 0, B_EXEC = 1, B_L0WR = 2, B_L0RD = 3, B_IFRD = 4, B_IFWR = 5, B_OFRD = 6,
       B_AX = 7, B_WENX = 18, B_CENX = 19, B_AP = 20, B_WENP = 31, B_CENP = 32, B_ACC = 33,
       B_MODE = 34, B_DRAIN = 35, B_ASIGN = 36, B_SFUOP = 37, B_XSRC = 40, B_PARAM = 41, B_L0TR = 42 };
enum { F_RESET = 0, F_SFP = 1, F_WQ = 2, F_WO = 3, F_MERR = 4, F_PMEM = 5, F_XMEM = 6, F_XSRC = 7 };

static inline int bit(uint64_t w, int b) { return (w >> b) & 1; }
static uint64_t idle_word(uint64_t keep) {
  uint64_t w = (1ull << B_CENX) | (1ull << B_WENX) | (1ull << B_CENP) | (1ull << B_WENP);
  w |= keep & ((1ull << B_MODE) | (1ull << B_ASIGN) | (7ull << B_SFUOP));
  return w;
}

// bits [lo, lo+width) of a little-endian word array, as 32-bit words (LSB first)
template <class T> static std::vector<uint32_t> slice(const T& w, int lo, int width) {
  std::vector<uint32_t> out((width + 31) / 32, 0);
  for (int i = 0; i < width; i++) {
    int s = lo + i;
    if ((w[s / 32] >> (s % 32)) & 1u) out[i / 32] |= 1u << (i % 32);
  }
  return out;
}
static std::vector<uint32_t> from_hex(const std::string& h, int width) {
  std::vector<uint32_t> out((width + 31) / 32, 0);
  int nb = 0;
  for (int k = (int)h.size() - 1; k >= 0 && nb < width; k--) {
    char c = h[k];
    int v = (c >= '0' && c <= '9') ? c - '0' : (c >= 'a' && c <= 'f') ? c - 'a' + 10 : (c >= 'A' && c <= 'F') ? c - 'A' + 10 : -1;
    if (v < 0) continue;
    for (int b = 0; b < 4 && nb < width; b++, nb++) if ((v >> b) & 1) out[nb / 32] |= 1u << (nb % 32);
  }
  return out;
}
static std::string to_hex(const std::vector<uint32_t>& v, int width) {
  std::string s;
  char buf[16];
  for (int i = (int)v.size() - 1; i >= 0; i--) { snprintf(buf, sizeof buf, "%08x", v[i]); s += buf; }
  int digits = (width + 3) / 4;
  return s.substr(s.size() - digits);
}

struct Player {
  Vncore_vtop* t;
  std::ifstream exp;
  uint64_t inst = 0;
  long cycle = 0, checks = 0, mismatches = 0, first_mismatch = -1, lineno = 0, lines = 0, macs = 0;
  long c_bus = 0, c_xsrc = 0, c_param = 0, c_reset = 0, c_exec = 0, c_load = 0, c_ofrd = 0, c_acc = 0;
  long static_quiet = 0, expect_err1 = 0, phys_checks = 0;
  long phys_bad[16] = {0};
  long param_c1 = -100, param_c2 = -100, sfu_param_bad = 0;   // SFU constants' rule (PR #36)
  unsigned apply_flags = 0;
  bool error = false, static_mode = false, phys_mode = false, mode_err_seen = false, prev_mode = false;
  bool xcap_pending = false;
  int xcap_addr = 0;
  std::vector<std::vector<uint32_t>> captured;

  void mismatch(int core, const char* kind, const std::string& e, const std::string& a) {
    mismatches++; error = true;
    if (first_mismatch < 0) first_mismatch = cycle;
    if (mismatches <= 8)
      printf("MISMATCH core %d %s at cycle %ld (program line %ld)\n  expected %s\n  actual   %s\n",
             core, kind, cycle, lineno, e.c_str(), a.c_str());
  }
  std::string next_expect() {
    std::string s;
    if (!(exp >> s)) { printf("ERROR expect.txt ran out at program line %ld\n", lineno); error = true; s = "x"; }
    return s;
  }
  void set_inputs(uint64_t w, const std::vector<uint32_t>& d, bool rst) {
    t->inst = w;
    for (int i = 0; i < 16; i++) t->D_xmem[i] = i < (int)d.size() ? d[i] : 0;
    t->reset = rst;
    t->eval();
  }
  // before each rising edge: sample monitors, then the edge, then back to the falling edge
  void clock() {
    if (t->mode_err & ((1u << N) - 1)) mode_err_seen = true;
    if (phys_mode && !t->reset) {
      phys_checks++;
      static const char* what[6] = {"OFIFO pop, vector partial", "OFIFO overflow", "L0 pop of an empty row",
                                    "L0 write into a full row", "IFIFO pop of empty column", "IFIFO overflow"};
      for (int i = 0; i < N; i++) {
        uint32_t p = (t->phys[i / 4] >> (8 * (i % 4))) & 0x3f;
        for (int b = 0; b < 6; b++)
          if ((p >> b) & 1) { phys_bad[i]++; if (phys_bad[i] <= 3) printf("PHYS core %d: %s\n", i, what[b]); }
      }
    }
    // SFU constants stable around a requant result (core_prog_tb.v, PR #36): no sfu_param_wr in
    // cycle W-2 or W-1 before a cycle W that consumes a REQUANT / REQUANT_MAXPOOL code
    if (phys_mode) {
      uint64_t w = inst;
      unsigned op = (w >> B_SFUOP) & 7;
      bool consume = (op == 2 || op == 5) &&
          ((!bit(w, B_CENX) && !bit(w, B_WENX) && bit(w, B_XSRC)) ||
           (!bit(w, B_CENP) && !bit(w, B_WENP) && !t->ofifo_rd_q0) || (apply_flags & (1u << F_SFP)));
      if (consume && ((param_c1 >= cycle - 2 && param_c1 <= cycle - 1) || (param_c2 >= cycle - 2 && param_c2 <= cycle - 1))) {
        sfu_param_bad++;
        mismatch(0, "phys: SFU constants unstable (all cores)", "0", "1");
      }
      if (bit(w, B_PARAM)) { param_c2 = param_c1; param_c1 = cycle; }
    }
    apply_flags = 0;
    t->clk = 1; t->eval();
    t->clk = 0; t->eval();
  }
  void check_xsrc() {
    if (!xcap_pending) return;
    t->peek_x = xcap_addr; t->eval();
    for (int i = 0; i < N; i++) {
      checks++;
      auto got = slice(t->xmem_peek, DW * i, DW);
      if (got != captured[i]) mismatch(i, "xmem<-code_out", to_hex(captured[i], DW), to_hex(got, DW));
    }
    xcap_pending = false;
  }
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Player P;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "+static")) P.static_mode = P.phys_mode = true;
    if (!strcmp(argv[i], "+phys")) P.phys_mode = true;
  }
  std::ifstream prog("program.txt");
  P.exp.open("expect.txt");
  if (!prog || !P.exp) {
    printf("FATAL ncore_vplay: program.txt or expect.txt missing in the run directory\nTB_FAIL ncore_prog_tb\n");
    return 1;
  }
  FILE* cap = fopen("captures.txt", "w");      // every x_src write and every CHECK_SFP value, per core
  P.t = new Vncore_vtop;
  auto* t = P.t;
  auto t0 = std::chrono::steady_clock::now();
  std::string prog_name = "unnamed";
  P.captured.assign(N, std::vector<uint32_t>(1, 0));
  // initial: reset, idle word, one rising edge (the Icarus clock's first edge at t = 0.5)
  P.inst = idle_word(0);
  t->clk = 0;
  P.set_inputs(P.inst, {}, true);
  P.clock();
  bool quiet_pending = false;
  std::string line;
  while (std::getline(prog, line)) {
    P.lineno++;
    if (line.empty()) continue;
    if (line[0] == '#') {
      long m;
      char buf[256];
      if (sscanf(line.c_str(), "#! macs %ld", &m) == 1) P.macs += m;
      else if (sscanf(line.c_str(), "#! name %255s", buf) == 1) prog_name = buf;
      else if (sscanf(line.c_str(), "#! %255s", buf) == 1) {
        if (!strcmp(buf, "quiet")) quiet_pending = true;
        if (!strcmp(buf, "rearm") && !WEIGHT_REARM) {
          printf("ERROR program line %ld: a weight re-arm program (#! rearm) on a default core\nTB_FAIL ncore_prog_tb\n", P.lineno);
          return 1;
        }
      }
      continue;
    }
    std::istringstream ss(line);
    std::string fs, is, ds;
    if (!(ss >> fs >> is >> ds)) continue;
    unsigned flags = strtoul(fs.c_str(), nullptr, 16);
    uint64_t w = strtoull(is.c_str(), nullptr, 16) & ((1ull << 43) - 1);
    auto d = from_hex(ds, N * DW);
    // ---- at the falling edge, before the line is applied
    P.check_xsrc();
    if (flags & ((1u << F_WQ) | (1u << F_WO))) {
      printf("ERROR program line %ld: WAIT bit in an N-core program (static only)\n", P.lineno);
      P.error = true;
    }
    if (quiet_pending && P.static_mode) {
      P.static_quiet++;
      for (int i = 0; i < N; i++)
        if (!((t->quiet >> i) & 1)) P.mismatch(i, "static: not quiet", "1", "0");
    }
    quiet_pending = false;
    bool rst = flags & (1u << F_RESET);
    if ((bool)bit(w, B_MODE) != P.prev_mode && !rst)
      for (int i = 0; i < N; i++)
        if (!((t->ofifo_empty >> i) & 1)) P.mismatch(i, "ofifo empty at mode change", "1", "0");
    P.prev_mode = bit(w, B_MODE);
    // ---- apply
    P.inst = w;
    P.apply_flags = flags;
    P.set_inputs(w, d, rst);
    P.cycle++; P.lines++;
    if (rst) P.c_reset++;
    if (bit(w, B_LOAD)) P.c_load++;
    if (bit(w, B_EXEC)) P.c_exec++;
    if (bit(w, B_OFRD)) P.c_ofrd++;
    if (bit(w, B_ACC)) P.c_acc++;
    if (!bit(w, B_CENX) && !bit(w, B_WENX)) { if (bit(w, B_XSRC)) P.c_xsrc++; else P.c_bus++; }
    if (bit(w, B_PARAM)) P.c_param++;
    // ---- checks on the settled state
    if (flags & (1u << F_XSRC)) {
      if (!bit(w, B_XSRC) || bit(w, B_CENX) || bit(w, B_WENX)) {
        printf("ERROR program line %ld: CHECK_XSRC on a word that is not an x_src = 1 xmem write\n", P.lineno);
        P.error = true;
      }
      for (int i = 0; i < N; i++) P.captured[i] = slice(t->sfu_code, DW * i, DW);
      P.xcap_addr = (w >> B_AX) & 0x7ff;
      P.xcap_pending = true;
    }
    if (!bit(w, B_CENX) && !bit(w, B_WENX) && bit(w, B_XSRC))
      for (int i = 0; i < N; i++) fprintf(cap, "%d x %s\n", i, to_hex(slice(t->sfu_code, DW * i, DW), DW).c_str());
    if (flags & (1u << F_SFP))
      for (int i = 0; i < N; i++) {
        P.checks++;
        auto e = from_hex(P.next_expect(), OW);
        auto a = slice(t->sfp_out, OWM * i, OW);
        fprintf(cap, "%d s %s\n", i, to_hex(a, OW).c_str());
        if (a != e) P.mismatch(i, "sfp_out", to_hex(e, OW), to_hex(a, OW));
      }
    if (flags & (1u << F_PMEM)) {
      t->peek_p = (w >> B_AP) & 0x7ff; t->eval();
      for (int i = 0; i < N; i++) {
        P.checks++;
        auto e = from_hex(P.next_expect(), OW);
        auto a = slice(t->pmem_peek, OWM * i, OW);
        if (a != e) P.mismatch(i, "pmem", to_hex(e, OW), to_hex(a, OW));
      }
    }
    if (flags & (1u << F_XMEM)) {
      t->peek_x = (w >> B_AX) & 0x7ff; t->eval();
      for (int i = 0; i < N; i++) {
        P.checks++;
        auto e = from_hex(P.next_expect(), DW);
        auto a = slice(t->xmem_peek, DW * i, DW);
        if (a != e) P.mismatch(i, "xmem", to_hex(e, DW), to_hex(a, DW));
      }
    }
    if (flags & (1u << F_MERR))
      for (int i = 0; i < N; i++) {
        P.checks++;
        auto e = from_hex(P.next_expect(), 1);
        if (e[0] & 1) P.expect_err1++;
        uint32_t a = (t->mode_err >> i) & 1;
        if (a != (e[0] & 1)) P.mismatch(i, "mode_err", e[0] & 1 ? "1" : "0", a ? "1" : "0");
      }
    P.clock();
  }
  fclose(cap);
  // two trailing idle cycles (as the Icarus player)
  P.check_xsrc();
  uint64_t idle = idle_word(P.inst);
  P.set_inputs(idle, {}, false);
  P.cycle++;
  P.clock();
  P.cycle++;
  P.clock();
  double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  // xmem dumps (not in the timed part)
  for (int i = 0; i < N; i++) {
    char fn[32];
    snprintf(fn, sizeof fn, "xmem_c%d.hex", i);
    FILE* f = fopen(fn, "w");
    for (int a = 0; a < 2048; a++) {
      t->peek_x = a; t->eval();
      fprintf(f, "%08x\n", slice(t->xmem_peek, DW * i, DW)[0]);
    }
    fclose(f);
  }
  if (P.mode_err_seen && P.expect_err1 == 0) {
    printf("ERROR mode_err rose during the run, but the program expects no mode error\n"); P.error = true;
  }
  if (P.checks == 0) { printf("ERROR the program contains no checks\n"); P.error = true; }
  for (int i = 0; i < N; i++)
    if (P.phys_bad[i]) { printf("ERROR core %d: %ld physical-monitor violations\n", i, P.phys_bad[i]); P.error = true; }
  printf("---- ncore_prog_tb report (verilator, ncore_vplay): %s\n", prog_name.c_str());
  printf("cores %d (one shared control word, %d data words per cycle)\n", N, N);
  printf("program lines %ld; static schedule: cycles = lines + 2 trailing idle\n", P.lines);
  if (P.static_mode) printf("static schedule check (+static): %ld quiet points checked on %d cores\n", P.static_quiet, N);
  if (P.phys_mode) printf("physical monitors: %ld cycles checked\n", P.phys_checks);
  printf("cycles %ld  checks %ld  mismatches %ld  first mismatch at cycle %ld\n", P.cycle, P.checks, P.mismatches, P.first_mismatch);
  printf("counters: bus_wr %ld  xsrc_wr %ld  param_wr %ld  load %ld  execute %ld  ofifo_rd %ld  acc %ld  reset %ld\n",
         P.c_bus, P.c_xsrc, P.c_param, P.c_load, P.c_exec, P.c_ofrd, P.c_acc, P.c_reset);
  if (P.cycle > 0) {
    double u = 100.0 * P.macs / (64.0 * N * P.cycle);
    printf("useful MACs %ld  utilisation %.2f%% of %ld MAC slots (%d cores)\n", P.macs, u, 64L * N * P.cycle, N);
  }
  printf("mode_err seen during run %d\n", (int)P.mode_err_seen);
  printf("speed: %.0f cycles/s, %.0f core-cycles/s (%.2f s)\n", P.cycle / secs, P.cycle * (double)N / secs, secs);
  printf(P.error ? "TB_FAIL ncore_prog_tb\n" : "TB_PASS ncore_prog_tb\n");
  t->final();
  delete t;
  return P.error ? 1 : 0;
}
