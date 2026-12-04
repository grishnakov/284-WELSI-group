// welsi_play.cpp : play a core_prog_tb program on the device model, through the
// register and DMA path, and check it against its expect.txt.
//
//   welsi-play DIR [--psum-bw 16|24] [--chunk N | --split-seed S [--split-max M]]
//                  [--link gen4x4|gen1x1|...|none] [--clk-hz HZ]
//                  [--dump-bin prog.bin] [--dump-res res.bin] [--dump-checks FILE] [--dump-tb DIR]
//                  [--translate-only] [--strict] [--max-report N] [-q]
//
// DIR holds program.txt and expect.txt (hardware/tb/core_prog_tb.v header), assembled
// with --static: WAIT bits are refused. The program is translated per device.md 4 and 5:
//   RESET          -> WELSI_CMD_RESET
//   CHECK_SFP      -> CAP_SFP, compared with its expect value
//   CHECK_XSRC     -> CAP_XD (compared with a later CAP_XQ of the same address when the
//                     program reads it back before rewriting it; counted otherwise)
//   CHECK_XMEM/PMEM-> a real read of the checked word with CAP_XQ / CAP_PQ, in the check's
//                     line or in another idle cycle where the word is unchanged and the read
//                     disturbs nothing; else a capture of the word where it was written; else
//                     reported as unverifiable (translate(), device.md 4)
//   CHECK_MODE_ERR -> CAP_STAT, bit 0 compared
//   tag            =  the 0-based index of the program line (= of the command entry)
// No entry is added or removed. The entries run as one job, or as jobs of N entries
// (--chunk), or as jobs of random length 1..M (--split-seed). Each job's result buffer holds
// exactly its captures. Prints the mismatches, the accounting of the memory checks (exact,
// moved later / earlier, at the source, unverifiable, each unverifiable one by name), the
// core cycles (CYCLES; core_prog_tb reports 2 more), the simulation speed, the modelled
// hardware time (device.md 7: JOB_CLOCKS summed over the jobs, in ms at CLK_HZ over the
// modelled PCIe link, and the fraction of those clocks the core clock ran), and PASS / FAIL.
// --link / --clk-hz set the link and the clock (default: the library's, Gen4 x4 at 74 MHz,
// or $WELSI_LINK / $WELSI_CLK_HZ). Results do not depend on them.
// --dump-checks writes the check map (one memory check per line: check, line, address, how,
// entry of its capture), --dump-tb DIR the entries as a core_prog_tb program with each memory
// check on the entry that verifies it (played in Icarus by regress.sh), --translate-only stops
// after the translation, --strict fails a program with an unverifiable check.
// Exit 0 pass, 1 fail, 2 refused or usage error.
#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <sys/stat.h>

#include "link_model.h"     // welsi_parse_link, LinkModel
#include "welsi_dev.h"
#include "welsi_hw.h"

extern "C" welsi_dev_t *welsi_dev_create_bw(const welsi_host_ops_t *ops, int psum_bw);
extern "C" uint64_t welsi_dev_bus_clocks(welsi_dev_t *dev);

namespace {

// ---------------------------------------------------------------- control word bits
// hardware/rtl/core_defs.vh
const int B_L0_WR = 2, B_IFIFO_WR = 5, B_OFIFO_RD = 6, B_WEN_X = 18, B_CEN_X = 19, B_WEN_P = 31,
          B_CEN_P = 32, B_ACC = 33, B_X_SRC = 40;
const int A_X_LO = 7, A_P_LO = 20;
const int SFU_OP_LO = 37;
const int SFU_OP_MAXPOOL = 3;

const int F_RESET = 0, F_CHECK_SFP = 1, F_WAIT_QUIET = 2, F_WAIT_OFIFO = 3,
          F_CHECK_MODE_ERR = 4, F_CHECK_PMEM = 5, F_CHECK_XMEM = 6, F_CHECK_XSRC = 7;

inline bool bit(uint64_t w, int b) { return (w >> b) & 1; }
inline unsigned xaddr(uint64_t w) { return (w >> A_X_LO) & 0x7ff; }
inline unsigned paddr(uint64_t w) { return (w >> A_P_LO) & 0x7ff; }
inline unsigned sfu_op(uint64_t w) { return (w >> SFU_OP_LO) & 7; }
inline bool xread(uint64_t w) { return !bit(w, B_CEN_X) && bit(w, B_WEN_X); }
inline bool xwrite(uint64_t w) { return !bit(w, B_CEN_X) && !bit(w, B_WEN_X); }
inline bool pread(uint64_t w) { return !bit(w, B_CEN_P) && bit(w, B_WEN_P); }
inline bool pwrite(uint64_t w) { return !bit(w, B_CEN_P) && !bit(w, B_WEN_P); }
// Who reads the SRAM outputs (hardware/rtl/corelet.v, sfu.v): L0 and IFIFO take xmem_q,
// the SFU takes x_q under MAXPOOL and p_q otherwise, while acc is set.
inline bool uses_xq(uint64_t w) {
  return bit(w, B_L0_WR) || bit(w, B_IFIFO_WR) || (bit(w, B_ACC) && sfu_op(w) == SFU_OP_MAXPOOL);
}
inline bool uses_pq(uint64_t w) { return bit(w, B_ACC) && sfu_op(w) != SFU_OP_MAXPOOL; }

typedef std::array<uint64_t, 4> U256;

bool parse_hex256(const std::string &s, U256 &v) {
  v = U256{0, 0, 0, 0};
  size_t n = 0;
  for (size_t i = s.size(); i-- > 0;) {
    int c = std::tolower(static_cast<unsigned char>(s[i]));
    int d;
    if (c >= '0' && c <= '9') d = c - '0';
    else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
    else if (c == '_') continue;
    else return false;
    if (n >= 64) {
      if (d) return false;
      continue;
    }
    v[n / 16] |= uint64_t(d) << (4 * (n % 16));
    n++;
  }
  return n > 0;
}

U256 mask_bits(const U256 &v, int bits) {
  U256 r = v;
  for (int i = 0; i < 4; i++) {
    int lo = 64 * i;
    if (bits <= lo) r[i] = 0;
    else if (bits < lo + 64) r[i] &= (uint64_t(1) << (bits - lo)) - 1;
  }
  return r;
}

std::string hex(const U256 &v, int bits) {
  int digits = (bits + 3) / 4;
  std::string s;
  for (int d = digits - 1; d >= 0; d--) {
    unsigned nib = (v[d / 16] >> (4 * (d % 16))) & 15;
    s += "0123456789abcdef"[nib];
  }
  return s;
}

// ---------------------------------------------------------------- program
struct Line {
  unsigned flags;
  uint64_t inst;      // 43 bits
  uint32_t d;
  int fileline;       // 1-based line in program.txt, as core_prog_tb reports it
  bool quiet;         // preceded by "#! quiet"
};

struct Check {        // one expect.txt value (CHECK_SFP / PMEM / XMEM / MODE_ERR)
  size_t line = 0;    // program line (entry index) of the check
  int flag = 0;       // F_CHECK_*
  U256 value{};
  unsigned addr = 0;  // PMEM / XMEM: the address checked
  int how = 0;        // How
  long cap = -1;      // index of the capture that verifies it, -1 = unverifiable
  std::string why;    // unverifiable: "ofifo" | "unwritten"
};

struct Capture {      // one result entry the device must produce
  uint32_t tag = 0;
  uint8_t kind = 0;
  long check = -1;    // first check it verifies
  long pair = -1;     // XD: the XQ capture that must equal it
};

struct Program {
  std::string name = "unnamed";
  long macs = 0;
  int psum_bw = 24;
  std::vector<Line> lines;
  std::vector<welsi_cmd> cmds;
  std::vector<Check> chk;
  std::vector<Capture> cap;
  int checks = 0, n_sfp = 0, n_pmem = 0, n_xmem = 0, n_mode = 0, n_xsrc = 0;
  int conv_x = 0, conv_p = 0;
  int expect_err1 = 0;
};

[[noreturn]] void refuse(const std::string &msg) {
  std::fprintf(stderr, "welsi-play: REFUSED: %s\n", msg.c_str());
  std::exit(2);
}

void read_program(const std::string &dir, Program &p) {
  std::ifstream f(dir + "/program.txt");
  if (!f) refuse("cannot open " + dir + "/program.txt");
  std::string s;
  int ln = 0;
  bool quiet = false;
  while (std::getline(f, s)) {
    ln++;
    if (!s.empty() && s.back() == '\r') s.pop_back();
    size_t i = s.find_first_not_of(" \t");
    if (i == std::string::npos) continue;
    if (s[i] == '#') {
      char nm[256];
      long m;
      if (std::sscanf(s.c_str() + i, "#! name %255s", nm) == 1) p.name = nm;
      else if (std::sscanf(s.c_str() + i, "#! macs %ld", &m) == 1) p.macs += m;
      else if (s.compare(i, 8, "#! quiet") == 0) quiet = true;
      continue;
    }
    std::istringstream is(s);
    std::string a, b, c;
    if (!(is >> a >> b >> c)) refuse("program.txt line " + std::to_string(ln) + ": not 3 fields");
    char *e1, *e2, *e3;
    unsigned long fl = std::strtoul(a.c_str(), &e1, 16);
    unsigned long long in = std::strtoull(b.c_str(), &e2, 16);
    unsigned long dx = std::strtoul(c.c_str(), &e3, 16);
    if (*e1 || *e2 || *e3) refuse("program.txt line " + std::to_string(ln) + ": bad hex");
    p.lines.push_back(Line{unsigned(fl & 0xff), uint64_t(in) & WELSI_CMD_INST_MASK,
                           uint32_t(dx), ln, quiet});
    quiet = false;
  }
}

std::vector<U256> read_expect(const std::string &dir) {
  std::ifstream f(dir + "/expect.txt");
  if (!f) refuse("cannot open " + dir + "/expect.txt");
  std::vector<U256> v;
  std::string t;
  while (f >> t) {
    if (t[0] == '#') {
      std::getline(f, t);
      continue;
    }
    U256 x;
    if (!parse_hex256(t, x)) refuse("expect.txt: bad value '" + t + "'");
    v.push_back(x);
  }
  return v;
}

// ---------------------------------------------------------------- check resolution
// device.md 4, identical to pcie/python/welsi/progbin.py (cross-checked: prog.bin and the
// check map, --dump-checks). core_prog_tb's CHECK_XMEM / CHECK_PMEM on line n compares mem[A]
// after the edge that ends cycle n-1. Every read of A between the last write of A before n (w)
// and the next write at or after n (v) returns that word, so a read in a cycle s, w < s < v,
// captured after its edge, verifies the check. A read may go into cycle s only if the port is
// idle there and nothing the program computes changes: the SRAM output is mem[last read address]
// and is consumed by l0_wr / ififo_wr / acc under MAXPOOL (xmem_q) and acc otherwise (pmem_q).
const int K_CAND = 64;      // candidate slots per side of one check
const int SPAN = 4096;      // cycles scanned per side

struct Port {
  size_t n = 0;
  std::vector<char> rd, wr;
  std::vector<unsigned> addr;
  std::vector<size_t> next_rd, next_use;   // first read / consumer at a cycle >= t (n: none)
  std::vector<long> last_rd;               // last read at a cycle < t (-1: none)
  std::vector<std::vector<size_t>> writes; // address -> write cycles, ascending
  int cen_bit = 0, wen_bit = 0, a_lo = 0;

  Port(const std::vector<Line> &L, bool is_x) {
    n = L.size();
    cen_bit = is_x ? B_CEN_X : B_CEN_P;
    wen_bit = is_x ? B_WEN_X : B_WEN_P;
    a_lo = is_x ? A_X_LO : A_P_LO;
    rd.assign(n, 0); wr.assign(n, 0); addr.assign(n, 0);
    std::vector<char> use(n, 0);
    writes.assign(2048, {});
    for (size_t t = 0; t < n; t++) {
      uint64_t w = L[t].inst;
      rd[t] = is_x ? xread(w) : pread(w);
      wr[t] = is_x ? xwrite(w) : pwrite(w);
      addr[t] = (w >> a_lo) & 0x7ff;
      use[t] = is_x ? uses_xq(w) : uses_pq(w);
      if (wr[t]) writes[addr[t]].push_back(t);
    }
    next_rd.assign(n + 1, n); next_use.assign(n + 1, n);
    for (size_t t = n; t-- > 0;) {
      next_rd[t] = rd[t] ? t : next_rd[t + 1];
      next_use[t] = use[t] ? t : next_use[t + 1];
    }
    last_rd.assign(n, -1);
    long cur = -1;
    for (size_t t = 0; t < n; t++) {
      last_rd[t] = cur;
      if (rd[t]) cur = long(t);
    }
  }
  long prev_write(unsigned a, size_t t) const {       // last write of a at a cycle < t
    const auto &ws = writes[a];
    auto it = std::lower_bound(ws.begin(), ws.end(), t);
    return it == ws.begin() ? -1 : long(*(it - 1));
  }
  size_t next_write(unsigned a, size_t t) const {     // first write of a at a cycle >= t
    const auto &ws = writes[a];
    auto it = std::lower_bound(ws.begin(), ws.end(), t);
    return it == ws.end() ? n : *it;
  }
  bool idle(size_t t) const { return !rd[t] && !wr[t]; }
  // a read of a put into idle cycle t changes nothing the program computes
  bool safe(size_t t, unsigned a) const {
    size_t c = next_use[t + 1], r = next_rd[t + 1];
    if (c >= n || c > r) return true;
    long q = last_rd[t];
    return q >= 0 && addr[q] == a && next_write(a, size_t(q) + 1) >= t;
  }
  // candidate slots in preference order: own line, later ascending, earlier descending
  std::vector<size_t> candidates(size_t n0, unsigned a) const {
    std::vector<size_t> c;
    long lo = prev_write(a, n0);
    size_t hi = wr[n0] ? n0 : next_write(a, n0);
    if (!wr[n0] && safe(n0, a)) c.push_back(n0);
    int k = 0;
    for (size_t u = n0 + 1; u < hi && u < n && k < K_CAND && u - n0 <= size_t(SPAN); u++)
      if (idle(u) && safe(u, a)) { c.push_back(u); k++; }
    k = 0;
    for (long u = long(n0) - 1; u > lo && k < K_CAND && long(n0) - u <= SPAN; u--)
      if (idle(size_t(u)) && safe(size_t(u), a)) { c.push_back(size_t(u)); k++; }
    return c;
  }
};

// Maximum bipartite matching check -> slot (Kuhn: augmenting paths, roots in order, candidates
// in preference order). slot[i] = -1 when check i gets none.
std::vector<long> match_slots(const std::vector<std::vector<size_t>> &cand) {
  std::vector<long> slot(cand.size(), -1);
  std::unordered_map<size_t, size_t> owner;
  for (size_t root = 0; root < cand.size(); root++) {
    std::unordered_set<size_t> visited;
    std::vector<size_t> stack{root}, idx{0}, via;
    bool done = false;
    while (!stack.empty() && !done) {
      size_t i = stack.back(), d = stack.size() - 1;
      bool pushed = false;
      while (idx[d] < cand[i].size()) {
        size_t s = cand[i][idx[d]++];
        if (visited.count(s)) continue;
        visited.insert(s);
        via.push_back(s);
        auto it = owner.find(s);
        if (it == owner.end()) {
          for (size_t j = 0; j < stack.size(); j++) {
            owner[via[j]] = stack[j];
            slot[stack[j]] = long(via[j]);
          }
          done = true;
        } else {
          stack.push_back(it->second);
          idx.push_back(0);
          pushed = true;
        }
        break;
      }
      if (!done && !pushed) {
        stack.pop_back();
        idx.pop_back();
        if (!via.empty()) via.pop_back();
      }
    }
  }
  return slot;
}

bool g_naive = false;       // test only (--naive-reads): every peek read on its own line, unchecked

enum How { H_EXACT, H_LATER, H_EARLIER, H_SOURCE, H_UNVERIFIABLE };
const char *how_name(int h) {
  static const char *n[] = {"exact", "later", "earlier", "source", "unverifiable"};
  return n[h];
}

void translate(Program &p, const std::vector<U256> &expv, int psum_bw) {
  size_t ei = 0;
  const size_t n = p.lines.size();
  // the checks, with their expect.txt values in core_prog_tb's order: SFP, PMEM, XMEM, MODE_ERR
  for (size_t i = 0; i < n; i++) {
    const Line &l = p.lines[i];
    std::string at = "program.txt line " + std::to_string(l.fileline);
    if (l.flags & ((1u << F_WAIT_QUIET) | (1u << F_WAIT_OFIFO)))
      refuse(at + ": WAIT bit (assemble with --static)");
    if ((l.flags & (1u << F_CHECK_XSRC)) && (!bit(l.inst, B_X_SRC) || !xwrite(l.inst)))
      refuse(at + ": CHECK_XSRC on a word that is not an x_src = 1 xmem write");
    for (int fb : {F_CHECK_SFP, F_CHECK_PMEM, F_CHECK_XMEM, F_CHECK_MODE_ERR}) {
      if (!(l.flags & (1u << fb))) continue;
      if (ei >= expv.size()) refuse("expect.txt ran out at program line " + std::to_string(l.fileline));
      Check c;
      c.line = i;
      c.flag = fb;
      c.value = expv[ei++];
      p.chk.push_back(c);
    }
  }
  std::vector<uint64_t> caps(n, 0);
  std::vector<uint64_t> inst(n);
  for (size_t i = 0; i < n; i++) {
    inst[i] = p.lines[i].inst;
    if (p.lines[i].flags & (1u << F_CHECK_XSRC)) caps[i] |= WELSI_CMD_CAP_XD;
  }
  std::vector<std::pair<long, int>> at(p.chk.size(), {-1, 0});   // (entry, result kind)
  for (size_t k = 0; k < p.chk.size(); k++) {
    Check &c = p.chk[k];
    if (c.flag == F_CHECK_SFP) { caps[c.line] |= WELSI_CMD_CAP_SFP; at[k] = {long(c.line), WELSI_RES_SFP}; c.how = H_EXACT; }
    if (c.flag == F_CHECK_MODE_ERR) {
      caps[c.line] |= WELSI_CMD_CAP_STAT; at[k] = {long(c.line), WELSI_RES_STAT}; c.how = H_EXACT;
      if (c.value[0] & 1) p.expect_err1++;
    }
  }
  for (int is_x = 1; is_x >= 0; is_x--) {
    const int fb = is_x ? F_CHECK_XMEM : F_CHECK_PMEM;
    const int kind = is_x ? WELSI_RES_XQ : WELSI_RES_PQ;
    const uint64_t cap = is_x ? WELSI_CMD_CAP_XQ : WELSI_CMD_CAP_PQ;
    Port port(p.lines, is_x);
    std::vector<size_t> todo;
    std::vector<std::vector<size_t>> cand;
    for (size_t k = 0; k < p.chk.size(); k++) {
      Check &c = p.chk[k];
      if (c.flag != fb) continue;
      c.addr = port.addr[c.line];
      if (port.rd[c.line]) {                         // 1. the line reads A: captured as it is
        caps[c.line] |= cap; at[k] = {long(c.line), kind}; c.how = H_EXACT;
        continue;
      }
      todo.push_back(k);
      if (g_naive) cand.push_back(port.wr[c.line] ? std::vector<size_t>{} : std::vector<size_t>{c.line});
      else cand.push_back(port.candidates(c.line, c.addr));
    }
    std::vector<long> slot = match_slots(cand);
    for (size_t j = 0; j < todo.size(); j++) {
      Check &c = p.chk[todo[j]];
      long s = slot[j];
      if (s >= 0) {                                  // 2. a read in slot s
        uint64_t &w = inst[size_t(s)];
        w &= ~((uint64_t(1) << port.cen_bit) | (uint64_t(0x7ff) << port.a_lo));
        w |= (uint64_t(1) << port.wen_bit) | (uint64_t(c.addr) << port.a_lo);
        caps[size_t(s)] |= cap;
        (is_x ? p.conv_x : p.conv_p)++;
        at[todo[j]] = {s, kind};
        c.how = s == long(c.line) ? H_EXACT : s > long(c.line) ? H_LATER : H_EARLIER;
        continue;
      }
      long w = port.prev_write(c.addr, c.line);      // 3. at the source
      if (w < 0) {
        c.how = H_UNVERIFIABLE; c.why = "unwritten";
      } else if (is_x) {
        caps[size_t(w)] |= WELSI_CMD_CAP_XD; at[todo[j]] = {w, WELSI_RES_XD}; c.how = H_SOURCE;
      } else if (w >= 1 && (!bit(p.lines[size_t(w) - 1].inst, B_OFIFO_RD) ||
                            (p.lines[size_t(w) - 1].flags & (1u << F_RESET)))) {
        caps[size_t(w)] |= WELSI_CMD_CAP_SFP; at[todo[j]] = {w, WELSI_RES_SFP}; c.how = H_SOURCE;
      } else {                                       // 4. a psum store from the OFIFO
        c.how = H_UNVERIFIABLE; c.why = "ofifo";
      }
    }
  }
  // the entries, and the captures in result order: by entry, within one SFP, XD, XQ, PQ, STAT
  static const std::pair<uint64_t, int> order[] = {
      {WELSI_CMD_CAP_SFP, WELSI_RES_SFP}, {WELSI_CMD_CAP_XD, WELSI_RES_XD}, {WELSI_CMD_CAP_XQ, WELSI_RES_XQ},
      {WELSI_CMD_CAP_PQ, WELSI_RES_PQ}, {WELSI_CMD_CAP_STAT, WELSI_RES_STAT}};
  std::map<std::pair<long, int>, size_t> index;
  for (size_t e = 0; e < n; e++) {
    uint64_t w = inst[e] | caps[e];
    if (p.lines[e].flags & (1u << F_RESET)) w |= WELSI_CMD_RESET;
    p.cmds.push_back(welsi_cmd{w, p.lines[e].d, uint32_t(e)});
    for (const auto &o : order) {
      if (!(caps[e] & o.first)) continue;
      index[{long(e), o.second}] = p.cap.size();
      Capture c;
      c.tag = uint32_t(e);
      c.kind = uint8_t(o.second);
      p.cap.push_back(c);
    }
  }
  for (size_t k = 0; k < p.chk.size(); k++) {
    Check &c = p.chk[k];
    c.cap = at[k].first >= 0 ? long(index.at(at[k])) : -1;
    if (c.cap >= 0 && p.cap[size_t(c.cap)].check < 0) p.cap[size_t(c.cap)].check = long(k);
    if (c.flag == F_CHECK_SFP) p.n_sfp++;
    if (c.flag == F_CHECK_PMEM) p.n_pmem++;
    if (c.flag == F_CHECK_XMEM) p.n_xmem++;
    if (c.flag == F_CHECK_MODE_ERR) p.n_mode++;
  }
  for (size_t e = 0; e < n; e++)
    if (p.lines[e].flags & (1u << F_CHECK_XSRC)) p.n_xsrc++;
  // XD pairing: the first later XQ capture of the address before the address is written again
  std::unordered_map<unsigned, size_t> pending;
  for (size_t e = 0; e < n; e++) {
    uint64_t w = inst[e];
    unsigned a = xaddr(w);
    auto q = index.find({long(e), WELSI_RES_XQ});
    if (q != index.end()) {
      auto it = pending.find(a);
      if (it != pending.end()) { p.cap[it->second].pair = long(q->second); pending.erase(it); }
    }
    if (xwrite(w)) pending.erase(a);
    auto x = index.find({long(e), WELSI_RES_XD});
    if (x != index.end()) pending[a] = x->second;
  }
  // core_prog_tb counts a CHECK_XSRC as a check too
  p.checks = p.n_sfp + p.n_pmem + p.n_xmem + p.n_mode + p.n_xsrc;
  p.psum_bw = psum_bw;
  if (ei != expv.size())
    std::fprintf(stderr, "welsi-play: note: %zu unused expect.txt values\n", expv.size() - ei);
}

// The check map, one memory check per line (pcie/python: Encoded.checks_text()).
std::string checks_text(const Program &p) {
  std::string out;
  char buf[160];
  for (const Check &c : p.chk) {
    if (c.flag != F_CHECK_PMEM && c.flag != F_CHECK_XMEM) continue;
    std::snprintf(buf, sizeof buf, "%s %zu 0x%03x %s %ld%s%s\n", c.flag == F_CHECK_PMEM ? "CHECK_PMEM" : "CHECK_XMEM",
                  c.line, c.addr, how_name(c.how), c.cap >= 0 ? long(p.cap[size_t(c.cap)].tag) : -1L,
                  c.why.empty() ? "" : " ", c.why.c_str());
    out += buf;
  }
  return out;
}

// The command stream as a core_prog_tb program (pcie/python: Encoded.tb_program()): the control
// words as the device plays them, every non-memory check where it was, each memory check on the
// entry whose read verifies it; one verified at the source or unverifiable stays on its own line
// if that line still addresses its word.
void write_tb(const Program &p, const std::string &dir) {
  const size_t n = p.lines.size();
  const unsigned mem = (1u << F_CHECK_PMEM) | (1u << F_CHECK_XMEM);
  std::vector<unsigned> flags(n);
  for (size_t i = 0; i < n; i++) flags[i] = p.lines[i].flags & ~mem;
  std::map<size_t, std::map<int, const U256 *>> per_line;
  for (const Check &c : p.chk) {
    size_t line = c.line;
    if (c.flag == F_CHECK_PMEM || c.flag == F_CHECK_XMEM) {
      uint64_t w = p.cmds[line].w0 & WELSI_CMD_INST_MASK;
      unsigned a = c.flag == F_CHECK_XMEM ? xaddr(w) : paddr(w);
      if (c.how == H_EXACT || c.how == H_LATER || c.how == H_EARLIER) line = p.cap[size_t(c.cap)].tag;
      else if (a != c.addr) continue;
    }
    per_line[line][c.flag] = &c.value;
  }
  std::string expect;
  for (auto &pl : per_line)
    for (int fb : {F_CHECK_SFP, F_CHECK_PMEM, F_CHECK_XMEM, F_CHECK_MODE_ERR}) {
      auto it = pl.second.find(fb);
      if (it == pl.second.end()) continue;
      flags[pl.first] |= 1u << fb;
      std::string h = hex(*it->second, 256);
      size_t nz = h.find_first_not_of('0');
      expect += (nz == std::string::npos ? "0" : h.substr(nz)) + "\n";
    }
  if (::mkdir(dir.c_str(), 0777) != 0 && errno != EEXIST) refuse("cannot create " + dir);
  FILE *f = std::fopen((dir + "/program.txt").c_str(), "w");
  if (!f) refuse("cannot write " + dir + "/program.txt");
  std::fprintf(f, "#! name %s\n#! macs %ld\n#! static\n# welsi-play --dump-tb: the command entries as the device plays them\n",
               p.name.c_str(), p.macs);
  for (size_t i = 0; i < n; i++) {
    if (p.lines[i].quiet) std::fprintf(f, "#! quiet\n");
    std::fprintf(f, "%02x %011" PRIx64 " %08x\n", flags[i], uint64_t(p.cmds[i].w0 & WELSI_CMD_INST_MASK), p.cmds[i].d_xmem);
  }
  std::fclose(f);
  f = std::fopen((dir + "/expect.txt").c_str(), "w");
  if (!f) refuse("cannot write " + dir + "/expect.txt");
  std::fputs(expect.c_str(), f);
  std::fclose(f);
}

// ---------------------------------------------------------------- host side
const uint64_t kProgBase = 0x0000004000000000ull;
const uint64_t kResBase  = 0x0000008000000000ull;

struct Host {
  const std::vector<welsi_cmd> *prog = nullptr;
  std::vector<welsi_res> res;
  int level = 0, rises = 0, falls = 0;
  bool dma_fault = false;
};

int host_read(void *o, uint64_t addr, void *buf, size_t len) {
  Host *h = static_cast<Host *>(o);
  size_t size = h->prog->size() * sizeof(welsi_cmd);
  if (addr < kProgBase || addr - kProgBase > size || len > size - (addr - kProgBase)) {
    h->dma_fault = true;
    return -1;
  }
  std::memcpy(buf, reinterpret_cast<const uint8_t *>(h->prog->data()) + (addr - kProgBase), len);
  return 0;
}

int host_write(void *o, uint64_t addr, const void *buf, size_t len) {
  Host *h = static_cast<Host *>(o);
  size_t size = h->res.size() * sizeof(welsi_res);
  if (addr < kResBase || addr - kResBase > size || len > size - (addr - kResBase)) {
    h->dma_fault = true;
    return -1;
  }
  std::memcpy(reinterpret_cast<uint8_t *>(h->res.data()) + (addr - kResBase), buf, len);
  return 0;
}

void host_irq(void *o, int level) {
  Host *h = static_cast<Host *>(o);
  if (level == h->level) h->dma_fault = true;     // must be called on changes only
  h->level = level;
  (level ? h->rises : h->falls)++;
}

int popcount_caps(uint64_t w) { return __builtin_popcountll(w & WELSI_CMD_CAP_MASK); }

void usage() {
  std::fprintf(stderr,
               "usage: welsi-play DIR [--psum-bw 16|24] [--chunk N | --split-seed S [--split-max M]]\n"
               "                  [--link gen4x4|gen1x1|...|none] [--clk-hz HZ]\n"
               "                  [--dump-bin prog.bin] [--dump-res res.bin] [--dump-checks FILE] [--dump-tb DIR]\n"
               "                  [--translate-only] [--strict] [--max-report N] [-q]\n");
  std::exit(2);
}

}  // namespace

int main(int argc, char **argv) {
  std::string dir, dump_bin, dump_res, dump_checks, dump_tb;
  int psum_bw = 24, max_report = 5;
  bool translate_only = false, strict = false;
  uint64_t chunk = 0, split_max = 300;
  bool split = false, quiet = false;
  uint64_t seed = 0;
  std::string link_arg;
  double clk_arg = 0;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) usage();
      return argv[++i];
    };
    if (a == "--psum-bw") psum_bw = std::atoi(val().c_str());
    else if (a == "--chunk") chunk = std::strtoull(val().c_str(), nullptr, 0);
    else if (a == "--split-seed") { split = true; seed = std::strtoull(val().c_str(), nullptr, 0); }
    else if (a == "--split-max") split_max = std::strtoull(val().c_str(), nullptr, 0);
    else if (a == "--dump-bin") dump_bin = val();
    else if (a == "--dump-res") dump_res = val();
    else if (a == "--dump-checks") dump_checks = val();
    else if (a == "--dump-tb") dump_tb = val();
    else if (a == "--translate-only") translate_only = true;
    else if (a == "--strict") strict = true;
    else if (a == "--naive-reads") g_naive = true;
    else if (a == "--max-report") max_report = std::atoi(val().c_str());
    else if (a == "--link") link_arg = val();
    else if (a == "--clk-hz") {
      std::string v = val();
      char *e;
      clk_arg = std::strtod(v.c_str(), &e);
      if (*e || clk_arg < 1 || clk_arg > 4294967295.0) usage();
    }
    else if (a == "-q" || a == "--quiet") quiet = true;
    else if (a == "-h" || a == "--help") usage();
    else if (!a.empty() && a[0] == '-') usage();
    else if (dir.empty()) dir = a;
    else usage();
  }
  if (dir.empty() || (psum_bw != 16 && psum_bw != 24) || (split && split_max == 0)) usage();

  Program p;
  read_program(dir, p);
  translate(p, read_expect(dir), psum_bw);
  if (!dump_bin.empty()) {
    FILE *f = std::fopen(dump_bin.c_str(), "wb");
    if (!f || std::fwrite(p.cmds.data(), sizeof(welsi_cmd), p.cmds.size(), f) != p.cmds.size())
      refuse("cannot write " + dump_bin);
    std::fclose(f);
  }
  if (!dump_checks.empty()) {
    FILE *f = std::fopen(dump_checks.c_str(), "w");
    std::string t = checks_text(p);
    if (!f || std::fwrite(t.data(), 1, t.size(), f) != t.size()) refuse("cannot write " + dump_checks);
    std::fclose(f);
  }
  if (!dump_tb.empty()) write_tb(p, dump_tb);
  // the accounting of the memory checks (device.md 4)
  int acc[2][5] = {{0}};
  for (const Check &c : p.chk)
    if (c.flag == F_CHECK_XMEM || c.flag == F_CHECK_PMEM) acc[c.flag == F_CHECK_PMEM][c.how]++;
  int n_unverifiable = acc[0][H_UNVERIFIABLE] + acc[1][H_UNVERIFIABLE];
  auto acc_line = [&]() {
    std::printf("memory checks: xmem %d (exact %d, later %d, earlier %d, source %d, unverifiable %d), "
                "pmem %d (exact %d, later %d, earlier %d, source %d, unverifiable %d)\n",
                p.n_xmem, acc[0][0], acc[0][1], acc[0][2], acc[0][3], acc[0][4],
                p.n_pmem, acc[1][0], acc[1][1], acc[1][2], acc[1][3], acc[1][4]);
    for (const Check &c : p.chk)
      if (c.how == H_UNVERIFIABLE)
        std::printf("UNVERIFIABLE %s at entry %zu (program line %d) %s[0x%03x]: %s\n",
                    c.flag == F_CHECK_PMEM ? "CHECK_PMEM" : "CHECK_XMEM", c.line, p.lines[c.line].fileline,
                    c.flag == F_CHECK_PMEM ? "pmem" : "xmem", c.addr,
                    c.why == "ofifo" ? "a psum store from the OFIFO (no capture of pmem_d), no idle safe pmem cycle "
                                       "while the word is unchanged" : "the program never writes this word");
  };
  if (translate_only) {
    std::printf("translated %s: entries %zu  results %zu  reads put into idle cycles: xmem %d, pmem %d\n",
                p.name.c_str(), p.cmds.size(), p.cap.size(), p.conv_x, p.conv_p);
    acc_line();
    return 0;
  }

  // jobs
  std::vector<std::pair<size_t, size_t>> jobs;     // [begin, end)
  size_t N = p.cmds.size();
  std::mt19937_64 rng(seed);
  for (size_t b = 0; b < N || (N == 0 && jobs.empty());) {
    size_t len = N - b;
    if (split) len = std::min<size_t>(len, 1 + rng() % split_max);
    else if (chunk) len = std::min<size_t>(len, chunk);
    jobs.push_back({b, b + len});
    b += len;
    if (N == 0) break;
  }

  Host h;
  h.prog = &p.cmds;
  h.res.assign(p.cap.size(), welsi_res{});
  welsi_host_ops_t ops = {&h, host_read, host_write, host_irq};
  welsi_dev_t *dev = welsi_dev_create_bw(&ops, psum_bw);
  if (!dev) refuse("this build has no psum_bw " + std::to_string(psum_bw) + " model");
  // which link: --link, else $WELSI_LINK (the library applied it), else the default
  int lgen = 4, lwidth = 4;
  {
    const char *src = !link_arg.empty() ? link_arg.c_str() : std::getenv("WELSI_LINK");
    int g, w;
    if (src && *src && welsi_parse_link(src, &g, &w) == 0) {
      lgen = g;
      lwidth = w;
    } else if (!link_arg.empty()) {
      std::fprintf(stderr, "welsi-play: bad --link %s (gen1..5 x 1|2|4|8|16, or none)\n", link_arg.c_str());
      return 2;
    }
  }
  if (clk_arg > 0) welsi_dev_set_clk_hz(dev, uint32_t(clk_arg + 0.5));
  welsi_dev_set_link(dev, lgen, lwidth);
  uint32_t clk_hz = welsi_dev_mmio_read(dev, WELSI_REG_CLK_HZ);
  uint64_t job_clocks = 0;

  int errors = 0;
  auto fail = [&](const std::string &m) {
    errors++;
    std::printf("ERROR %s\n", m.c_str());
  };
  bool mode_err_seen = false;
  uint64_t res_off = 0;
  auto t0 = std::chrono::steady_clock::now();
  uint64_t clocks0 = welsi_dev_bus_clocks(dev);
  for (size_t j = 0; j < jobs.size(); j++) {
    size_t b = jobs[j].first, e = jobs[j].second;
    uint32_t ncap = 0;
    for (size_t k = b; k < e; k++) ncap += popcount_caps(p.cmds[k].w0);
    uint64_t pa = kProgBase + b * sizeof(welsi_cmd), ra = kResBase + res_off * sizeof(welsi_res);
    welsi_dev_mmio_write(dev, WELSI_REG_PROG_ADDR_LO, uint32_t(pa));
    welsi_dev_mmio_write(dev, WELSI_REG_PROG_ADDR_HI, uint32_t(pa >> 32));
    welsi_dev_mmio_write(dev, WELSI_REG_PROG_LEN, uint32_t(e - b));
    welsi_dev_mmio_write(dev, WELSI_REG_RES_ADDR_LO, uint32_t(ra));
    welsi_dev_mmio_write(dev, WELSI_REG_RES_ADDR_HI, uint32_t(ra >> 32));
    welsi_dev_mmio_write(dev, WELSI_REG_RES_CAP, ncap);
    int rises = h.rises;
    welsi_dev_mmio_write(dev, WELSI_REG_CTRL, WELSI_CTRL_START | WELSI_CTRL_IRQ_EN);
    while (welsi_dev_busy(dev)) welsi_dev_step(dev, 1u << 20);
    uint32_t st = welsi_dev_mmio_read(dev, WELSI_REG_STATUS);
    uint32_t err = welsi_dev_mmio_read(dev, WELSI_REG_ERR);
    uint32_t cnt = welsi_dev_mmio_read(dev, WELSI_REG_RES_COUNT);
    uint32_t done = welsi_dev_mmio_read(dev, WELSI_REG_CMD_DONE);
    uint64_t jc = welsi_dev_mmio_read(dev, WELSI_REG_JOB_CLOCKS_LO);
    jc |= uint64_t(welsi_dev_mmio_read(dev, WELSI_REG_JOB_CLOCKS_HI)) << 32;
    job_clocks += jc;
    std::string jn = "job " + std::to_string(j) + " (entries " + std::to_string(b) + ".." +
                     std::to_string(e) + ")";
    if (h.rises != rises + 1 || h.level != 1) fail(jn + ": no interrupt at the end");
    if (jc < done) fail(jn + ": JOB_CLOCKS " + std::to_string(jc) + " < CMD_DONE " + std::to_string(done));
    if ((st & (WELSI_STATUS_BUSY | WELSI_STATUS_DONE)) != WELSI_STATUS_DONE)
      fail(jn + ": STATUS " + std::to_string(st) + " after the interrupt");
    if (err & ~WELSI_ERR_MODE) fail(jn + ": ERR = " + std::to_string(err));
    if (err & WELSI_ERR_MODE) mode_err_seen = true;
    if (cnt != ncap) fail(jn + ": RES_COUNT " + std::to_string(cnt) + ", expected " + std::to_string(ncap));
    if (done != e - b) fail(jn + ": CMD_DONE " + std::to_string(done) + ", expected " + std::to_string(e - b));
    welsi_dev_mmio_write(dev, WELSI_REG_ERR, err);
    welsi_dev_mmio_write(dev, WELSI_REG_IRQ_STATUS, WELSI_IRQ_DONE);
    if (h.level != 0) fail(jn + ": interrupt line still high after IRQ_STATUS W1C");
    res_off += ncap;
  }
  auto t1 = std::chrono::steady_clock::now();
  uint64_t bus = welsi_dev_bus_clocks(dev) - clocks0;
  uint64_t cyc = welsi_dev_mmio_read(dev, WELSI_REG_CYCLES_LO);
  cyc |= uint64_t(welsi_dev_mmio_read(dev, WELSI_REG_CYCLES_HI)) << 32;
  if (welsi_dev_mmio_read(dev, WELSI_REG_STATUS) & WELSI_STATUS_MODE_ERR) mode_err_seen = true;
  welsi_dev_destroy(dev);
  if (h.dma_fault) fail("a DMA access outside the buffers, or an irq call without a change");
  if (cyc != N) fail("CYCLES " + std::to_string(cyc) + " != entries " + std::to_string(N));

  // ---------------------------------------------------------------- compare
  int mismatches = 0;
  long first_mm = -1;
  auto mismatch = [&](uint32_t tag, const std::string &what, const std::string &expv, const std::string &act) {
    mismatches++;
    if (first_mm < 0) first_mm = tag;
    if (mismatches <= max_report)
      std::printf("MISMATCH %s at entry %u (program line %d)\n  expected %s\n  actual   %s\n",
                  what.c_str(), tag, p.lines[tag].fileline, expv.c_str(), act.c_str());
  };
  auto value = [&](size_t i) {
    U256 v{0, 0, 0, 0};
    std::memcpy(v.data(), h.res[i].data, sizeof h.res[i].data);
    return v;
  };
  const int pw = 8 * psum_bw;
  // the result stream: kinds, tags, reserved bytes, zero-extended data
  bool stream_ok = true;
  for (size_t i = 0; i < p.cap.size() && i < res_off; i++) {
    const Capture &x = p.cap[i];
    const welsi_res &r = h.res[i];
    if (r.kind != x.kind || r.tag != x.tag || r.rsvd[0] || r.rsvd[1] || r.rsvd[2]) {
      mismatch(x.tag, "result", "kind " + std::to_string(x.kind) + " tag " + std::to_string(x.tag),
               "kind " + std::to_string(r.kind) + " tag " + std::to_string(r.tag));
      stream_ok = false;
      continue;
    }
    int width = (x.kind == WELSI_RES_SFP || x.kind == WELSI_RES_PQ) ? pw : (x.kind == WELSI_RES_STAT) ? 2 : 32;
    U256 v = value(i);
    if (mask_bits(v, width) != v) { mismatch(x.tag, "result data", "zero-extended", hex(v, 192)); stream_ok = false; }
  }
  // every check through the capture that verifies it
  int verified = 0;
  if (stream_ok)
    for (const Check &c : p.chk) {
      if (c.cap < 0 || size_t(c.cap) >= res_off) continue;
      const Capture &x = p.cap[size_t(c.cap)];
      int bits = (x.kind == WELSI_RES_SFP || x.kind == WELSI_RES_PQ) ? pw : (x.kind == WELSI_RES_STAT) ? 1 : 32;
      U256 a = mask_bits(value(size_t(c.cap)), bits), e = mask_bits(c.value, bits);
      verified++;
      if (a != e) {
        static const char *nm[] = {"", "sfp_out", "", "", "mode_err", "pmem", "xmem"};
        std::string what = std::string(nm[c.flag]) + (c.how == H_EXACT ? "" : std::string(" (") + how_name(c.how) +
                           ", check on program line " + std::to_string(p.lines[c.line].fileline) + ")");
        mismatch(x.tag, what, hex(e, bits), hex(a, bits));
      }
    }
  // CHECK_XSRC: the code written must be what the program reads back from that address later
  // (an XQ capture before the address is rewritten)
  size_t xsrc_cross = 0;
  if (stream_ok)
    for (size_t i = 0; i < p.cap.size() && i < res_off; i++) {
      const Capture &x = p.cap[i];
      if (x.kind != WELSI_RES_XD || x.pair < 0 || size_t(x.pair) >= res_off) continue;
      if (p.lines[x.tag].flags & (1u << F_CHECK_XSRC)) xsrc_cross++;
      if (std::memcmp(h.res[i].data, h.res[size_t(x.pair)].data, 4) != 0) {
        U256 cv{0, 0, 0, 0}, qv{0, 0, 0, 0};
        std::memcpy(cv.data(), h.res[i].data, 4);
        std::memcpy(qv.data(), h.res[size_t(x.pair)].data, 4);
        mismatch(x.tag, "xmem<-code_out", hex(cv, 32) + " (written)", hex(qv, 32) + " (read back)");
      }
    }
  if (res_off != p.cap.size()) fail("results " + std::to_string(res_off) + " != captures " + std::to_string(p.cap.size()));
  if (mode_err_seen && p.expect_err1 == 0)
    fail("mode_err rose during the run, but the program expects no mode error");
  if (p.checks == 0) fail("the program contains no checks");
  if (strict && n_unverifiable) fail(std::to_string(n_unverifiable) + " unverifiable check(s) (--strict)");

  if (!dump_res.empty()) {
    FILE *f = std::fopen(dump_res.c_str(), "wb");
    if (!f || std::fwrite(h.res.data(), sizeof(welsi_res), res_off, f) != res_off) {
      std::fprintf(stderr, "welsi-play: cannot write %s\n", dump_res.c_str());
      errors++;
    }
    if (f) std::fclose(f);
  }

  double secs = std::chrono::duration<double>(t1 - t0).count();
  bool pass = errors == 0 && mismatches == 0;
  if (quiet && pass && n_unverifiable) acc_line();      // never silent about these
  if (!quiet || !pass) {
    std::printf("---- welsi-play report: %s (psum_bw %d, %zu job%s)\n", p.name.c_str(), psum_bw,
                jobs.size(), jobs.size() == 1 ? "" : "s");
    std::printf("entries %zu  results %" PRIu64 "  checks %d (sfp %d, pmem %d, xmem %d, mode_err %d, xsrc %d of which %zu read back)\n",
                N, res_off, p.checks, p.n_sfp, p.n_pmem, p.n_xmem, p.n_mode, p.n_xsrc, xsrc_cross);
    std::printf("verified %d of %zu expect.txt checks; reads put into idle cycles: xmem %d, pmem %d\n",
                verified, p.chk.size(), p.conv_x, p.conv_p);
    acc_line();
    std::printf("cycles %" PRIu64 " (core_prog_tb: %" PRIu64 ")  mismatches %d  first mismatch at entry %ld\n",
                cyc, cyc + 2, mismatches, first_mm);
    std::printf("sim %.3f s  %.0f core cycles/s  (bus clocks %" PRIu64 ")\n", secs,
                secs > 0 ? double(cyc) / secs : 0.0, bus);
    LinkModel lm;
    lm.configure(lgen, lwidth, clk_hz ? clk_hz : 1);
    char lname[48];
    if (lgen) std::snprintf(lname, sizeof lname, "gen%dx%d, %.2f GB/s", lgen, lwidth, lm.bytes_per_second() / 1e9);
    else std::snprintf(lname, sizeof lname, "no limit");
    std::printf("modelled hw: job clocks %" PRIu64 " = %.3f ms at %.3f MHz, link %s; core clock ran %.1f%% of them\n",
                job_clocks, clk_hz ? 1e3 * double(job_clocks) / clk_hz : 0.0, clk_hz / 1e6, lname,
                job_clocks ? 100.0 * double(cyc) / double(job_clocks) : 0.0);
  }
  std::printf("%s welsi-play %s cycles %" PRIu64 " cps %.0f\n", pass ? "PASS" : "FAIL",
              p.name.c_str(), cyc, secs > 0 ? double(cyc) / secs : 0.0);
  return pass ? 0 : 1;
}
