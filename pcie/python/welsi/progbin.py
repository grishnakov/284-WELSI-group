"""program.txt lines -> struct welsi_cmd entries (pcie/docs/device.md sections 4 and 5), plus the
table of captures the device will return and which expect.txt check each one verifies.

    enc = encode(prog)              # prog: welsi.asm.Program (assembled or read from a directory)
    enc.cmds                        # numpy array of hw.CMD_DTYPE, tag = 0-based program line index
    results = device.run(enc.cmds)  # numpy array of hw.RES_DTYPE
    rep = enc.verify(results)       # every check against expect.txt (and XD against its XQ)

Mapping (device.md 5):
  RESET              WELSI_CMD_RESET
  CHECK_SFP          CAP_SFP, compared with the next expect.txt value (psum lanes)
  CHECK_XSRC         CAP_XD: the word on its way into xmem. expect.txt has no value for it; it is
                     compared with a later XQ capture of the same address when there is one before
                     any other write to that address, else by the caller (the runtime compares it
                     with the reference codes)
  CHECK_XMEM/PMEM    a real SRAM read + CAP_XQ / CAP_PQ, placed by the check resolution of
                     device.md 4 (below); or a capture of the word where the program wrote it
  CHECK_MODE_ERR     CAP_STAT, bit 0 compared with the expect.txt value
  WAIT_QUIET/OFIFO   rejected (assemble with --static)

Check resolution (device.md 4), per SRAM port, identical to pcie/sim/welsi_play.cpp (the two are
cross-checked byte for byte: prog.bin and the check map, tests/test_sim.py):

  core_prog_tb's CHECK_XMEM / CHECK_PMEM on line n compares mem[A] after the edge that ends cycle
  n-1 (A = the line's address field). Between the last write of A before n (w) and the next write
  of A at or after n (v) every read of A returns that value, so a read of A in any cycle s with
  w < s < v, captured after its edge, verifies the check. A read may be put into cycle s only if
  the port is idle there and the read changes nothing the program computes: the SRAM output is
  mem[last read address] (hardware/rtl/memory), and its consumers are l0_wr / ififo_wr (xmem_q),
  acc under MAXPOOL (xmem_q) and acc otherwise (pmem_q). So s is safe if no consumer of that
  output comes after s up to and including the next real read, or if the last real read before s
  read A and A was not written since (the output is the same word either way).

  1. A line that already reads A is captured as it is (exact).
  2. Every other check gets a slot by maximum bipartite matching (augmenting paths, checks in line
     order) over its candidate slots: its own line if idle and safe (exact), then idle safe cycles
     after it up to v-1 (later), then before it down to w+1 (earlier), at most K_CAND per side and
     SPAN cycles scanned per side.
  3. A check without a slot is verified at the source when the device can capture the word the
     program wrote at w: xmem by CAP_XD (xmem_d), pmem by CAP_SFP when pmem_d = sfp_out at w (no
     ofifo_rd in cycle w-1, corelet.v), which also verifies that the word stayed (no write in
     between, by the definition of w).
  4. Otherwise it is unverifiable and reported by name (a psum store from the OFIFO: the device has
     no capture of ofifo_out; or a word the program never wrote).
No entry is added or removed: the program keeps its timing (device.md 2).
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field

import numpy as np

from . import hw
from ._compiler import inst_bits
from .asm import (F_CHECK_MODE_ERR, F_CHECK_PMEM, F_CHECK_SFP, F_CHECK_XMEM, F_CHECK_XSRC, F_RESET,
                  WAIT_MASK, Program)

SFU_OP_MAXPOOL = 3
K_CAND = 64            # candidate slots per side (later, earlier) of one check
SPAN = 4096            # cycles scanned per side
KIND_FLAG = {hw.RES_SFP: F_CHECK_SFP, hw.RES_XD: F_CHECK_XSRC, hw.RES_XQ: F_CHECK_XMEM,
             hw.RES_PQ: F_CHECK_PMEM, hw.RES_STAT: F_CHECK_MODE_ERR}
CAP_BIT = {hw.RES_SFP: hw.CMD_CAP_SFP, hw.RES_XD: hw.CMD_CAP_XD, hw.RES_XQ: hw.CMD_CAP_XQ,
           hw.RES_PQ: hw.CMD_CAP_PQ, hw.RES_STAT: hw.CMD_CAP_STAT}
CHECK_NAME = {F_CHECK_SFP: "CHECK_SFP", F_CHECK_PMEM: "CHECK_PMEM", F_CHECK_XMEM: "CHECK_XMEM",
              F_CHECK_MODE_ERR: "CHECK_MODE_ERR"}
HOWS = ("exact", "later", "earlier", "source", "unverifiable")


class EncodeError(ValueError):
    pass


class ResultError(RuntimeError):
    """The result stream does not have the captures the program asked for."""


def _bit(name):
    return 1 << inst_bits()[name][1]


def _field(name):
    hi, lo = inst_bits()[name]
    return lo, (1 << (hi - lo + 1)) - 1


@dataclass
class Encoded:
    """Command entries, one row per capture (result order) and one row per expect.txt check."""
    cmds: np.ndarray                    # hw.CMD_DTYPE [n]
    cap_line: np.ndarray                # int64 [m] entry (= tag) of each capture
    cap_kind: np.ndarray                # uint8 [m] hw.RES_*
    cap_expect: list                    # int or None per capture: the expect value of the first check it verifies
    cap_addr: np.ndarray                # int64 [m] SRAM address for XD / XQ / PQ, else -1
    cap_pair: np.ndarray                # int64 [m] XD: index of the XQ capture that must equal it, else -1
    psum_bw: int = 24
    converted: dict = field(default_factory=dict)   # {"xmem": n, "pmem": n} reads put into idle cycles
    unused_expects: int = 0             # expect.txt values left over (a note, as welsi-play)
    cap_check: np.ndarray | None = None   # int64 [m] first check this capture verifies, else -1
    chk_line: np.ndarray | None = None    # int64 [k] program line of each check (core_prog_tb's line)
    chk_flag: np.ndarray | None = None    # int64 [k] F_CHECK_SFP / PMEM / XMEM / MODE_ERR
    chk_expect: list = field(default_factory=list)  # int per check
    chk_addr: np.ndarray | None = None    # int64 [k] SRAM address of a memory check, else -1
    chk_cap: np.ndarray | None = None     # int64 [k] the capture that verifies it, -1 = unverifiable
    chk_how: list = field(default_factory=list)     # per check: HOWS
    chk_why: list = field(default_factory=list)     # per check: '' or why it is unverifiable

    @property
    def n_results(self) -> int:
        return len(self.cap_line)

    def counts(self) -> dict:
        return {hw.RES_NAMES[k]: int((self.cap_kind == k).sum()) for k in hw.RES_NAMES}

    def accounting(self) -> dict:
        """{'xmem': {how: n}, 'pmem': {how: n}} for the CHECK_XMEM / CHECK_PMEM checks."""
        out = {"xmem": dict.fromkeys(HOWS, 0), "pmem": dict.fromkeys(HOWS, 0)}
        for f, how in zip(self.chk_flag.tolist(), self.chk_how):
            if f in (F_CHECK_XMEM, F_CHECK_PMEM):
                out["xmem" if f == F_CHECK_XMEM else "pmem"][how] += 1
        return out

    def unverifiable(self) -> list[dict]:
        return [dict(line=int(self.chk_line[i]), check=CHECK_NAME[int(self.chk_flag[i])], addr=int(self.chk_addr[i]),
                     why=self.chk_why[i]) for i, h in enumerate(self.chk_how) if h == "unverifiable"]

    def checks_text(self) -> str:
        """The check map as welsi-play --dump-checks writes it (one memory check per line)."""
        out = []
        for i, f in enumerate(self.chk_flag.tolist()):
            if f not in (F_CHECK_XMEM, F_CHECK_PMEM):
                continue
            c = int(self.chk_cap[i])
            out.append("%s %d 0x%03x %s %d%s\n" % (CHECK_NAME[f], int(self.chk_line[i]), int(self.chk_addr[i]),
                                                   self.chk_how[i], int(self.cap_line[c]) if c >= 0 else -1,
                                                   " " + self.chk_why[i] if self.chk_why[i] else ""))
        return "".join(out)

    def check_stream(self, results: np.ndarray) -> None:
        """The device returned exactly the captures asked for, in order."""
        if len(results) != self.n_results:
            raise ResultError("device returned %d results, the program asks for %d" % (len(results), self.n_results))
        bad = np.nonzero((results["kind"] != self.cap_kind) | (results["tag"] != self.cap_line))[0]
        if len(bad):
            i = int(bad[0])
            raise ResultError("result %d is kind %d tag %d, expected kind %d tag %d (%d such)" % (
                i, results["kind"][i], results["tag"][i], self.cap_kind[i], self.cap_line[i], len(bad)))

    def verify(self, results: np.ndarray) -> dict:
        """Every check against its expect.txt value through the capture that verifies it, and every XD
        with its paired XQ. Returns {'checked', 'unverified' (XD without a pair or a check),
        'unverifiable' (checks the device cannot verify), 'mismatches': [dict], 'per_kind'}."""
        self.check_stream(results)
        vals = result_values(results)
        pw = (1 << (8 * self.psum_bw)) - 1
        width = {hw.RES_SFP: pw, hw.RES_PQ: pw, hw.RES_XQ: 0xFFFFFFFF, hw.RES_XD: 0xFFFFFFFF, hw.RES_STAT: 1}
        mism, checked, unverifiable = [], 0, 0
        for i, c in enumerate(self.chk_cap.tolist()):
            if c < 0:
                unverifiable += 1
                continue
            k = int(self.cap_kind[c])
            want, got = self.chk_expect[i] & width[k], vals[c] & width[k]
            checked += 1
            if got != want:
                mism.append(dict(index=c, line=int(self.cap_line[c]), check_line=int(self.chk_line[i]),
                                 kind=hw.RES_NAMES[k], how=self.chk_how[i], expected="%x" % want, got="%x" % got))
        unverified = 0
        for i in np.nonzero(self.cap_kind == hw.RES_XD)[0].tolist():
            j = int(self.cap_pair[i])
            if j < 0:
                if self.cap_check[i] < 0:
                    unverified += 1
                continue
            checked += 1
            if vals[i] & 0xFFFFFFFF != vals[j] & 0xFFFFFFFF:
                mism.append(dict(index=i, line=int(self.cap_line[i]), check_line=int(self.cap_line[i]), kind="XD",
                                 how="read back", expected="%x" % (vals[j] & 0xFFFFFFFF), got="%x" % (vals[i] & 0xFFFFFFFF)))
        return dict(checked=checked, unverified=unverified, unverifiable=unverifiable, mismatches=mism,
                    per_kind=self.counts(), accounting=self.accounting())

    def tb_program(self, prog: Program) -> Program:
        """The command stream as a core_prog_tb program: every entry's control word as the device
        plays it, every non-memory check where it was, and each memory check on the entry whose
        read verifies it (that line sees the same word: device.md 4). A check verified at the
        source or unverifiable stays on its own line when that line still addresses its word, else
        it is left out. Playing this in core_prog_tb +static proves on the RTL that the inserted
        reads change nothing and that the moved checks read the checked word."""
        n = len(self.cmds)
        inst = (self.cmds["w0"] & np.uint64(hw.CMD_INST_MASK)).astype(np.uint64)
        mem = (1 << F_CHECK_PMEM) | (1 << F_CHECK_XMEM)
        flags = (np.asarray(prog.flags, dtype=np.int64) & ~mem).tolist()
        xa_lo, xa_m = _field("INST_A_XMEM")
        pa_lo, pa_m = _field("INST_A_PMEM")
        per_line = {}                       # line -> {flag: expect}
        for i, f in enumerate(self.chk_flag.tolist()):
            line = int(self.chk_line[i])
            if f in (F_CHECK_SFP, F_CHECK_MODE_ERR):
                per_line.setdefault(line, {})[f] = self.chk_expect[i]
                continue
            lo, m = (xa_lo, xa_m) if f == F_CHECK_XMEM else (pa_lo, pa_m)
            c = int(self.chk_cap[i])
            if self.chk_how[i] in ("exact", "later", "earlier"):
                line = int(self.cap_line[c])
            elif (int(inst[line]) >> lo) & m != int(self.chk_addr[i]):
                continue
            per_line.setdefault(line, {})[f] = self.chk_expect[i]
        expects = []
        for line in sorted(per_line):
            for f in (F_CHECK_SFP, F_CHECK_PMEM, F_CHECK_XMEM, F_CHECK_MODE_ERR):
                if f in per_line[line]:
                    flags[line] |= 1 << f
                    expects.append(_hex(per_line[line][f]))
        return Program(np.asarray(flags, dtype=np.uint8), inst, self.cmds["d_xmem"].astype(np.uint64), expects,
                       prog.name, prog.macs, True, list(prog.quiet))


def _hex(v) -> str:
    return "%x" % v


def result_values(results: np.ndarray) -> list[int]:
    """Each result's 192-bit data field as a Python int (little endian)."""
    data = np.ascontiguousarray(results["data"]).view("<u8").reshape(-1, 3)
    return [int(a) | (int(b) << 64) | (int(c) << 128) for a, b, c in data.tolist()]


def result_lanes(results: np.ndarray, bits: int, lanes: int = 8, signed: bool = False) -> np.ndarray:
    """Data fields as int64 lanes [n, lanes] of `bits` bits (lane 0 in the low bits)."""
    data = np.ascontiguousarray(results["data"]).reshape(-1, 24)
    if bits == 24:
        b = data[:, :3 * lanes].reshape(-1, lanes, 3).astype(np.int64)
        v = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
    elif bits == 4:
        b = data[:, :(lanes + 1) // 2].astype(np.int64)
        v = np.stack([b & 0xF, b >> 4], axis=-1).reshape(-1, 2 * b.shape[1])[:, :lanes]
    else:
        words = result_values(results)
        m = (1 << bits) - 1
        v = np.array([[(w >> (bits * i)) & m for i in range(lanes)] for w in words], dtype=np.int64).reshape(-1, lanes)
    if signed:
        v = np.where(v >= (1 << (bits - 1)), v - (1 << bits), v)
    return v


class _Port:
    """One SRAM port of a program: reads, writes, address fields and the consumers of its output."""

    def __init__(self, inst_l, which):
        lo, m = _field("INST_A_XMEM" if which == "xmem" else "INST_A_PMEM")
        cen = _bit("INST_CEN_XMEM" if which == "xmem" else "INST_CEN_PMEM")
        wen = _bit("INST_WEN_XMEM" if which == "xmem" else "INST_WEN_PMEM")
        acc = _bit("INST_ACC")
        op_lo, op_m = _field("INST_SFU_OP")
        if which == "xmem":
            fifo = _bit("INST_L0_WR") | _bit("INST_IFIFO_WR")
            uses = lambda w: bool(w & fifo) or (bool(w & acc) and ((w >> op_lo) & op_m) == SFU_OP_MAXPOOL)
        else:
            uses = lambda w: bool(w & acc) and ((w >> op_lo) & op_m) != SFU_OP_MAXPOOL
        n = self.n = len(inst_l)
        self.rd = [not w & cen and bool(w & wen) for w in inst_l]
        self.wr = [not w & cen and not w & wen for w in inst_l]
        self.addr = [(w >> lo) & m for w in inst_l]
        self.lo, self.mask, self.cen, self.wen = lo, m, cen, wen
        cons = [uses(w) for w in inst_l]
        self.next_rd = [n] * (n + 1)          # first real read at a cycle >= t
        self.next_use = [n] * (n + 1)         # first consumer at a cycle >= t
        for t in range(n - 1, -1, -1):
            self.next_rd[t] = t if self.rd[t] else self.next_rd[t + 1]
            self.next_use[t] = t if cons[t] else self.next_use[t + 1]
        self.last_rd = [-1] * n               # last real read at a cycle < t
        cur = -1
        self.writes = {}                      # address -> sorted write cycles
        for t in range(n):
            self.last_rd[t] = cur
            if self.rd[t]:
                cur = t
            if self.wr[t]:
                self.writes.setdefault(self.addr[t], []).append(t)

    def prev_write(self, a, t):
        """Last write of `a` at a cycle < t, -1 if none."""
        ws = self.writes.get(a, ())
        i = bisect.bisect_left(ws, t)
        return ws[i - 1] if i else -1

    def next_write(self, a, t):
        """First write of `a` at a cycle >= t, n if none."""
        ws = self.writes.get(a, ())
        i = bisect.bisect_left(ws, t)
        return ws[i] if i < len(ws) else self.n

    def idle(self, t):
        return not self.rd[t] and not self.wr[t]

    def safe(self, t, a):
        """A read of `a` put into idle cycle t changes nothing the program computes."""
        c, r = self.next_use[t + 1], self.next_rd[t + 1]
        if c >= self.n or c > r:
            return True
        q = self.last_rd[t]
        return q >= 0 and self.addr[q] == a and self.next_write(a, q + 1) >= t


class _Cands:
    """Candidate slots of one check, produced lazily in preference order: its own line, then later
    cycles ascending, then earlier cycles descending (device.md 4)."""

    def __init__(self, port, n, a, writes_here):
        self.p, self.n0, self.a = port, n, a
        self.lo = port.prev_write(a, n)                                 # exclusive bounds
        self.hi = n if writes_here else port.next_write(a, n)
        self.items = []
        self.state = 0                                                   # 0 own, 1 later, 2 earlier, 3 done
        self.u, self.k = n, 0
        self.writes_here = writes_here

    def get(self, i):
        while len(self.items) <= i and self.state < 3:
            self._more()
        return self.items[i] if i < len(self.items) else None

    def _more(self):
        p, n = self.p, self.n0
        if self.state == 0:
            if not self.writes_here and p.safe(n, self.a):
                self.items.append(n)
            self.state, self.u, self.k = 1, n + 1, 0
        elif self.state == 1:
            while self.u < self.hi and self.u < p.n and self.k < K_CAND and self.u - n <= SPAN:
                u = self.u
                self.u += 1
                if p.idle(u) and p.safe(u, self.a):
                    self.items.append(u)
                    self.k += 1
                    return
            self.state, self.u, self.k = 2, n - 1, 0
        else:
            while self.u > self.lo and self.k < K_CAND and n - self.u <= SPAN:
                u = self.u
                self.u -= 1
                if p.idle(u) and p.safe(u, self.a):
                    self.items.append(u)
                    self.k += 1
                    return
            self.state = 3


def _match(cands: list[_Cands]) -> dict:
    """Maximum bipartite matching check -> slot (Kuhn: augmenting paths, roots in order, candidates
    in preference order). Returns {check index: slot}."""
    owner, slot = {}, {}
    for root in range(len(cands)):
        visited = set()
        stack, idx, via = [root], [0], []
        done = False
        while stack and not done:
            i = stack[-1]
            d = len(stack) - 1
            pushed = False
            while True:
                s = cands[i].get(idx[d])
                if s is None:
                    break
                idx[d] += 1
                if s in visited:
                    continue
                visited.add(s)
                via.append(s)
                if s not in owner:
                    for j, sj in zip(stack, via):
                        owner[sj] = j
                        slot[j] = sj
                    done = True
                else:
                    stack.append(owner[s])
                    idx.append(0)
                    pushed = True
                break
            if not done and not pushed:
                stack.pop()
                idx.pop()
                if via:
                    via.pop()
    return slot


def encode_slow(prog: Program, psum_bw: int = 24, captures: str = "all", keep_lines=None,
                keep_xd: bool = False) -> Encoded:
    """The original encoder, one Python value per program line (kept as the reference of
    encode(); tests/test_fast_path.py compares them). captures: 'all' = every check of the program is verified as device.md 4 says; 'keep' = only
    the CHECK_SFP lines in keep_lines are captured, every other check flag is dropped (the
    program's computation is unchanged); with keep_xd also every CHECK_XSRC write (CAP_XD: the
    codes a host-spilled program's host keeps)."""
    flags = np.asarray(prog.flags, dtype=np.int64)
    inst = np.asarray(prog.inst, dtype=np.uint64)
    d = np.asarray(prog.d, dtype=np.uint64)
    n = len(flags)
    if np.any(flags & WAIT_MASK):
        i = int(np.nonzero(flags & WAIT_MASK)[0][0])
        raise EncodeError("program line %d has a WAIT bit: the device plays static programs only "
                          "(assemble with --static)" % i)
    if np.any(inst > np.uint64(hw.CMD_INST_MASK)):
        raise EncodeError("program line %d: control word wider than 43 bits" % int(np.nonzero(inst > np.uint64(hw.CMD_INST_MASK))[0][0]))
    if np.any(d > np.uint64(0xFFFFFFFF)):
        raise EncodeError("program line %d: d_xmem wider than 32 bits" % int(np.nonzero(d > np.uint64(0xFFFFFFFF))[0][0]))
    if captures not in ("all", "keep"):
        raise ValueError("captures must be 'all' or 'keep'")
    keep = set(int(i) for i in keep_lines) if keep_lines is not None else set()
    fl = flags.tolist()
    inst_l = [int(w) for w in inst.tolist()]
    x_src = _bit("INST_X_SRC")
    ofifo_rd = _bit("INST_OFIFO_RD")

    # the checks, with their expect.txt values in core_prog_tb's order
    exp_iter = iter(prog.expects)
    chk_line, chk_flag, chk_expect = [], [], []
    for i in range(n):
        f = fl[i]
        for fb in (F_CHECK_SFP, F_CHECK_PMEM, F_CHECK_XMEM, F_CHECK_MODE_ERR):
            if f & (1 << fb):
                try:
                    e = int(next(exp_iter), 16)
                except StopIteration:
                    raise EncodeError("expect.txt ran out at program line %d" % i) from None
                chk_line.append(i)
                chk_flag.append(fb)
                chk_expect.append(e)
    unused = sum(1 for _ in exp_iter)
    nk = len(chk_line)
    chk_addr = [-1] * nk
    chk_how = [""] * nk
    chk_why = [""] * nk
    chk_at = [(-1, -1)] * nk                 # (entry, result kind) of the capture that verifies it

    caps = [0] * n                           # capture bits per entry
    new_inst = list(inst_l)
    for i in range(n):
        if fl[i] & (1 << F_CHECK_XSRC) and (captures == "all" or keep_xd):
            w = inst_l[i]
            if not (w & x_src) or w & (_bit("INST_CEN_XMEM") | _bit("INST_WEN_XMEM")):
                raise EncodeError("program line %d: CHECK_XSRC on a word that is not an x_src = 1 xmem write" % i)
            caps[i] |= hw.CMD_CAP_XD
    conv = {"xmem": 0, "pmem": 0}
    for k in range(nk):
        f, line = chk_flag[k], chk_line[k]
        if f == F_CHECK_SFP:
            if captures == "all" or line in keep:
                caps[line] |= hw.CMD_CAP_SFP
                chk_at[k] = (line, hw.RES_SFP)
                chk_how[k] = "exact"
        elif f == F_CHECK_MODE_ERR:
            if captures == "all":
                caps[line] |= hw.CMD_CAP_STAT
                chk_at[k] = (line, hw.RES_STAT)
                chk_how[k] = "exact"
    if captures == "all":
        for which, fb, kind, cap in (("xmem", F_CHECK_XMEM, hw.RES_XQ, hw.CMD_CAP_XQ),
                                     ("pmem", F_CHECK_PMEM, hw.RES_PQ, hw.CMD_CAP_PQ)):
            port = _Port(inst_l, which)
            todo, cands = [], []
            for k in range(nk):
                if chk_flag[k] != fb:
                    continue
                line = chk_line[k]
                a = port.addr[line]
                chk_addr[k] = a
                if port.rd[line]:                       # 1. the line reads A: captured as it is
                    caps[line] |= cap
                    chk_at[k] = (line, kind)
                    chk_how[k] = "exact"
                    continue
                todo.append(k)
                cands.append(_Cands(port, line, a, port.wr[line]))
            slot = _match(cands)
            for j, k in enumerate(todo):
                line, a = chk_line[k], chk_addr[k]
                s = slot.get(j)
                if s is not None:                       # 2. a read in slot s
                    new_inst[s] = (new_inst[s] & ~(port.cen | (port.mask << port.lo))) | port.wen | (a << port.lo)
                    caps[s] |= cap
                    conv[which] += 1
                    chk_at[k] = (s, kind)
                    chk_how[k] = "exact" if s == line else ("later" if s > line else "earlier")
                    continue
                w = port.prev_write(a, line)            # 3. at the source
                if w < 0:
                    chk_how[k], chk_why[k] = "unverifiable", "unwritten"
                elif which == "xmem":
                    caps[w] |= hw.CMD_CAP_XD
                    chk_at[k] = (w, hw.RES_XD)
                    chk_how[k] = "source"
                elif w >= 1 and (not inst_l[w - 1] & ofifo_rd or fl[w - 1] & (1 << F_RESET)):
                    caps[w] |= hw.CMD_CAP_SFP
                    chk_at[k] = (w, hw.RES_SFP)
                    chk_how[k] = "source"
                else:                                   # 4. a psum store from the OFIFO
                    chk_how[k], chk_why[k] = "unverifiable", "ofifo"

    # captures in result order: by entry, within one entry SFP, XD, XQ, PQ, STAT
    xa_lo, xa_m = _field("INST_A_XMEM")
    pa_lo, pa_m = _field("INST_A_PMEM")
    cap_line, cap_kind, cap_addr = [], [], []
    index = {}
    for e in range(n):
        if not caps[e]:
            continue
        for bit, kind in hw.CAP_ORDER:
            if caps[e] & bit:
                index[(e, kind)] = len(cap_line)
                cap_line.append(e)
                cap_kind.append(kind)
                w = new_inst[e]
                cap_addr.append((w >> xa_lo) & xa_m if kind in (hw.RES_XD, hw.RES_XQ)
                                else (w >> pa_lo) & pa_m if kind == hw.RES_PQ else -1)
    m = len(cap_line)
    chk_cap = [index[at] if at[0] >= 0 else -1 for at in chk_at]
    cap_check = [-1] * m
    cap_expect = [None] * m
    for k, c in enumerate(chk_cap):
        if c >= 0 and cap_check[c] < 0:
            cap_check[c] = k
            cap_expect[c] = chk_expect[k]
    # XD pairing: the first later XQ capture of the address before the address is written again
    cap_pair = [-1] * m
    pending = {}
    xw = _bit("INST_CEN_XMEM") | _bit("INST_WEN_XMEM")
    for e in range(n):
        w = new_inst[e]
        a = (w >> xa_lo) & xa_m
        c = index.get((e, hw.RES_XQ))
        if c is not None and a in pending:
            cap_pair[pending.pop(a)] = c
        if not w & xw:                          # an xmem write (CEN 0, WEN 0)
            pending.pop(a, None)
        c = index.get((e, hw.RES_XD))
        if c is not None:
            pending[a] = c

    w0 = np.asarray(new_inst, dtype=np.uint64)
    w0[(flags & (1 << F_RESET)) != 0] |= np.uint64(hw.CMD_RESET)
    w0 |= np.asarray(caps, dtype=np.uint64)
    cmds = np.zeros(n, dtype=hw.CMD_DTYPE)
    cmds["w0"] = w0
    cmds["d_xmem"] = d.astype(np.uint32)
    cmds["tag"] = np.arange(n, dtype=np.uint32)
    if captures == "keep":                      # dropped checks: nothing verifies them, by request
        keep_k = [k for k in range(nk) if chk_at[k][0] >= 0]
    else:
        keep_k = list(range(nk))
    renum = {k: j for j, k in enumerate(keep_k)}
    sel = lambda xs: [xs[k] for k in keep_k]
    return Encoded(cmds, np.asarray(cap_line, dtype=np.int64), np.asarray(cap_kind, dtype=np.uint8), cap_expect,
                   np.asarray(cap_addr, dtype=np.int64), np.asarray(cap_pair, dtype=np.int64), psum_bw, conv,
                   unused_expects=unused,
                   cap_check=np.asarray([renum.get(c, -1) for c in cap_check], dtype=np.int64),
                   chk_line=np.asarray(sel(chk_line), dtype=np.int64), chk_flag=np.asarray(sel(chk_flag), dtype=np.int64),
                   chk_expect=sel(chk_expect), chk_addr=np.asarray(sel(chk_addr), dtype=np.int64),
                   chk_cap=np.asarray(sel(chk_cap), dtype=np.int64), chk_how=sel(chk_how), chk_why=sel(chk_why))


class _PortFast(_Port):
    """_Port on numpy arrays: the same queries, without a Python value per program line."""

    def __init__(self, inst, which):
        lo, m = _field("INST_A_XMEM" if which == "xmem" else "INST_A_PMEM")
        cen = _bit("INST_CEN_XMEM" if which == "xmem" else "INST_CEN_PMEM")
        wen = _bit("INST_WEN_XMEM" if which == "xmem" else "INST_WEN_PMEM")
        acc = np.uint64(_bit("INST_ACC"))
        op_lo, op_m = _field("INST_SFU_OP")
        u = np.uint64
        n = self.n = len(inst)
        en = (inst & u(cen)) == 0
        we = (inst & u(wen)) != 0
        rd = en & we
        wr = en & ~we
        self.addr_np = ((inst >> u(lo)) & u(m)).astype(np.int64)
        accb = (inst & acc) != 0
        pool = ((inst >> u(op_lo)) & u(op_m)) == SFU_OP_MAXPOOL
        if which == "xmem":
            fifo = u(_bit("INST_L0_WR") | _bit("INST_IFIFO_WR"))
            cons = ((inst & fifo) != 0) | (accb & pool)
        else:
            cons = accb & ~pool
        self.lo, self.mask, self.cen, self.wen = lo, m, cen, wen
        ar = np.arange(n, dtype=np.int64)
        self.next_rd = np.append(np.minimum.accumulate(np.where(rd, ar, n)[::-1])[::-1], n) if n else np.array([0])
        self.next_use = np.append(np.minimum.accumulate(np.where(cons, ar, n)[::-1])[::-1], n) if n else np.array([0])
        lr = np.maximum.accumulate(np.where(rd, ar, -1)) if n else np.zeros(0, np.int64)
        self.last_rd = np.concatenate(([-1], lr[:-1])) if n else lr
        self.rd_np, self.wr_np = rd, wr
        wi = np.nonzero(wr)[0]
        wa = self.addr_np[wi]
        order = np.argsort(wa, kind="stable")
        wa, wi = wa[order], wi[order]
        cut = np.nonzero(np.diff(wa))[0] + 1
        self.writes = {int(g[0]): ix.tolist() for g, ix in zip(np.split(wa, cut), np.split(wi, cut)) if len(g)}
        self.rd = _Lazy(rd)
        self.wr = _Lazy(wr)
        self.addr = _Lazy(self.addr_np)

    def idle(self, t):
        return not self.rd_np[t] and not self.wr_np[t]

    def safe(self, t, a):
        c, r = int(self.next_use[t + 1]), int(self.next_rd[t + 1])
        if c >= self.n or c > r:
            return True
        q = int(self.last_rd[t])
        return q >= 0 and int(self.addr_np[q]) == a and self.next_write(a, q + 1) >= t


class _Lazy:
    """Element access to a numpy array as Python values (bool / int)."""

    def __init__(self, a):
        self.a = a

    def __getitem__(self, i):
        return self.a[i].item()


# Fast path (default): encode() works on numpy arrays and visits only the lines that carry a
# check, a capture or an xmem write; FAST = False (or encode(fast=False)) runs encode_slow, the
# original per-line encoder. Both give byte-identical entries and the same check tables.
FAST = True


def encode(prog: Program, psum_bw: int = 24, captures: str = "all", keep_lines=None, keep_xd: bool = False,
           fast: bool | None = None) -> Encoded:
    """captures: 'all' = every check of the program is verified as device.md 4 says; 'keep' = only
    the CHECK_SFP lines in keep_lines are captured, every other check flag is dropped (the
    program's computation is unchanged); with keep_xd also every CHECK_XSRC write (CAP_XD: the
    codes a host-spilled program's host keeps)."""
    if not (FAST if fast is None else fast):
        return encode_slow(prog, psum_bw, captures, keep_lines, keep_xd)
    flags = np.asarray(prog.flags, dtype=np.int64)
    inst = np.asarray(prog.inst, dtype=np.uint64)
    d = np.asarray(prog.d, dtype=np.uint64)
    n = len(flags)
    u = np.uint64
    if np.any(flags & WAIT_MASK):
        i = int(np.nonzero(flags & WAIT_MASK)[0][0])
        raise EncodeError("program line %d has a WAIT bit: the device plays static programs only "
                          "(assemble with --static)" % i)
    if np.any(inst > u(hw.CMD_INST_MASK)):
        raise EncodeError("program line %d: control word wider than 43 bits" % int(np.nonzero(inst > u(hw.CMD_INST_MASK))[0][0]))
    if np.any(d > u(0xFFFFFFFF)):
        raise EncodeError("program line %d: d_xmem wider than 32 bits" % int(np.nonzero(d > u(0xFFFFFFFF))[0][0]))
    if captures not in ("all", "keep"):
        raise ValueError("captures must be 'all' or 'keep'")
    keep = set(int(i) for i in keep_lines) if keep_lines is not None else set()
    x_src = _bit("INST_X_SRC")
    ofifo_rd = _bit("INST_OFIFO_RD")

    order_fb = (F_CHECK_SFP, F_CHECK_PMEM, F_CHECK_XMEM, F_CHECK_MODE_ERR)
    cl = np.nonzero(flags & sum(1 << fb for fb in order_fb))[0]
    exp = prog.expects
    chk_line, chk_flag, chk_expect = [], [], []
    k = 0
    for i, f in zip(cl.tolist(), flags[cl].tolist()):
        for fb in order_fb:
            if f & (1 << fb):
                if k >= len(exp):
                    raise EncodeError("expect.txt ran out at program line %d" % i)
                chk_line.append(i)
                chk_flag.append(fb)
                chk_expect.append(int(exp[k], 16))
                k += 1
    unused = len(exp) - k
    nk = len(chk_line)
    chk_addr = [-1] * nk
    chk_how = [""] * nk
    chk_why = [""] * nk
    chk_at = [(-1, -1)] * nk

    caps = np.zeros(n, dtype=np.uint64)
    new_inst = inst.copy()
    if captures == "all" or keep_xd:
        xs = np.nonzero(flags & (1 << F_CHECK_XSRC))[0]
        bad = ((inst[xs] & u(x_src)) == 0) | ((inst[xs] & u(_bit("INST_CEN_XMEM") | _bit("INST_WEN_XMEM"))) != 0)
        if np.any(bad):
            raise EncodeError("program line %d: CHECK_XSRC on a word that is not an x_src = 1 xmem write"
                              % int(xs[np.nonzero(bad)[0][0]]))
        caps[xs] |= u(hw.CMD_CAP_XD)
    conv = {"xmem": 0, "pmem": 0}
    for k in range(nk):
        f, line = chk_flag[k], chk_line[k]
        if f == F_CHECK_SFP:
            if captures == "all" or line in keep:
                caps[line] |= u(hw.CMD_CAP_SFP)
                chk_at[k] = (line, hw.RES_SFP)
                chk_how[k] = "exact"
        elif f == F_CHECK_MODE_ERR:
            if captures == "all":
                caps[line] |= u(hw.CMD_CAP_STAT)
                chk_at[k] = (line, hw.RES_STAT)
                chk_how[k] = "exact"
    if captures == "all":
        for which, fb, kind, cap in (("xmem", F_CHECK_XMEM, hw.RES_XQ, hw.CMD_CAP_XQ),
                                     ("pmem", F_CHECK_PMEM, hw.RES_PQ, hw.CMD_CAP_PQ)):
            ks = [k for k in range(nk) if chk_flag[k] == fb]
            if not ks:
                continue
            port = _PortFast(inst, which)
            todo, cands = [], []
            for k in ks:
                line = chk_line[k]
                a = int(port.addr_np[line])
                chk_addr[k] = a
                if port.rd_np[line]:
                    caps[line] |= u(cap)
                    chk_at[k] = (line, kind)
                    chk_how[k] = "exact"
                    continue
                todo.append(k)
                cands.append(_Cands(port, line, a, bool(port.wr_np[line])))
            slot = _match(cands)
            for j, k in enumerate(todo):
                line, a = chk_line[k], chk_addr[k]
                sl = slot.get(j)
                if sl is not None:
                    new_inst[sl] = (new_inst[sl] & ~u(port.cen | (port.mask << port.lo))) | u(port.wen) | u(a << port.lo)
                    caps[sl] |= u(cap)
                    conv[which] += 1
                    chk_at[k] = (sl, kind)
                    chk_how[k] = "exact" if sl == line else ("later" if sl > line else "earlier")
                    continue
                w = port.prev_write(a, line)
                if w < 0:
                    chk_how[k], chk_why[k] = "unverifiable", "unwritten"
                elif which == "xmem":
                    caps[w] |= u(hw.CMD_CAP_XD)
                    chk_at[k] = (w, hw.RES_XD)
                    chk_how[k] = "source"
                elif w >= 1 and (not int(inst[w - 1]) & ofifo_rd or int(flags[w - 1]) & (1 << F_RESET)):
                    caps[w] |= u(hw.CMD_CAP_SFP)
                    chk_at[k] = (w, hw.RES_SFP)
                    chk_how[k] = "source"
                else:
                    chk_how[k], chk_why[k] = "unverifiable", "ofifo"

    # captures in result order: by entry, within one entry SFP, XD, XQ, PQ, STAT
    xa_lo, xa_m = _field("INST_A_XMEM")
    pa_lo, pa_m = _field("INST_A_PMEM")
    ce = np.nonzero(caps)[0]
    cap_line, cap_kind, cap_addr = [], [], []
    index = {}
    for e, cb, w in zip(ce.tolist(), caps[ce].tolist(), new_inst[ce].tolist()):
        for bit, kind in hw.CAP_ORDER:
            if cb & bit:
                index[(e, kind)] = len(cap_line)
                cap_line.append(e)
                cap_kind.append(kind)
                cap_addr.append((w >> xa_lo) & xa_m if kind in (hw.RES_XD, hw.RES_XQ)
                                else (w >> pa_lo) & pa_m if kind == hw.RES_PQ else -1)
    m = len(cap_line)
    chk_cap = [index[at] if at[0] >= 0 else -1 for at in chk_at]
    cap_check = [-1] * m
    cap_expect = [None] * m
    for k, c in enumerate(chk_cap):
        if c >= 0 and cap_check[c] < 0:
            cap_check[c] = k
            cap_expect[c] = chk_expect[k]
    # XD pairing: the first later XQ capture of the address before the address is written again
    cap_pair = [-1] * m
    pending = {}
    xw = u(_bit("INST_CEN_XMEM") | _bit("INST_WEN_XMEM"))
    is_w = (new_inst & xw) == 0
    has = (caps & u(hw.CMD_CAP_XQ | hw.CMD_CAP_XD)) != 0
    rel = np.nonzero(is_w | has)[0]
    addr_rel = ((new_inst[rel] >> u(xa_lo)) & u(xa_m)).tolist()
    for e, a, wr in zip(rel.tolist(), addr_rel, is_w[rel].tolist()):
        c = index.get((e, hw.RES_XQ))
        if c is not None and a in pending:
            cap_pair[pending.pop(a)] = c
        if wr:
            pending.pop(a, None)
        c = index.get((e, hw.RES_XD))
        if c is not None:
            pending[a] = c

    w0 = new_inst.copy()
    w0[(flags & (1 << F_RESET)) != 0] |= u(hw.CMD_RESET)
    w0 |= caps
    cmds = np.zeros(n, dtype=hw.CMD_DTYPE)
    cmds["w0"] = w0
    cmds["d_xmem"] = d.astype(np.uint32)
    cmds["tag"] = np.arange(n, dtype=np.uint32)
    if captures == "keep":
        keep_k = [k for k in range(nk) if chk_at[k][0] >= 0]
    else:
        keep_k = list(range(nk))
    renum = {k: j for j, k in enumerate(keep_k)}
    sel = lambda xs: [xs[k] for k in keep_k]
    return Encoded(cmds, np.asarray(cap_line, dtype=np.int64), np.asarray(cap_kind, dtype=np.uint8), cap_expect,
                   np.asarray(cap_addr, dtype=np.int64), np.asarray(cap_pair, dtype=np.int64), psum_bw, conv,
                   unused_expects=unused,
                   cap_check=np.asarray([renum.get(c, -1) for c in cap_check], dtype=np.int64),
                   chk_line=np.asarray(sel(chk_line), dtype=np.int64), chk_flag=np.asarray(sel(chk_flag), dtype=np.int64),
                   chk_expect=sel(chk_expect), chk_addr=np.asarray(sel(chk_addr), dtype=np.int64),
                   chk_cap=np.asarray(sel(chk_cap), dtype=np.int64), chk_how=sel(chk_how), chk_why=sel(chk_why))


def decode(cmds: np.ndarray, expect_flags: np.ndarray | None = None):
    """Inverse view of command entries: (reset flag, inst, d_xmem, capture bits) per entry."""
    w0 = cmds["w0"].astype(np.uint64)
    inst = w0 & np.uint64(hw.CMD_INST_MASK)
    reset = (w0 & np.uint64(hw.CMD_RESET)) != 0
    caps = (w0 & np.uint64(hw.CMD_CAP_MASK)) >> np.uint64(49)
    return reset, inst, cmds["d_xmem"].astype(np.uint64), caps
