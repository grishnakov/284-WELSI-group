"""Tight static placement for tools/assemble_prog.py --static.            OWNER: Part C

assemble_prog.py expands each command into its words one command after the other, and the
static schedule (--static --placement seq) turns every WAIT bit into the idle words the WAIT
would have played. That schedule is exact but sequential: a fill finishes before the first
execute, every ofifo_rd waits for the previous pop to show (2 cycles apart), a store starts
after the last execute, the next pass starts after the store, an SFU window starts after the
previous one's result word, and the weight load is followed by a 16-cycle quiet wait.

This module places the same commands (same data words, same expected values, same order of
everything a command does) with every micro-operation at the earliest cycle the RTL allows,
one in-order cursor per resource (xmem port, pmem port, array tokens, OFIFO reads), so
commands overlap: stores run under the executes, the next pass's xmem reads and the reset sit
in the store's tail, SFU windows run back to back, OS tiles overlap drain and store with the
next fill, plane loads run under the SFU windows. Placement rules (interfaces.md 10.1; each
one was checked one cycle tighter on the RTL, `make limits`):

  xmem read at t       -> l0_wr / ififo_wr at t + 1 (xmem_q holds the last read word)
  l0_wr / ififo_wr at t -> its pop (l0_rd + load / execute) may be issued at t
  WS execute at e      -> its vector is complete in the OFIFO after edge e + rows + cols
  os_drain at d        -> its vector is captured at edge d; d >= last OS execute + rows + cols;
                          the next tile's first execute may share the last drain word
  vector complete after edge c -> ofifo_rd at >= c (pops at c + 1), the pmem write at
                          ofifo_rd + 1; ofifo_rd may be issued every cycle
  reset at R           -> every result captured (R >= last token + 17), every store write at
                          <= R (it may share the reset word), every SFU result used at <= R;
                          core operations at >= R + 1, xmem reads that feed a FIFO at >= R
  SFU window           -> its reset clears the whole core, so it waits for the array like any
                          reset; pmem reads a_i, acc at a_i + 1 (pmem_q holds until the next
                          read); the result word may also hold the check, the write-back and
                          the next window's reset, and the next window's first read may sit in
                          this window's last acc cycle
  FIFO capacity        -> a write is placed after the row-7 / column-7 pop of the entry 64
                          places back; an execute after the pop of the OFIFO vector 64 back

Kept at their documented values, because they could not be proven tighter:
  act_signed           -> a change applies from the word at last execute + 17 (interfaces.md
                          15.1); the first execute under the new bit is issued >= that word - 2
  mode change (CONFIG mode=) -> as the sequential schedule: a word at corelet `quiet` (marked
                          "#! quiet"), the word with the new bit, 2 idle words, nothing earlier
                          of the next command
  OS mode after any reset -> mode_ctrl is back in WS after a reset; the word after the reset
                          carries no load / execute / os_drain / acc, so the OS request re-applies
                          (busy = 0, mode_err stays 0); OS executes and SFU accs at >= R + 2

Programs that test the mode guard itself (an EXPECT_MODE_ERR 1 line) and --bubbles runs keep
the sequential placement; assemble_prog.py picks it for them.

Weight re-arm (rearm=True, assemble_prog.py --rearm): for a core built with weight_rearm = 1
(rtl/array/mac_tile.v), where an execute token re-arms the PE weight register, a mid-program
RESET whose next array command is a PRELOAD_W only reloaded the weights, so it is dropped: the
load tokens follow the previous pass's executes in order, and the previous pass's results stay
in the OFIFO (FIFO order) until their stores. The program starts with "#! rearm", and
core_prog_tb refuses it on a default core.
"""
from array import array
from collections import defaultdict, deque

FIFO_DEPTH = 64

# Test only (`make limits`, assemble_prog.py --slack NAME=N): move one placement limit by N
# cycles (negative = tighter) to show that the RTL run then fails.
#   ofrd        ofifo_rd at the capture of the vector's last column
#   fill        a token (load / execute) in the cycle of its FIFO entry's write
#   reset       a reset in the cycle of the last store write
#   drain       os_drain at last OS execute + rows + cols
#   after_drain the next tile's first execute in the last drain word
#   sfu_reset   an SFU window's reset in the previous window's result word
#   os_reapply  after a reset in OS mode, tokens and accs from R + 2
#   sign_exec   the first execute under a new act_signed at its change word - 2
#   param_hold  the last sfu_param_wr word of a PARAMS block at W - 3 of the first REQUANT /
#               REQUANT_POOL window after it (W = the cycle consuming its code): -1 puts it at
#               W - 2, inside the SFU constants' 2-cycle rule (interfaces.md 7). The constants are
#               complete before rq_v_q captures them, so the result is unchanged: only the
#               player's monitor sees it
SLACK = defaultdict(int)
FLAG = {"RESET": 0, "CHECK_SFP": 1, "CHECK_MODE_ERR": 4, "CHECK_PMEM": 5, "CHECK_XMEM": 6, "CHECK_XSRC": 7}
CHECK_ORDER = {"CHECK_SFP": 0, "CHECK_PMEM": 1, "CHECK_XMEM": 2, "CHECK_MODE_ERR": 3}
BITS = ("load", "execute", "l0_wr", "l0_rd", "ififo_wr", "ififo_rd", "ofifo_rd", "acc", "os_drain",
        "l0_tr", "x_src", "sfu_param_wr")
_BITMASK = {k: 1 << i for i, k in enumerate(BITS)}


class PlacementError(ValueError):
    pass


def requant_pool_reads(spec):
    """REQUANT_POOL addrs=<pixel 0 words>;<pixel 1>;...: the flat pmem reads and their sfu_op
    (REQUANT_MAXPOOL = 5 on the first read of every pixel after the first, else REQUANT = 2)."""
    addrs, ops = [], []
    for g, group in enumerate(spec.split(";")):
        for j, a in enumerate(group.split(",")):
            addrs.append(int(a, 0))
            ops.append(5 if g and not j else 2)
    return addrs, ops


def tight_capable(cmds, bubbles=0.0):
    """None if the tight placement applies, else why the sequential one is kept."""
    if bubbles:
        return "--bubbles (random idle words only make sense in the sequential schedule)"
    for op, args, kv, _n in cmds:
        if op == "EXPECT_MODE_ERR" and args and int(args[0]) & 1:
            return "the program tests the mode guard (EXPECT_MODE_ERR 1)"
    return None


class _CycleMap(dict):
    """Per-cycle slots, created on first access like a defaultdict. `hi` is the largest cycle
    created so far, so Placer.end() is O(1) instead of a scan over every cycle after each
    command (that scan made placement time grow with the square of the program length)."""

    __slots__ = ("hi",)

    def __init__(self):
        super().__init__()
        self.hi = None

    def __missing__(self, t):
        slot = self[t] = {"f": set(), "k": {}, "chk": [], "q": False}
        if self.hi is None or t > self.hi:
            self.hi = t
        return slot


# Placement storage. The placement itself is the same either way; only how the placed cycles are
# kept and turned into words differs:
#   _DictCycles   one dict per cycle (the original storage, kept as the reference: FAST = False)
#   _ArrayCycles  flat arrays, about 20 bytes per cycle, and the words built with numpy
#                 (program_arrays); program() text from them is byte-identical to the dict
#                 storage's (software/tests/test_static_sched_fast.py, pcie/python/tests/test_fast_path.py).
# The dict storage needs about 750 bytes and a dict lookup per cycle: 13.9 GB for the ~11M
# cycles of full VGG16-sq.
# The array storage needs numpy. Without it (a system python3, the welsi-pcie-qemu image) the
# dict storage is used, so assembling a program still needs the standard library only.
try:
    import numpy as _numpy_available    # noqa: F401
    FAST = True
except ImportError:
    FAST = False
_XOPS = {"r": 1, "w": 2, "param": 3}
_FBIT = {"RESET": 1, "CHECK_XSRC": 2}


class _DictCycles:
    def __init__(self):
        self.m = _CycleMap()

    @property
    def hi(self):
        return -1 if self.m.hi is None else self.m.hi

    def touch(self, t):
        self.m[t]

    def put(self, t, kw):
        c = self.m[t]
        for k, v in kw.items():
            if k in c["k"] and c["k"][k] != v:
                raise PlacementError("cycle %d: %s placed twice (%r, %r)" % (t, k, c["k"][k], v))
            c["k"][k] = v

    def take_x(self, t):
        """Remove and return the xmem operation of cycle t (make limits param_hold only)."""
        return self.m[t]["k"].pop("x")

    def check(self, t, kind, expect):
        if any(k == kind for k, _ in self.m[t]["chk"]):
            raise PlacementError("cycle %d: two %s checks on one word" % (t, kind))
        self.m[t]["chk"].append((kind, expect))

    def has_check(self, t, kind):
        return any(k == kind for k, _ in self.m[t]["chk"])

    def flag(self, t, name):
        self.m[t]["f"].add(name)

    def quiet(self, t):
        self.m[t]["q"] = True

    def program(self, P):
        """The original per-cycle loop: (lines, expects, idle words)."""
        asm = P.asm
        T = P.end()
        hexw = (asm.b["INST_EXT_BW"][0] + 3) // 4
        ch = {key: sorted(v) for key, v in P.chg.items()}
        idx = {key: 0 for key in ch}
        lines, expects = [], []
        sfu_v = P.sfu_marks.get(0, 0)
        idle = 0
        for t in range(T):
            cfgv = {}
            for key in ch:
                while idx[key] + 1 < len(ch[key]) and ch[key][idx[key] + 1][0] <= t:
                    idx[key] += 1
                cfgv[key] = ch[key][idx[key]][1]
            sfu_v = P.sfu_marks.get(t, sfu_v)
            c = self.m.get(t) or {"f": set(), "k": {}, "chk": [], "q": False}
            k = c["k"]
            w = 0
            for name, v in (("INST_CEN_XMEM", 1), ("INST_WEN_XMEM", 1), ("INST_CEN_PMEM", 1), ("INST_WEN_PMEM", 1)):
                w = asm.field(w, name, v)
            w = asm.field(w, "INST_MODE", cfgv["mode"])
            w = asm.field(w, "INST_ACT_SIGNED", cfgv["act_signed"])
            w = asm.field(w, "INST_SFU_OP", sfu_v)
            d = 0
            if "x" in k:
                x = k["x"]
                if x["op"] == "param":
                    w = asm.field(w, "INST_SFU_PARAM_WR", 1)
                    d = x["d"]
                else:
                    w = asm.field(w, "INST_CEN_XMEM", 0)
                    w = asm.field(w, "INST_WEN_XMEM", 0 if x["op"] == "w" else 1)
                    w = asm.field(w, "INST_A_XMEM", x["a"])
                    d = x.get("d", 0)
            if "xchk" in k:
                w = asm.field(w, "INST_A_XMEM", k["xchk"])
            if "p" in k:
                kind, a = k["p"]
                w = asm.field(w, "INST_CEN_PMEM", 0)
                w = asm.field(w, "INST_WEN_PMEM", 0 if kind == "w" else 1)
                w = asm.field(w, "INST_A_PMEM", a)
            if "pchk" in k:
                w = asm.field(w, "INST_A_PMEM", k["pchk"])
            for b in BITS:
                if b in k and b != "sfu_param_wr":
                    w = asm.field(w, "INST_" + b.upper(), 1)
            f = 0
            for name in c["f"]:
                f |= 1 << FLAG[name]
            for kind, e in sorted(c["chk"], key=lambda z: CHECK_ORDER[z[0]]):
                f |= 1 << FLAG[kind]
                expects.append(e)
            if not k and not c["f"]:
                idle += 1
            if c["q"]:
                lines.append("#! quiet")
            lines.append("%02x %0*x %08x" % (f, hexw, w, d))
        return lines, expects, idle


class _ArrayCycles:
    """Flat per-cycle arrays (array.array, grown by doubling): the control bits, the xmem
    operation (op, address, bus word; words wider than 64 bits, welsi.trace placeholders, in
    `big`), the xmem / pmem check addresses, the pmem operation and the RESET / CHECK_XSRC flags;
    checks and quiet marks are sparse. A cycle exists once touched (hi), as with the dict."""

    _FIELDS = (("bits", "H", 0), ("xop", "b", 0), ("xa", "h", 0), ("xd", "Q", 0), ("xchk", "h", -1),
               ("pop", "b", 0), ("pa", "h", 0), ("pchk", "h", -1), ("f", "B", 0))

    def __init__(self):
        self.hi = -1
        self.n = 0
        for name, tc, _ in self._FIELDS:
            setattr(self, name, array(tc))
        self.big = {}
        self.chk = {}
        self.q = set()

    def touch(self, t):
        if t >= self.n:
            m = max(t + 1, 2 * self.n, 4096) - self.n
            for name, tc, fill in self._FIELDS:
                getattr(self, name).extend(array(tc, [fill]) * m)
            self.n += m
        if t > self.hi:
            self.hi = t

    def put(self, t, kw):
        if t >= self.n or t > self.hi:
            self.touch(t)
        for k, v in kw.items():
            b = _BITMASK.get(k)
            if b is not None:
                if v != 1:
                    raise PlacementError("cycle %d: %s = %r" % (t, k, v))
                self.bits[t] |= b
            elif k == "x":
                op = _XOPS[v["op"]]
                a = v.get("a", 0)
                d = v.get("d", 0)
                if self.xop[t]:
                    old = (self.xop[t], self.xa[t], self.big.get(t, self.xd[t]))
                    if old != (op, a, d):
                        raise PlacementError("cycle %d: x placed twice" % t)
                self.xop[t] = op
                self.xa[t] = a
                if d >> 64:
                    self.big[t] = d
                else:
                    self.xd[t] = d
            elif k == "p":
                op = 1 if v[0] == "r" else 2
                if self.pop[t] and (self.pop[t], self.pa[t]) != (op, v[1]):
                    raise PlacementError("cycle %d: p placed twice" % t)
                self.pop[t] = op
                self.pa[t] = v[1]
            elif k in ("xchk", "pchk"):
                arr = self.xchk if k == "xchk" else self.pchk
                if arr[t] >= 0 and arr[t] != v:
                    raise PlacementError("cycle %d: %s placed twice" % (t, k))
                arr[t] = v
            else:
                raise PlacementError("cycle %d: unknown slot %s" % (t, k))

    def take_x(self, t):
        """Remove and return the xmem operation of cycle t (make limits param_hold only)."""
        name = {v: k for k, v in _XOPS.items()}[self.xop[t]]
        x = {"op": name, "a": self.xa[t], "d": self.big.pop(t, self.xd[t])}
        self.xop[t], self.xa[t], self.xd[t] = 0, 0, 0
        return x

    def check(self, t, kind, expect):
        self.touch(t)
        lst = self.chk.setdefault(t, [])
        if any(k == kind for k, _ in lst):
            raise PlacementError("cycle %d: two %s checks on one word" % (t, kind))
        lst.append((kind, expect))

    def has_check(self, t, kind):
        self.touch(t)
        return any(k == kind for k, _ in self.chk.get(t, ()))

    def flag(self, t, name):
        self.touch(t)
        self.f[t] |= _FBIT[name]

    def quiet(self, t):
        self.touch(t)
        self.q.add(t)

    def arrays(self, P):
        """(flags uint8, inst uint64, d uint64, big {cycle: wide word}, quiet cycles, expects, idle)."""
        import numpy as np
        b = P.asm.b
        T = P.end()
        u = np.uint64

        def view(name, dt):
            return np.frombuffer(getattr(self, name), dtype=dt, count=T) if T else np.zeros(0, dt)
        bits, xop, xa, xd = view("bits", np.uint16), view("xop", np.int8), view("xa", np.int16), view("xd", np.uint64)
        xchk, pop, pa, pchk, fl = view("xchk", np.int16), view("pop", np.int8), view("pa", np.int16), \
            view("pchk", np.int16), view("f", np.uint8)

        def fld(name):
            hi, lo = b[name]
            return lo, (1 << (hi - lo + 1)) - 1

        def setf(w, name, v, where=None):
            lo, m = fld(name)
            v = np.asarray(v, dtype=np.int64)
            sel = v if where is None else v[where]
            if sel.size and (sel.min() < 0 or sel.max() > m):
                bad = int(sel[(sel < 0) | (sel > m)][0])
                raise ValueError("%s = %d does not fit %d bits" % (name, bad, m.bit_length()))
            vv = (v.astype(np.uint64) & u(m)) << u(lo)
            clear = ~u(m << lo)
            if where is None:
                return (w & clear) | vv
            return np.where(where, (w & clear) | vv, w)

        w = np.zeros(T, dtype=np.uint64)
        for name in ("INST_CEN_XMEM", "INST_WEN_XMEM", "INST_CEN_PMEM", "INST_WEN_PMEM"):
            w = setf(w, name, np.ones(T, dtype=np.int64))
        tt = np.arange(T)
        for key, name in (("mode", "INST_MODE"), ("act_signed", "INST_ACT_SIGNED")):
            ch = sorted(P.chg[key])
            times = np.array([c[0] for c in ch], dtype=np.int64)
            vals = np.array([c[1] for c in ch], dtype=np.int64)
            i = np.maximum(np.searchsorted(times, tt, side="right") - 1, 0)
            w = setf(w, name, vals[i])
        if P.sfu_marks:
            ks = sorted(P.sfu_marks)
            K = np.array(ks, dtype=np.int64)
            V = np.array([P.sfu_marks[k] for k in ks], dtype=np.int64)
            i = np.searchsorted(K, tt, side="right") - 1
            sv = np.where(i >= 0, V[np.maximum(i, 0)], 0)
        else:
            sv = np.zeros(T, dtype=np.int64)
        w = setf(w, "INST_SFU_OP", sv)
        d = np.zeros(T, dtype=np.uint64)
        par = xop == 3
        rw = (xop == 1) | (xop == 2)
        w = setf(w, "INST_SFU_PARAM_WR", np.ones(T, dtype=np.int64), par)
        d = np.where(par | (xop == 2), xd, d)
        w = setf(w, "INST_CEN_XMEM", np.zeros(T, dtype=np.int64), rw)
        w = setf(w, "INST_WEN_XMEM", (xop == 1).astype(np.int64), rw)
        w = setf(w, "INST_A_XMEM", xa, rw)
        w = setf(w, "INST_A_XMEM", xchk, xchk >= 0)
        prw = pop > 0
        w = setf(w, "INST_CEN_PMEM", np.zeros(T, dtype=np.int64), prw)
        w = setf(w, "INST_WEN_PMEM", (pop == 1).astype(np.int64), prw)
        w = setf(w, "INST_A_PMEM", pa, prw)
        w = setf(w, "INST_A_PMEM", pchk, pchk >= 0)
        for k, m in _BITMASK.items():
            if k != "sfu_param_wr":
                lo, _ = fld("INST_" + k.upper())
                w |= ((bits & m) != 0).astype(np.uint64) << u(lo)
        flags = np.zeros(T, dtype=np.uint8)
        flags |= ((fl & 1) != 0).astype(np.uint8) << np.uint8(FLAG["RESET"])
        flags |= ((fl & 2) != 0).astype(np.uint8) << np.uint8(FLAG["CHECK_XSRC"])
        expects = []
        for t in sorted(self.chk):
            if t >= T:
                continue
            for kind, e in sorted(self.chk[t], key=lambda z: CHECK_ORDER[z[0]]):
                flags[t] |= np.uint8(1 << FLAG[kind])
                expects.append(e)
        idle = int(((bits == 0) & (xop == 0) & (xchk < 0) & (pop == 0) & (pchk < 0) & (fl == 0)).sum())
        return flags, w, d, {t: v for t, v in self.big.items() if t < T}, sorted(t for t in self.q if t < T), expects, idle

    def program(self, P):
        asm = P.asm
        hexw = (asm.b["INST_EXT_BW"][0] + 3) // 4
        flags, w, d, big, quiet, expects, idle = self.arrays(P)
        dl = d.tolist()
        for t, v in big.items():
            dl[t] = v
        fmt = "%02x %0" + str(hexw) + "x %08x"
        lines = [fmt % z for z in zip(flags.tolist(), w.tolist(), dl)]
        for t in reversed(quiet):
            lines.insert(t, "#! quiet")
        return lines, expects, idle


class Placer:
    """Places a command list. `asm` is a fresh assemble_prog.Asm (bits, word encoding, initial
    configuration); it is not modified except for its cfg dictionary."""

    def __init__(self, asm, rearm=False, fast=None):
        self.asm = asm
        self.rearm = rearm
        self.rows, self.cols = asm.rows, asm.cols
        self.flight = self.rows + self.cols
        self.fast = FAST if fast is None else fast
        self.cyc = _ArrayCycles() if self.fast else _DictCycles()
        self.cfg = dict(asm.cfg)
        self.chg = {"mode": [(0, self.cfg["mode"])], "act_signed": [(0, self.cfg["act_signed"])]}
        self.sfu_marks = {0: self.cfg["sfu_op"]} if self.cfg["sfu_op"] else {}
        self.floor = 0
        self.x_next = self.p_next = self.tok_next = 0
        self.p_used, self.x_used = set(), set()
        self.last_ofrd = -10
        self.ofrd_q = set()
        self.reset_ok = 0
        self.core_from = 0
        self.R = -1
        self.ofifo = []           # capture edge of each result vector not yet read
        self.of_q = []            # per vector since the last reset: its ofifo_rd cycle (None = unread)
        self.l0_q, self.if_q = [], []
        self.l0_free = 0          # first cycle a plain L0 write is accepted (after a transposed one)
        self.pwrite, self.xwrite = {}, {}
        self.last_exec = self.last_tok = self.last_l0rd = self.last_ifrd = -100
        self.exec_ok = 0
        self.acc_ok = 0
        self.drain_end = -100
        self.last_acc = -1
        self.sfu_out = -1
        self.param_end = -1
        self.os_dirty = False
        self.pending = []         # (earliest, 'p' | 'x', addr, expect)
        self.reads = deque(maxlen=128)  # the last SFU reads (cycle, address, acc cycle): store() checks them
        self.cur = None           # index of the command being placed
        self.xw = []              # (command index, cycle) of every xmem write, in placement order
        self.trace = []           # end() after each command
        self.stats = defaultdict(int)
        self.name = "unnamed"
        self.macs = 0
        self.first_reset = True

    # ------------------------------------------------------------------ helpers
    def end(self):
        return self.cyc.hi + 1

    def put(self, t, **kw):
        self.cyc.put(t, kw)

    def check(self, t, kind, expect=None):
        self.cyc.check(t, kind, expect)

    def quiet_from(self):
        q = self.R + 1
        if self.last_tok > self.R:
            q = max(q, self.last_tok + self.flight + 1)
        if self.last_l0rd > self.R:
            q = max(q, self.last_l0rd + self.rows + 1)
        if self.last_ifrd > self.R:
            q = max(q, self.last_ifrd + self.cols + 1)
        return q

    def xmem(self, lo, **x):
        t = max(self.x_next, lo, self.floor)
        while t in self.x_used:
            t += 1
        if x["op"] == "w":
            self.flush_checks("x", x["a"], t)
        self.x_used.add(t)
        self.put(t, x=x)
        self.x_next = t + 1
        if x["op"] == "w":
            self.xwrite[x["a"]] = t
            self.xw.append((self.cur, t))
        return t

    def pmem(self, t, kind, addr):
        if t in self.p_used:
            raise PlacementError("pmem port busy at %d" % t)
        if kind == "w":
            self.flush_checks("p", addr, t)
        self.p_used.add(t)
        self.put(t, p=(kind, addr))
        if kind == "w":
            self.pwrite[addr] = t

    def token(self, lo, kind):
        t = max(self.tok_next, lo, self.core_from, self.floor)
        self.put(t, **{kind: 1})
        self.tok_next = t + 1
        self.last_tok = max(self.last_tok, t)
        self.reset_ok = max(self.reset_ok, t + self.flight + 1)
        return t

    def set_cfg(self, key, v, X):
        if X < self.chg[key][-1][0]:
            raise PlacementError("%s change at cycle %d before the previous change" % (key, X))
        self.chg[key].append((X, v))
        self.cfg[key] = v

    def fifo_entry(self, q):
        """Earliest write cycle for one more entry of FIFO queue q (64-deep)."""
        if len(q) >= FIFO_DEPTH:
            pop = q[-FIFO_DEPTH]
            if pop is None:
                raise PlacementError("a FIFO would hold more than %d entries" % FIFO_DEPTH)
            return pop + 1
        return 0

    def fifo_read(self, addr, which):
        """xmem read of one FIFO word; returns the cycle of its FIFO write."""
        q = self.l0_q if which == "l0_wr" else self.if_q
        lo = max(self.core_from - 1, self.fifo_entry(q) - 1)
        if which == "l0_wr":
            lo = max(lo, self.l0_free - 1)
        r = self.xmem(lo, op="r", a=addr)
        self.put(r + 1, **{which: 1})
        q.append(None)
        return r + 1

    def popped(self, q, t, lag):
        q[q.index(None)] = t + lag

    def reset_at(self, R):
        self.cyc.flag(R, "RESET")
        self.R = R
        self.core_from = max(self.core_from, R + 1)
        self.tok_next = max(self.tok_next, R + 1)
        self.ofifo, self.of_q, self.l0_q, self.if_q = [], [], [], []
        self.drain_end = -100
        self.stats["resets"] += 1
        if self.cfg["mode"] == 1:
            # mode_ctrl is back in WS; the next word must be non-busy so the OS request re-applies
            self.tok_next = max(self.tok_next, R + 2 + SLACK["os_reapply"])
            self.exec_ok = max(self.exec_ok, R + 2 + SLACK["os_reapply"])
            self.acc_ok = max(self.acc_ok, R + 2 + SLACK["os_reapply"])

    def barrier(self):
        self.floor = self.end()

    # ------------------------------------------------------------------ commands
    ARRAY_CMDS = ("PRELOAD_W", "GEMM_TILE", "DRAIN_OS", "SFU", "POOL", "REQUANT", "STORE_PSUM",
                  "STORE_PSUM_SELECT", "RESET", "IDLE", "XSRC_WRITE")

    def weight_reset(self, cmds, i):
        """True if cmds[i] is a RESET whose next array command is a PRELOAD_W. (Indexes forward
        from i: a slice cmds[i + 1:] copied the rest of the list for every RESET, quadratic in the
        program length; 160k resets of VGG16-sq took 12 minutes.)"""
        for j in range(i + 1, len(cmds)):
            op, _args, kv, _n = cmds[j]
            if op == "CONFIG" and "mode" in kv:
                return False
            if op in self.ARRAY_CMDS:
                return op == "PRELOAD_W"
        return False

    def run(self, cmds):
        for i, (op, args, kv, n) in enumerate(cmds):
            self.cur = i
            if self.rearm and op == "RESET" and self.cyc.hi >= 0 and self.weight_reset(cmds, i):
                self.stats["resets_dropped"] += 1
                self.trace.append(self.end())
                continue
            try:
                self.command(op, args, kv)
            except (ValueError, KeyError, IndexError) as e:
                raise PlacementError("line %s: %s: %s" % (n, op, e)) from None
            self.trace.append(self.end())
        self.place_checks(final=True)

    def command(self, op, args, kv):
        rows = self.rows
        if op == "NAME":
            self.name = "_".join(args)
        elif op == "RESET":
            n = int(args[0], 0) if args else 4
            if self.first_reset and self.cyc.hi < 0:
                for i in range(n):
                    self.cyc.flag(i, "RESET")
                self.cyc.touch(n)
                self.R = n - 1
                self.core_from = self.tok_next = n + 1
                self.x_next = self.p_next = n + 1
                self.p_used.update(range(n + 1))
                self.x_used.update(range(n + 1))
                self.stats["resets"] += 1
                if self.cfg["mode"] == 1:
                    self.reset_at(n - 1)
            else:
                self.reset_at(max(self.reset_ok + SLACK["reset"], self.sfu_out, self.floor))
            self.first_reset = False
        elif op == "CONFIG":
            self.config(args, kv)
        elif op in ("LOAD", "FILL"):
            if op == "LOAD":
                addr, words = int(args[0], 0), [int(w, 16) for w in args[1:]]
            else:
                addr, n = int(args[0], 0), int(args[1], 0)
                words = [int(args[2], 16) if len(args) > 2 else 0] * n
            for i, w in enumerate(words):
                self.xmem(0, op="w", a=addr + i, d=w)
            self.stats["bus_words"] += len(words)
        elif op == "PARAMS":
            for w in self.asm.param_words(args, kv):
                t = self.xmem(self.sfu_out, op="param", d=w)
                self.param_end = t
            self.param_late = t if SLACK["param_hold"] else None    # make limits only
            self.stats["bus_words"] += 13
        elif op == "PRELOAD_W":
            self.need_mode(0, op)
            addr, n = int(args[0], 0), int(args[1], 0)
            if not 0 < n <= FIFO_DEPTH:
                raise PlacementError("PRELOAD_W: %d words do not fit a %d-entry FIFO" % (n, FIFO_DEPTH))
            for i in range(n):
                w = self.fifo_read(addr + i, "l0_wr")
                t = self.token(w + SLACK["fill"], "load")
                self.put(t, l0_rd=1)
                self.popped(self.l0_q, t, rows)
                self.last_l0rd = t
        elif op == "CLEAR_OS_ACC":
            if self.os_dirty:
                raise PlacementError("CLEAR_OS_ACC: the previous OS tile was not drained")
        elif op == "GEMM_TILE" and args[0].upper() == "WS":
            self.need_mode(0, op)
            if "pix" in kv:
                pix = [int(a, 0) for a in kv["pix"].split(",")]
            else:
                act, n = int(kv["act"], 0), int(kv["n"], 0)
                pix = [act + i for i in range(n)]
            if not 0 < len(pix) <= FIFO_DEPTH:
                raise PlacementError("GEMM_TILE WS: %d pixels" % len(pix))
            for a in pix:
                w = self.fifo_read(a, "l0_wr")
                lo = max(w + SLACK["fill"], self.exec_ok)
                if len(self.of_q) >= FIFO_DEPTH:
                    r = self.of_q[-FIFO_DEPTH]
                    if r is None:
                        raise PlacementError("the OFIFO would hold more than %d vectors" % FIFO_DEPTH)
                    lo = max(lo, r - rows + 1)     # column 0 captures at e + rows + 1, after that pop
                t = self.token(lo, "execute")
                self.put(t, l0_rd=1)
                self.popped(self.l0_q, t, rows)
                self.last_l0rd = self.last_exec = t
                self.ofifo.append(t + self.flight)
                self.of_q.append(None)
            self.macs += int(kv.get("macs", str(len(pix) * rows * self.cols)), 0)
        elif op == "GEMM_TILE" and args[0].upper() == "OS":
            self.need_mode(1, op)
            w, k = int(kv["w"], 0), int(kv["k"], 0)
            if "tr" in kv:
                self.gemm_os_tr([int(a, 0) for a in kv["tr"].split(",")], w, k)
            else:
                act = int(kv["act"], 0)
                for i in range(k):
                    wi = self.fifo_read(w + i, "ififo_wr")
                    ai = self.fifo_read(act + i, "l0_wr")
                    self.os_execute(max(wi, ai), ai, wi)
            self.os_dirty = True
            self.macs += int(kv.get("macs", str(k * rows * self.cols)), 0)
        elif op == "DRAIN_OS":
            self.need_mode(1, op)
            d = max(self.last_exec + self.flight + SLACK["drain"], self.tok_next, self.core_from, self.floor)
            if len(self.of_q) + rows > FIFO_DEPTH:
                r = self.of_q[len(self.of_q) + rows - FIFO_DEPTH - 1]
                if r is None:
                    raise PlacementError("the OFIFO would hold more than %d vectors" % FIFO_DEPTH)
                d = max(d, r + 2)
            for i in range(rows):
                self.put(d + i, os_drain=1)
                self.ofifo.append(d + i)
                self.of_q.append(None)
            self.last_tok = max(self.last_tok, d + rows - 1)
            self.tok_next = d + rows - 1 + SLACK["after_drain"]   # the next tile's first execute may share it
            self.drain_end = d + rows - 1 + SLACK["after_drain"]
            self.reset_ok = max(self.reset_ok, d + rows)
            self.os_dirty = False
        elif op in ("STORE_PSUM", "STORE_PSUM_SELECT"):
            base, n = int(args[0], 0), int(args[1], 0)
            loc = None
            if op == "STORE_PSUM_SELECT":
                sel = [int(x, 0) for x in args[2].split(",")]
                if len(set(sel)) != len(sel) or any(i < 0 or i >= n for i in sel):
                    raise PlacementError("STORE_PSUM_SELECT indices must be unique and in range")
                loc = {e: i for i, e in enumerate(sel)}
            self.store(base, n, loc)
        elif op == "PSUM_CHECK":
            a = int(args[0], 0)
            self.pending.append((self.pwrite.get(a, -1) + 1, "p", a, args[1]))
        elif op == "XMEM_CHECK":
            a = int(args[0], 0)
            self.pending.append((self.xwrite.get(a, -1) + 1, "x", a, args[1]))
        elif op == "SFU":
            addrs = [int(a, 0) for a in kv["addrs"].split(",")]
            ops = [int(o, 0) for o in kv["ops"].split(",")] if "ops" in kv else None
            if ops is not None and len(ops) != len(addrs):
                raise PlacementError("SFU ops must have one operation per address")
            self.window(addrs, "p", ops, kv.get("expect"), int(kv["wb"], 0) if "wb" in kv else None)
        elif op == "POOL":
            if self.cfg["sfu_op"] != 3:
                raise PlacementError("POOL needs CONFIG sfu_op=3 (MAXPOOL) first")
            if "expect" not in kv and "xwb" not in kv:
                raise PlacementError("POOL needs expect= or xwb=")
            addrs = [int(a, 0) for a in kv["addrs"].split(",")]
            self.window(addrs, "x", None, kv.get("expect"), None,
                        xwb=int(kv["xwb"], 0) if "xwb" in kv else None)
        elif op == "REQUANT":
            if self.cfg["sfu_op"] != 2:
                raise PlacementError("REQUANT needs CONFIG sfu_op=2 (REQUANT) first")
            addrs = [int(a, 0) for a in kv["addrs"].split(",")]
            self.window(addrs, "p", None, None, None, xwb=int(kv["xwb"], 0), latency=2,
                        xcheck=kv.get("expect"))
        elif op == "REQUANT_POOL":
            if self.cfg["sfu_op"] != 2:
                raise PlacementError("REQUANT_POOL needs CONFIG sfu_op=2 (REQUANT) first")
            addrs, ops = requant_pool_reads(kv["addrs"])
            self.window(addrs, "p", ops, None, None, xwb=int(kv["xwb"], 0), latency=3,
                        xcheck=kv.get("expect"), tail_op=5)
        elif op == "XSRC_WRITE":
            t = self.xmem(self.sfu_out, op="w", a=int(args[0], 0), x_src=1)
            self.put(t, x_src=1)
            self.cyc.flag(t, "CHECK_XSRC")
            self.sfu_out = max(self.sfu_out, t)
        elif op == "STORE":
            t = max(self.sfu_out, self.last_acc + 1, 0)
            self.check(t, "CHECK_SFP", kv["expect"])
        elif op == "EXPECT_MODE_ERR":
            # mode_err is sticky: any word after everything placed so far may carry the check
            t = max(self.end() - 1, 0)
            while self.cyc.has_check(t, "CHECK_MODE_ERR"):
                t += 1
            self.check(t, "CHECK_MODE_ERR", "%x" % (int(args[0]) & 1))
        elif op == "IDLE":
            self.barrier()
            e = self.end()
            for i in range(int(args[0], 0)):
                self.cyc.touch(e + i)
            self.barrier()
        else:
            raise PlacementError("unknown command %s" % op)

    def need_mode(self, mode, op):
        if self.cfg["mode"] != mode:
            raise PlacementError("%s needs CONFIG mode=%s first" % (op, "WS" if mode == 0 else "OS"))

    def config(self, args, kv):
        X = None
        new_mode = {"WS": 0, "OS": 1}[kv["mode"].upper()] if "mode" in kv else self.cfg["mode"]
        if new_mode != self.cfg["mode"]:
            # documented mode-change sequence: a word at quiet, the new bit, 2 idle words
            self.place_checks()
            self.barrier()
            if "nowait" in args:
                X = self.floor
            else:
                q = max(self.floor, self.quiet_from())
                self.cyc.quiet(q)
                X = q + 1
                for t in (X, X + 1, X + 2):
                    self.cyc.touch(t)
            self.set_cfg("mode", new_mode, X)
            self.floor = X + (1 if "nowait" in args else 3)
            self.core_from = max(self.core_from, self.floor)
            self.tok_next = max(self.tok_next, self.floor)
            self.exec_ok = max(self.exec_ok, self.floor)
            self.stats["mode_changes"] += 1
        if "act_signed" in kv:
            v = int(kv["act_signed"], 0)
            if v != self.cfg["act_signed"]:
                if X is not None:
                    Xs = X
                elif self.last_exec > self.R:
                    Xs = self.last_exec + self.flight + 1        # interfaces.md 15.1: E + 17
                else:
                    Xs = max(self.R, 0)
                Xs = max(Xs, self.chg["act_signed"][-1][0])
                self.set_cfg("act_signed", v, Xs)
                self.exec_ok = max(self.exec_ok, Xs - 2 + SLACK["sign_exec"])
                self.stats["act_signed_changes"] += 1
        if "sfu_op" in kv:
            self.cfg["sfu_op"] = int(kv["sfu_op"], 0)

    def gemm_os_tr(self, acts, waddr, k):
        """Transposed L0 writes: one pixel word per 9-cycle slot (xmem read s, wr + tr at s + 1,
        L0 pushes lane j of the word into row i % rows at edge s + 2 + j), one IFIFO weight word
        read in each slot (s + 1, written s + 2). Executes follow as soon as every row holds
        its entry (row r pops at e + 1 + r)."""
        rows = self.rows
        if k % rows or len(acts) != k:
            raise PlacementError("tr= needs K = %d pixel words, K a multiple of %d" % (k, rows))
        push = {}                                   # (row, step) -> push edge
        wpush = []
        for i, a in enumerate(acts):
            lo = max(self.core_from - 1, self.l0_free - 1)
            s = self.xmem(lo, op="r", a=a)
            self.put(s + 1, l0_wr=1, l0_tr=1)
            g, r = divmod(i, rows)
            for j in range(rows):
                push[(r, g * rows + j)] = s + 2 + j
            ws = self.xmem(s + 1, op="r", a=waddr + i)
            self.put(ws + 1, ififo_wr=1)
            wpush.append(ws + 1)
            self.x_next = s + rows + 1              # the next slot (L0 busy for `rows` cycles)
            self.l0_free = s + rows + 2
        for step in range(k):
            lo = max(wpush[step], max(push[(r, step)] - r for r in range(rows)))
            t = self.token(max(lo, self.exec_ok, self.drain_end), "execute")
            self.put(t, l0_rd=1, ififo_rd=1)
            self.last_l0rd = self.last_ifrd = self.last_exec = t
        self.stats["tr_words"] += k

    def os_execute(self, ready, wr_a, wr_w):
        t = self.token(max(ready + SLACK["fill"], self.exec_ok, self.drain_end), "execute")
        self.put(t, l0_rd=1, ififo_rd=1)
        self.popped(self.l0_q, t, self.rows)
        self.popped(self.if_q, t, self.cols)
        self.last_l0rd = self.last_ifrd = self.last_exec = t

    def store(self, base, n, loc):
        for i in range(n):
            if not self.ofifo:
                raise PlacementError("ofifo_rd with no result vector in flight")
            cap = self.ofifo.pop(0)
            t = max(cap + SLACK["ofrd"], self.last_ofrd + 1, self.core_from, self.floor)
            stored = loc is None or i in loc
            if stored:
                t = max(t, self.p_next - 1)
                while t + 1 in self.p_used:
                    t += 1
            self.put(t, ofifo_rd=1)
            self.of_q[self.of_q.index(None)] = t
            self.last_ofrd = t
            self.ofrd_q.add(t + 1)
            if stored:
                a = base + (loc[i] if loc is not None else i)
                for rt, ra, ac in self.reads:          # the last 128 (deque)
                    if ra == a and rt < t + 1 < ac:
                        raise PlacementError("a store would overwrite pmem 0x%x before its acc" % a)
                self.pmem(t + 1, "w", a)
                self.p_next = t + 2
            self.reset_ok = max(self.reset_ok, t + 1)

    def window(self, addrs, mem, ops, expect, wb, xwb=None, latency=1, xcheck=None, tail_op=None):
        """One SFU window: global reset, reads (pmem or xmem) with acc one cycle behind, the
        result `latency` cycles after the last acc. tail_op (REQUANT_POOL): the sfu_op of the
        cycles after the last acc up to the result word; the op returns to the configured one
        in the next cycle (a stale REQUANT_MAXPOOL would fold the sums of the next window)."""
        self.place_checks()
        if wb is not None and any(c[1] == "p" and c[2] == wb for c in self.pending):
            raise PlacementError("pmem check of 0x%x pending when it is rewritten" % wb)
        R = max(self.reset_ok, self.sfu_out + SLACK["sfu_reset"], self.floor,
                self.param_end + 1 if self.param_end >= 0 else 0)
        self.reset_at(R)
        accs = []
        for i, a in enumerate(addrs):
            if mem == "p":
                lo = max(self.p_next, self.last_acc, self.pwrite.get(a, -1) + 1, self.floor)
                if accs:
                    lo = max(lo, accs[-1])
                t = lo
                while t in self.p_used:
                    t += 1
                self.pmem(t, "r", a)
                self.p_next = t + 1
            else:
                lo = max(self.last_acc, self.xwrite.get(a, -1) + 1, accs[-1] if accs else 0)
                t = self.xmem(lo, op="r", a=a)
            c = max(t + 1, R + 1, self.acc_ok, self.last_acc + 1)
            self.put(c, acc=1)
            self.sfu_marks[c] = ops[i] if ops else self.cfg["sfu_op"]
            self.reads.append((t, a, c))
            accs.append(c)
            self.last_acc = c
        last_op = tail_op if tail_op is not None else ops[-1] if ops else self.cfg["sfu_op"]
        o = accs[-1] + latency
        if latency > 1:
            for t in range(accs[-1] + 1, o):
                self.sfu_marks[t] = last_op
        if wb is not None:
            while o in self.p_used or o in self.ofrd_q:
                o += 1
            self.pmem(o, "w", wb)
            self.p_next = max(self.p_next, o + 1)
        if xwb is not None:
            o = self.xmem(o, op="w", a=xwb, x_src=1)
            self.put(o, x_src=1)
            self.cyc.flag(o, "CHECK_XSRC")
            if xcheck is not None:
                self.pending.append((o + 1, "x", xwb, xcheck))
        self.sfu_marks[o] = last_op
        self.cyc.touch(o)
        if latency > 1 and getattr(self, "param_late", None) is not None:
            # make limits param_hold: move the last constant word to W - 3 - slack (W - 2 for -1)
            old, self.param_late = self.param_late, None
            x = self.cyc.take_x(old)
            self.x_used.discard(old)
            t = o - 3 - SLACK["param_hold"]
            while t in self.x_used and t < o:
                t += 1
            if t >= o:
                raise PlacementError("param_hold: no free xmem cycle before the result")
            self.x_used.add(t)
            self.put(t, x=x)
        if expect is not None:
            self.check(o, "CHECK_SFP", expect)
            if wb is not None:
                self.pending.append((o + 1, "p", wb, expect))
        if tail_op is not None:
            self.sfu_marks.setdefault(o + 1, self.cfg["sfu_op"])
        elif ops:
            self.cfg["sfu_op"] = ops[-1]
        self.sfu_out = o
        self.stats["sfu_windows"] += 1

    def flush_checks(self, port, addr, t_write):
        """Place every pending check of `addr` before its next write at t_write: in an idle
        cycle of that port, else on the write word itself (the check reads the old value
        before the edge, and the address field already holds addr)."""
        keep = []
        used = self.p_used if port == "p" else self.x_used
        for c in self.pending:
            lo, prt, a, e = c
            if prt != port or a != addr:
                keep.append(c)
                continue
            t = lo
            while t < t_write and t in used:
                t += 1
            kind = "CHECK_PMEM" if port == "p" else "CHECK_XMEM"
            if t < t_write:
                used.add(t)
                self.put(t, **{port + "chk": a})
            else:
                t = t_write
            self.check(t, kind, e)
        self.pending = keep

    def place_checks(self, final=False):
        """Check words use only an address field: they go into a cycle where that port is idle,
        after the write they check and before the next write of the same address."""
        keep = []
        for lo, port, a, e in self.pending:
            used = self.p_used if port == "p" else self.x_used
            limit = self.end() if final else (self.p_next if port == "p" else self.x_next)
            t = lo
            while t < limit and t in used:
                t += 1
            if t >= limit and not final:
                keep.append((lo, port, a, e))
                continue
            while t in used:
                t += 1
            used.add(t)
            if port == "p":
                self.put(t, pchk=a)
                self.check(t, "CHECK_PMEM", e)
            else:
                self.put(t, xchk=a)
                self.check(t, "CHECK_XMEM", e)
        self.pending = keep

    # ------------------------------------------------------------------ output
    def program(self):
        """(program lines with '#! quiet' directives, expect values, stats)."""
        lines, expects, idle = self.cyc.program(self)
        self.stats["idle_words"] = idle
        self.stats["lines"] = self.end()
        return lines, expects, dict(self.stats)

    def program_arrays(self):
        """The program without text: (flags uint8, inst uint64, d uint64, {cycle: d wider than 64
        bits}, cycles preceded by '#! quiet', expect values, stats). Fast storage only."""
        if not self.fast:
            raise ValueError("program_arrays needs the array storage (fast=True)")
        flags, inst, d, big, quiet, expects, idle = self.cyc.arrays(self)
        self.stats["idle_words"] = idle
        self.stats["lines"] = self.end()
        return flags, inst, d, big, quiet, expects, dict(self.stats)

    def idle_words(self):
        """Cycles with no operation and no flag (stats['idle_words'] of program()), without the words."""
        if not self.fast:
            return self.cyc.program(self)[2]
        import numpy as np
        c, T = self.cyc, self.end()
        if T == 0:
            return 0
        v = lambda a, dt: np.frombuffer(a, dtype=dt, count=T)
        return int(((v(c.bits, np.uint16) == 0) & (v(c.xop, np.int8) == 0) & (v(c.xchk, np.int16) < 0) &
                    (v(c.pop, np.int8) == 0) & (v(c.pchk, np.int16) < 0) & (v(c.f, np.uint8) == 0)).sum())


def place(asm, cmds, rearm=False, fast=None):
    p = Placer(asm, rearm, fast)
    p.run(cmds)
    return p
