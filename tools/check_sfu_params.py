#!/usr/bin/env python3
"""Offline check of the SFU constants' 2-cycle rule on a static program (no RTL needed).

    check_sfu_params.py <program.txt | run dir> [...]

The rule (hardware/docs/interfaces.md 7, the same as core_prog_tb's +static monitor): no
`sfu_param_wr` in cycle W-2 or W-1 before any cycle W that consumes a REQUANT / REQUANT_MAXPOOL
code. A cycle consumes a code when its word has sfu_op REQUANT (2) or REQUANT_MAXPOOL (5) and
  - an x_src xmem write (CEN_xmem = WEN_xmem = 0, x_src = 1), or
  - a pmem write (CEN_pmem = WEN_pmem = 0) that stores sfp_out, i.e. the word before had no
    ofifo_rd (corelet `ofifo_rd_q` = 0; a reset word clears it), or
  - the line's CHECK_SFP flag.
It is what makes `hardware/fpga/sfu_store_mcp.sdc` (a 2-cycle multicycle path from the
sfu_params `store` registers) safe: rq_v_q at the edge ending W-1 and the code at the edge
ending W see constants that have been stable for two edges.

Cycles are counted as core_prog_tb counts them: the first program word is cycle 1 (a static
program has one word per cycle). For each file it prints the consumptions checked and the
minimum gap W - P between a consumption and the last sfu_param_wr before it, and on a violation
the first offending consumption cycle W and parameter cycle P. Exit status: 0 = every file
passes, 1 = a violation, 2 = a file that cannot be checked (WAIT bits: its cycle timing depends
on the player; check the --static program, or play it with core_prog_tb +phys).

Library use (programs placed as arrays, e.g. by a fast path that never writes program.txt):
    check_arrays(words, flags=None) -> Result      words: per-cycle 43-bit control words
    check_columns(sfu_op, param_wr, cen_xmem, wen_xmem, x_src, cen_pmem, wen_pmem, ofifo_rd,
                  reset=None, check_sfp=None) -> Result         one value per cycle each
    check_placed(placer) -> Result     a tools/static_sched.Placer, via its program_arrays()
                                       (flags uint8, inst uint64): the array storage of the
                                       fast full-VGG16 path, without building program text
Both are vectorised with numpy when it is installed (tens of millions of cycles in seconds);
check_file streams the text file with a constant-memory state machine (standard library only).
"""
import os
import re
import sys
from dataclasses import dataclass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFS = os.path.join(ROOT, "hardware", "rtl", "core_defs.vh")


def _bits():
    b = {}
    for line in open(DEFS):
        m = re.match(r"\s*`define\s+(INST_\w+|SFU_OP_\w+)\s+(\d+)'?d?(\d+)?(?::(\d+))?", line)
        if m:
            b[m.group(1)] = m.group(2), m.group(3), m.group(4)
    bit = lambda n: int(b[n][0])
    sfu_hi, sfu_lo = int(b["INST_SFU_OP"][0]), int(b["INST_SFU_OP"][2])
    ops = []
    for n in ("SFU_OP_REQUANT", "SFU_OP_REQUANT_MAXPOOL"):
        ops.append(int(b[n][1]) if b[n][1] is not None else int(b[n][0]))
    return dict(param=bit("INST_SFU_PARAM_WR"), cen_x=bit("INST_CEN_XMEM"), wen_x=bit("INST_WEN_XMEM"),
                x_src=bit("INST_X_SRC"), cen_p=bit("INST_CEN_PMEM"), wen_p=bit("INST_WEN_PMEM"),
                ofifo_rd=bit("INST_OFIFO_RD"), sfu_lo=sfu_lo, sfu_w=sfu_hi - sfu_lo + 1, ops=tuple(ops))


B = _bits()
F_RESET, F_CHECK_SFP, F_WAIT = 1, 2, (1 << 2) | (1 << 3)


@dataclass
class Result:
    cycles: int = 0
    consumptions: int = 0
    min_gap: int | None = None        # min W - P over consumptions with a parameter word before them
    violation: tuple | None = None    # (W, P) of the first violation, 1-based cycles
    error: str | None = None

    @property
    def ok(self):
        return self.violation is None and self.error is None

    def line(self, name):
        if self.error:
            return "%s: CANNOT CHECK: %s" % (name, self.error)
        head = "%s: %d cycles, %d requant consumptions checked, min gap W - P %s" % (
            name, self.cycles, self.consumptions, "-" if self.min_gap is None else self.min_gap)
        if self.violation:
            return head + "; VIOLATION: sfu_param_wr at cycle %d, consumption at cycle %d (W - P = %d < 3)" % (
                self.violation[1], self.violation[0], self.violation[0] - self.violation[1])
        return head + "; ok"


class Checker:
    """The rule as a per-cycle state machine: step(flags, word) once per cycle, in order."""

    def __init__(self):
        self.r = Result()
        self.p1 = self.p2 = -10           # the last two parameter cycles
        self.ofrd_q = 0                   # corelet ofifo_rd_q in the current cycle
        self.t = 0

    def step(self, flags, w):
        self.t += 1
        t = self.t
        op = (w >> B["sfu_lo"]) & ((1 << B["sfu_w"]) - 1)
        if op in B["ops"]:
            xw = not (w >> B["cen_x"]) & 1 and not (w >> B["wen_x"]) & 1 and (w >> B["x_src"]) & 1
            pw = not (w >> B["cen_p"]) & 1 and not (w >> B["wen_p"]) & 1 and not self.ofrd_q
            if xw or pw or flags & F_CHECK_SFP:
                r = self.r
                r.consumptions += 1
                last = self.p1 if self.p1 < t else self.p2
                if last > 0:
                    r.min_gap = t - last if r.min_gap is None else min(r.min_gap, t - last)
                bad = [p for p in (self.p2, self.p1) if t - 2 <= p <= t - 1]
                if bad and r.violation is None:
                    r.violation = (t, bad[-1])
        if (w >> B["param"]) & 1:
            self.p2, self.p1 = self.p1, t
        self.ofrd_q = 0 if flags & F_RESET else (w >> B["ofifo_rd"]) & 1
        self.r.cycles = t


def check_file(path):
    """Stream program.txt (or <dir>/program.txt)."""
    if os.path.isdir(path):
        path = os.path.join(path, "program.txt")
    c = Checker()
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line[0] == "#":
                continue
            f, w = line.split(None, 2)[:2]
            f = int(f, 16)
            if f & F_WAIT:
                c.r.error = "WAIT bits (cycle %d): the player inserts idle cycles; check the --static program" % (c.t + 1)
                return c.r
            c.step(f, int(w, 16))
    return c.r


def check_columns(sfu_op, param_wr, cen_xmem, wen_xmem, x_src, cen_pmem, wen_pmem, ofifo_rd,
                  reset=None, check_sfp=None):
    """The rule on per-cycle columns (cycle i = element i, reported 1-based)."""
    try:
        import numpy as np
    except ImportError:                                  # plain loop, same rule
        n = len(sfu_op)
        c = Checker()
        for i in range(n):
            w = (int(sfu_op[i]) << B["sfu_lo"]) | (int(param_wr[i]) << B["param"]) | \
                (int(cen_xmem[i]) << B["cen_x"]) | (int(wen_xmem[i]) << B["wen_x"]) | \
                (int(x_src[i]) << B["x_src"]) | (int(cen_pmem[i]) << B["cen_p"]) | \
                (int(wen_pmem[i]) << B["wen_p"]) | (int(ofifo_rd[i]) << B["ofifo_rd"])
            f = (F_RESET if reset is not None and reset[i] else 0) | \
                (F_CHECK_SFP if check_sfp is not None and check_sfp[i] else 0)
            c.step(f, w)
        return c.r
    a = lambda x: np.asarray(x).astype(bool)
    n = len(sfu_op)
    r = Result(cycles=n)
    if n == 0:
        return r
    op = np.asarray(sfu_op)
    rq = np.isin(op, B["ops"])
    param = a(param_wr)
    rst = a(reset) if reset is not None else np.zeros(n, bool)
    chk = a(check_sfp) if check_sfp is not None else np.zeros(n, bool)
    ofrd_q = np.zeros(n, bool)
    ofrd_q[1:] = a(ofifo_rd)[:-1] & ~rst[:-1]
    xw = ~a(cen_xmem) & ~a(wen_xmem) & a(x_src)
    pw = ~a(cen_pmem) & ~a(wen_pmem) & ~ofrd_q
    cons = rq & (xw | pw | chk)
    r.consumptions = int(cons.sum())
    if not r.consumptions:
        return r
    w_idx = np.flatnonzero(cons)
    p_idx = np.flatnonzero(param)
    k = np.searchsorted(p_idx, w_idx) - 1                       # last param strictly before W
    has = k >= 0
    if has.any():
        r.min_gap = int((w_idx[has] - p_idx[k[has]]).min())
    p1 = np.zeros(n, bool)
    p1[1:] = param[:-1]
    p2 = np.zeros(n, bool)
    p2[2:] = param[:-2]
    bad = cons & (p1 | p2)
    if bad.any():
        W = int(np.argmax(bad))
        P = W - 1 if p1[W] else W - 2
        r.violation = (W + 1, P + 1)
    return r


def check_arrays(words, flags=None):
    """The rule on per-cycle control words (and optional per-cycle flag bytes)."""
    try:
        import numpy as np
    except ImportError:
        c = Checker()
        for i, w in enumerate(words):
            c.step(int(flags[i]) if flags is not None else 0, int(w))
        return c.r
    w = np.asarray(words, dtype=np.uint64)
    f = np.asarray(flags, dtype=np.uint64) if flags is not None else np.zeros(len(w), np.uint64)
    bit = lambda k: ((w >> np.uint64(k)) & np.uint64(1)).astype(bool)
    op = ((w >> np.uint64(B["sfu_lo"])) & np.uint64((1 << B["sfu_w"]) - 1)).astype(np.int64)
    return check_columns(op, bit(B["param"]), bit(B["cen_x"]), bit(B["wen_x"]), bit(B["x_src"]),
                         bit(B["cen_p"]), bit(B["wen_p"]), bit(B["ofifo_rd"]),
                         (f & np.uint64(F_RESET)).astype(bool), (f & np.uint64(F_CHECK_SFP)).astype(bool))


def check_placed(placer):
    """The rule on a tools/static_sched.Placer after run(), through its program_arrays() (the
    flat-array storage the full-VGG16 fast path uses): no program text is built."""
    flags, inst = placer.program_arrays()[:2]
    return check_arrays(inst, flags)


def main(argv=None):
    paths = (argv if argv is not None else sys.argv[1:])
    if not paths or paths[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if paths else 2
    status = 0
    for p in paths:
        r = check_file(p)
        print(r.line(p))
        if r.error:
            status = max(status, 2)
        elif r.violation:
            status = max(status, 1) if status != 2 else 2
    return status


if __name__ == "__main__":
    sys.exit(main())
