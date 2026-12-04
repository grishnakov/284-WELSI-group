#!/usr/bin/env python3
"""Expand a command file into the per-cycle program the core_prog_tb player runs.

    assemble_prog.py prog.cmd --out DIR [--bubbles P --seed S] [--psum-bw 16] [--static]

Writes DIR/program.txt (one control word per clock, format in hardware/tb/core_prog_tb.v)
and DIR/expect.txt. Control-word bit positions are read from hardware/rtl/core_defs.vh.
Standard library only.

Command file: one command per line, '#' starts a comment, numbers are decimal or 0x hex.

  NAME <text>                          program name for the report
  RESET [n]                            n reset cycles (default 4), then one idle cycle
  CONFIG [mode=WS|OS] [act_signed=0|1] [sfu_op=N] [nowait]
                                       change configuration bits. Unless nowait: wait for
                                       corelet `quiet` first (the player also checks the
                                       OFIFO is empty at the mode change), then 2 idle
                                       cycles so the mode register and the PE clear settle
  LOAD <addr> <word> [<word> ...]      xmem writes from the bus, x_src = 0
  PRELOAD_W <addr> <n>                 WS: n weight words xmem -> L0, then n cycles of
                                       l0_rd + load, then wait for `quiet`
  CLEAR_OS_ACC                         no cycles. PE sums are clear after reset, a mode change
                                       or a full drain (PR #1); refuses if a tile is undrained
  GEMM_TILE WS act=<addr> n=<N> [macs=<M>]
                                       N activation words xmem -> L0, then N cycles of
                                       l0_rd + execute (N <= 64)
  GEMM_TILE WS pix=<a0,a1,..> [macs=<M>]
                                       the same with an explicit list of activation word
                                       addresses (a gather: only the pixels a program needs)
  GEMM_TILE OS act=<addr> w=<addr> k=<K> [macs=<M>]
                                       per chunk of <= 64 reduction steps: weights -> IFIFO,
                                       activations -> L0, then l0_rd + ififo_rd + execute.
                                       Waits for `quiet` between chunks; PE sums are held
  GEMM_TILE OS tr=<a0,a1,..> w=<addr> k=<K> [macs=<M>]
                                       the same with the activations through the transposed
                                       L0 write (l0_tr, rtl/buffers/l0.v): K pixel words (K a
                                       multiple of rows), word i goes into L0 row i % rows as
                                       `rows` entries (its lanes in order), so each group of
                                       `rows` consecutive words is `rows` reduction steps for
                                       all rows. One word per 9 cycles (xmem read, wr + tr,
                                       then L0 busy for 8 cycles); the chunk's IFIFO weight
                                       reads go into the busy cycles. A reset clears L0's row
                                       counter; each chunk writes whole groups, so it ends at 0
  DRAIN_OS                             wait for `quiet`, then `row` cycles of os_drain
  STORE_PSUM <base> <n>                n x (wait for ofifo_valid, ofifo_rd, pmem write at
                                       base+i in the next cycle)
  STORE_PSUM_SELECT <base> <n> <indices>
                                       drain n OFIFO entries, storing only comma-separated
                                       entry indices contiguously from base
  PSUM_CHECK <addr> <hex>              pmem word must equal hex
  SFU addrs=<a,b,..> [ops=<op,...>] [expect=<hex>] [wb=<addr>]
                                       ops: optional per-read SFU op codes (0=ReLU, 1=raw,
                                       4=accumulate shifted left by 4); the last one stays set
                                       reset (clears the SFU), read each address with acc
                                       one cycle behind, check sfp_out, and optionally write
                                       sfp_out to pmem wb and check it there. Without expect
                                       nothing is checked: the word after the last acc only
                                       carries the wb write, if any (raw partial sums)
  POOL addrs=<a,b,..> [expect=<hex>] [xwb=<addr>]
                                       max-pool (needs CONFIG sfu_op=3): reset (clears the
                                       running max), read each xmem address with acc one
                                       cycle behind, check sfp_out (codes zero-extended per
                                       lane) in the first cycle after the last acc. xwb also
                                       writes code_out to xmem in that word (x_src = 1,
                                       checked as XSRC_WRITE). Needs expect or xwb
  PARAMS m=<M0,..,M7> b=<B0,..,B7> s=<S> | PARAMS <13 hex words>
                                       load one 8-channel tile of SFU REQUANT constants:
                                       13 words with sfu_param_wr = 1, D_xmem = the word, in
                                       the order of interfaces.md 7 (words 0-3: M_2w in [15:0],
                                       M_2w+1 in [31:16]; 4-11: B_0..B_7; 12: S in [5:0]).
                                       M, B decimal (signed) or 0x hex; fewer than 8 values
                                       are padded with 0
  REQUANT addrs=<a,b,..> xwb=<addr> [expect=<hex>]
                                       REQUANT window (needs CONFIG sfu_op=2): reset, read
                                       each pmem address with acc one cycle behind, one idle
                                       word (REQUANT latency 2: code_out is valid in the
                                       second word after the last acc), then write code_out
                                       to xmem xwb (x_src = 1, checked as XSRC_WRITE). With
                                       expect, the next word checks xmem[xwb] (8 codes)
  REQUANT_POOL addrs=<a,..;b,..;..> xwb=<addr> [expect=<hex>]
                                       requantize + 2x2 max-pool in one window (needs CONFIG
                                       sfu_op=2; rtl/sfu/sfu.v REQUANT_MAXPOOL): the pmem
                                       words of each pixel, pixels separated by ';'. Reset,
                                       the reads with acc one behind, under sfu_op 5 on the
                                       first read of every pixel after the first (fold) and
                                       2 otherwise, two words under sfu_op 5 (fold the last
                                       pixel, multiply-add register), then the x_src write of
                                       code_out = REQUANT(max of the pixel sums): latency 3.
                                       The op is back to 2 after it
  FILL <addr> <n> [<hex word>]         n xmem writes of one bus word (default 0), x_src = 0
  STORE expect=<hex>                   check sfp_out now
  XSRC_WRITE <addr>                    write SFU code_out to xmem (x_src = 1); the player
                                       checks at the next line that xmem holds the code it saw
  XMEM_CHECK <addr> <hex>              xmem word must equal hex
  EXPECT_MODE_ERR 0|1                  mode_err must be 0 / 1 here
  IDLE <n>                             n idle cycles
  END                                  stop reading

--bubbles P inserts an idle cycle after any line with probability P (seeded), except
between an ofifo_rd and its pmem write, which must be adjacent.

Flags are the 2-hex-digit field of main (core_prog_tb.v header). By default this assembler
sets the WAIT_QUIET and WAIT_OFIFO bits, test-only conveniences, so these programs do not
hard-code other parts' latencies: the player inserts idle cycles until the condition holds,
and the cycle count is more than the line count.

Static schedule (--static; what compiler-emitted programs use, Plan 9, interfaces.md 10):
no WAIT bits, one line per cycle, so the cycle count equals the line count (+ the player's 2
trailing idle cycles). Two placements:

  --placement tight (default). tools/static_sched.py places every operation of every command
      at the earliest cycle the RTL allows (interfaces.md 10.1), commands overlapping: fills
      under executes, stores under executes, ofifo_rd every cycle, the next pass and the reset
      in the store's tail, SFU windows back to back, OS tiles overlapping drain and store.
      The data words, the expected values and the order of everything a command does are the
      same as in the sequential schedule. Programs with an EXPECT_MODE_ERR 1 line (tests of
      the mode guard) and --bubbles runs keep the sequential placement (the tool says so).
  --placement seq. Each command after the previous one: where the WAIT program would set a
      WAIT bit, the exact number of idle words the player would have waited (keeping the
      line's mode, act_signed and sfu_op bits, as the player's own idle words do), so the
      cycle count equals the WAIT program's. The counts come from a cycle model of the core
      (class Timing: corelet `inflight` = rows + cols after the last load / execute /
      os_drain, the skewed L0 / IFIFO pops, WS results captured by the OFIFO rows + cols edges
      after their execute, OS drain results in the same cycle, ofifo_rd popping one edge later
      and every other cycle, resets, and the mode register), stepped over the final program,
      bubbles included. Each line that had WAIT_QUIET is preceded by a "#! quiet" directive.

Both files start with "#! static". `core_prog_tb +static` checks the schedule: it fails a WAIT
bit and a "#! quiet" line that finds the corelet not quiet, and every cycle it runs the
physical monitors (OFIFO pop of an incomplete vector, L0 / IFIFO pop of an empty row or
column, FIFO overflow), so a program that is too short cannot pass (make regress-static);
`make limits` moves each placement limit one cycle tighter and expects the RTL run to fail.
Without --static the output is the WAIT-bit program, as before.
"""
import argparse
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFS = os.path.join(ROOT, "hardware", "rtl", "core_defs.vh")

F = {"RESET": 0, "CHECK_SFP": 1, "WAIT_QUIET": 2, "WAIT_OFIFO": 3,
     "CHECK_MODE_ERR": 4, "CHECK_PMEM": 5, "CHECK_XMEM": 6, "CHECK_XSRC": 7}
FIFO_DEPTH = 64


def load_defs():
    bits = {}
    for line in open(DEFS):
        m = re.match(r"\s*`define\s+(INST_\w+|SFU_OP_\w+)\s+(\d+)(?::(\d+))?", line)
        if m:
            hi = int(m.group(2))
            lo = int(m.group(3)) if m.group(3) else hi
            bits[m.group(1)] = (hi, lo)
    for need in ("INST_LOAD", "INST_EXECUTE", "INST_L0_WR", "INST_L0_RD", "INST_IFIFO_RD",
                 "INST_IFIFO_WR", "INST_OFIFO_RD", "INST_A_XMEM", "INST_WEN_XMEM", "INST_CEN_XMEM",
                 "INST_A_PMEM", "INST_WEN_PMEM", "INST_CEN_PMEM", "INST_ACC", "INST_MODE",
                 "INST_OS_DRAIN", "INST_ACT_SIGNED", "INST_SFU_OP", "INST_X_SRC", "INST_EXT_BW"):
        if need not in bits:
            sys.exit("core_defs.vh has no %s" % need)
    return bits


class Asm:
    def __init__(self, bits, rows, cols, psum_bw):
        self.b = bits
        self.rows, self.cols, self.psum_bw = rows, cols, psum_bw
        self.cfg = {"mode": 0, "act_signed": 0, "sfu_op": 0}
        self.lines = []        # (flags, inst, d, glued_to_previous)
        self.expect = []
        self.name = "unnamed"
        self.macs = 0
        self.os_dirty = False
        self.bus_words = 0     # words taken from the D_xmem bus (LOAD, FILL, PARAMS)

    def field(self, word, name, value):
        hi, lo = self.b[name]
        width = hi - lo + 1
        if value < 0 or value >= (1 << width):
            raise ValueError("%s = %d does not fit %d bits" % (name, value, width))
        return (word & ~(((1 << width) - 1) << lo)) | (value << lo)

    def word(self, **kw):
        w = 0
        for name, v in (("INST_CEN_XMEM", 1), ("INST_WEN_XMEM", 1), ("INST_CEN_PMEM", 1), ("INST_WEN_PMEM", 1)):
            w = self.field(w, name, v)
        w = self.field(w, "INST_MODE", self.cfg["mode"])
        w = self.field(w, "INST_ACT_SIGNED", self.cfg["act_signed"])
        w = self.field(w, "INST_SFU_OP", self.cfg["sfu_op"])
        for key, v in kw.items():
            if key == "xread":
                w = self.field(w, "INST_CEN_XMEM", 0); w = self.field(w, "INST_WEN_XMEM", 1); w = self.field(w, "INST_A_XMEM", v)
            elif key == "xwrite":
                w = self.field(w, "INST_CEN_XMEM", 0); w = self.field(w, "INST_WEN_XMEM", 0); w = self.field(w, "INST_A_XMEM", v)
            elif key == "xaddr":
                w = self.field(w, "INST_A_XMEM", v)
            elif key == "pread":
                w = self.field(w, "INST_CEN_PMEM", 0); w = self.field(w, "INST_WEN_PMEM", 1); w = self.field(w, "INST_A_PMEM", v)
            elif key == "pwrite":
                w = self.field(w, "INST_CEN_PMEM", 0); w = self.field(w, "INST_WEN_PMEM", 0); w = self.field(w, "INST_A_PMEM", v)
            elif key == "paddr":
                w = self.field(w, "INST_A_PMEM", v)
            else:
                w = self.field(w, "INST_" + key.upper(), int(v))
        return w

    def emit(self, flags=(), d=0, glued=False, expect=None, **kw):
        f = 0
        for name in flags:
            f |= 1 << F[name]
        assert f < 0x100, "flags must fit the 2-hex-digit field"
        self.lines.append((f, self.word(**kw), d, glued))
        if expect is not None:
            self.expect.append(expect)

    def idle(self, n=1, flags=()):
        for _ in range(n):
            self.emit(flags=flags)

    def fill_list(self, addrs, wr_bit):
        """xmem reads of the given addresses into a FIFO; the write follows each read by one cycle."""
        for i in range(len(addrs) + 1):
            kw = {}
            if i < len(addrs):
                kw["xread"] = addrs[i]
            if i > 0:
                kw[wr_bit] = 1
            self.emit(**kw)

    def fill(self, addr, n, wr_bit):
        """n xmem reads into a FIFO; the write follows each read by one cycle."""
        for i in range(n + 1):
            kw = {}
            if i < n:
                kw["xread"] = addr + i
            if i > 0:
                kw[wr_bit] = 1
            self.emit(**kw)

    # ------------------------------------------------------------------ commands
    def cmd(self, op, args, kv):
        rows = self.rows
        if op == "NAME":
            self.name = "_".join(args)
        elif op == "RESET":
            n = int(args[0], 0) if args else 4
            self.idle(n, flags=("RESET",))
            self.idle(1)
        elif op == "CONFIG":
            if "nowait" not in args:
                self.idle(1, flags=("WAIT_QUIET",))
            if "mode" in kv:
                self.cfg["mode"] = {"WS": 0, "OS": 1}[kv["mode"].upper()]
            if "act_signed" in kv:
                self.cfg["act_signed"] = int(kv["act_signed"], 0)
            if "sfu_op" in kv:
                self.cfg["sfu_op"] = int(kv["sfu_op"], 0)
            self.idle(1)
            if "nowait" not in args:
                self.idle(2)
        elif op == "LOAD":
            addr = int(args[0], 0)
            for i, word in enumerate(args[1:]):
                self.emit(xwrite=addr + i, d=int(word, 16))
            self.bus_words += len(args) - 1
        elif op == "PRELOAD_W":
            self.require_mode(0, op)
            addr, n = int(args[0], 0), int(args[1], 0)
            self.check_depth(n, op)
            self.idle(1, flags=("WAIT_QUIET",))
            self.fill(addr, n, "l0_wr")
            for _ in range(n):
                self.emit(l0_rd=1, load=1)
            self.idle(1, flags=("WAIT_QUIET",))
        elif op == "CLEAR_OS_ACC":
            if self.os_dirty:
                sys.exit("CLEAR_OS_ACC: the previous OS tile was not drained (use DRAIN_OS)")
        elif op == "GEMM_TILE":
            mode = args[0].upper()
            if mode == "WS":
                self.require_mode(0, op)
                if "pix" in kv:
                    pix = [int(x, 0) for x in kv["pix"].split(",")]
                    n = len(pix)
                else:
                    act, n = int(kv["act"], 0), int(kv["n"], 0)
                    pix = [act + i for i in range(n)]
                self.check_depth(n, op)
                self.idle(1, flags=("WAIT_QUIET",))
                self.fill_list(pix, "l0_wr")
                for _ in range(n):
                    self.emit(l0_rd=1, execute=1)
                self.macs += int(kv.get("macs", str(n * rows * self.cols)), 0)
            elif mode == "OS":
                self.require_mode(1, op)
                w, k = int(kv["w"], 0), int(kv["k"], 0)
                tr = [int(a, 0) for a in kv["tr"].split(",")] if "tr" in kv else None
                act = None if tr is not None else int(kv["act"], 0)
                if tr is not None and (k % rows or len(tr) != k):
                    raise ValueError("tr= needs K = %d pixel words, K a multiple of %d" % (k, rows))
                done = 0
                while done < k:
                    c = min(FIFO_DEPTH, k - done)
                    self.idle(1, flags=("WAIT_QUIET",))
                    if tr is not None:
                        self.fill_tr(tr[done:done + c], w + done)
                    else:
                        self.fill(w + done, c, "ififo_wr")
                        self.fill(act + done, c, "l0_wr")
                    for _ in range(c):
                        self.emit(l0_rd=1, ififo_rd=1, execute=1)
                    done += c
                self.os_dirty = True
                self.macs += int(kv.get("macs", str(k * rows * self.cols)), 0)
            else:
                sys.exit("GEMM_TILE needs WS or OS")
        elif op == "DRAIN_OS":
            self.require_mode(1, op)
            self.idle(1, flags=("WAIT_QUIET",))
            for _ in range(rows):
                self.emit(os_drain=1)
            self.os_dirty = False
        elif op == "STORE_PSUM":
            base, n = int(args[0], 0), int(args[1], 0)
            for i in range(n):
                self.emit(flags=("WAIT_OFIFO",), ofifo_rd=1)
                self.emit(glued=True, pwrite=base + i)
        elif op == "STORE_PSUM_SELECT":
            base, n = int(args[0], 0), int(args[1], 0)
            selected = [int(i, 0) for i in args[2].split(",")]
            if len(set(selected)) != len(selected) or any(i < 0 or i >= n for i in selected):
                sys.exit("STORE_PSUM_SELECT indices must be unique and in range")
            locations = {entry: i for i, entry in enumerate(selected)}
            for i in range(n):
                self.emit(flags=("WAIT_OFIFO",), ofifo_rd=1)
                if i in locations:
                    self.emit(glued=True, pwrite=base + locations[i])
        elif op == "PSUM_CHECK":
            self.emit(flags=("CHECK_PMEM",), paddr=int(args[0], 0), expect=args[1])
        elif op == "SFU":
            addrs = [int(a, 0) for a in kv["addrs"].split(",")]
            ops = [int(o, 0) for o in kv["ops"].split(",")] if "ops" in kv else None
            if ops is not None and len(ops) != len(addrs):
                sys.exit("SFU ops must have one operation per address")
            self.acc_window(addrs, "pread", ops)
            if "expect" not in kv:
                if "wb" in kv:
                    self.emit(pwrite=int(kv["wb"], 0))
            elif "wb" in kv:
                wb = int(kv["wb"], 0)
                self.emit(flags=("CHECK_SFP",), expect=kv["expect"], pwrite=wb)
                self.emit(flags=("CHECK_PMEM",), paddr=wb, expect=kv["expect"])
            else:
                self.emit(flags=("CHECK_SFP",), expect=kv["expect"])
        elif op == "POOL":
            if self.cfg["sfu_op"] != 3:
                sys.exit("POOL needs CONFIG sfu_op=3 (MAXPOOL) first")
            if "expect" not in kv and "xwb" not in kv:
                sys.exit("POOL needs expect= or xwb=")
            addrs = [int(a, 0) for a in kv["addrs"].split(",")]
            self.acc_window(addrs, "xread")
            flags, kw = [], {}
            if "expect" in kv:
                flags.append("CHECK_SFP")
            if "xwb" in kv:
                flags.append("CHECK_XSRC")
                kw = {"x_src": 1, "xwrite": int(kv["xwb"], 0)}
            self.emit(flags=flags, expect=kv.get("expect"), **kw)
        elif op == "PARAMS":
            words = self.param_words(args, kv)
            for word in words:
                self.emit(sfu_param_wr=1, d=word)
            self.bus_words += len(words)
        elif op == "REQUANT":
            if self.cfg["sfu_op"] != 2:
                sys.exit("REQUANT needs CONFIG sfu_op=2 (REQUANT) first")
            addrs = [int(a, 0) for a in kv["addrs"].split(",")]
            xwb = int(kv["xwb"], 0)
            self.acc_window(addrs, "pread")
            self.idle(1)                       # code_out shows the previous sum here
            self.emit(flags=("CHECK_XSRC",), x_src=1, xwrite=xwb)
            if "expect" in kv:
                self.emit(flags=("CHECK_XMEM",), xaddr=xwb, expect=kv["expect"])
        elif op == "REQUANT_POOL":
            if self.cfg["sfu_op"] != 2:
                sys.exit("REQUANT_POOL needs CONFIG sfu_op=2 (REQUANT) first")
            import static_sched
            addrs, ops = static_sched.requant_pool_reads(kv["addrs"])
            xwb = int(kv["xwb"], 0)
            self.acc_window(addrs, "pread", ops)
            self.cfg["sfu_op"] = 5
            self.idle(2)                       # fold the last pixel; multiply-add register
            self.emit(flags=("CHECK_XSRC",), x_src=1, xwrite=xwb)
            self.cfg["sfu_op"] = 2
            if "expect" in kv:
                self.emit(flags=("CHECK_XMEM",), xaddr=xwb, expect=kv["expect"])
        elif op == "FILL":
            addr, n = int(args[0], 0), int(args[1], 0)
            word = int(args[2], 16) if len(args) > 2 else 0
            for i in range(n):
                self.emit(xwrite=addr + i, d=word)
            self.bus_words += n
        elif op == "STORE":
            self.emit(flags=("CHECK_SFP",), expect=kv["expect"])
        elif op == "XSRC_WRITE":
            self.emit(flags=("CHECK_XSRC",), x_src=1, xwrite=int(args[0], 0))
        elif op == "XMEM_CHECK":
            self.emit(flags=("CHECK_XMEM",), xaddr=int(args[0], 0), expect=args[1])
        elif op == "EXPECT_MODE_ERR":
            self.emit(flags=("CHECK_MODE_ERR",), expect="%x" % (1 if int(args[0]) else 0))
        elif op == "IDLE":
            self.idle(int(args[0], 0))
        else:
            sys.exit("unknown command %s" % op)

    def fill_tr(self, acts, waddr):
        """Transposed L0 writes of the pixel words at `acts` (one per 9 cycles: xmem read,
        wr + tr with the word, 8 busy cycles of which 7 are free here), with one IFIFO weight
        word per slot read in the free cycles (len(acts) weights from waddr)."""
        for i, a in enumerate(acts):
            self.emit(xread=a)                           # slot cycle 0
            self.emit(l0_wr=1, l0_tr=1, xread=waddr + i)  # 1: L0 latches the word; read a weight
            self.emit(ififo_wr=1)                         # 2: the weight -> IFIFO
            self.idle(6)                                  # 3..8: L0 busy pushing the lanes

    def acc_window(self, addrs, read, ops=None):
        """reset (clears the SFU), then each address read with acc one cycle behind.
        ops: optional sfu_op per read (applied in that read's acc cycle); the last stays set."""
        self.idle(1, flags=("RESET",))
        for j in range(len(addrs) + 1):
            kw = {}
            if j < len(addrs):
                kw[read] = addrs[j]
            if j > 0:
                kw["acc"] = 1
            if ops:
                kw["sfu_op"] = ops[max(j - 1, 0)]
            self.emit(**kw)
        if ops:
            self.cfg["sfu_op"] = ops[-1]

    @staticmethod
    def param_words(args, kv):
        """The 13 sfu_param_wr bus words of one tile (interfaces.md 7, sfu_params.v)."""
        if args:
            if len(args) != 13 or kv:
                raise ValueError("PARAMS takes 13 hex words or m= b= s=")
            return [int(a, 16) for a in args]
        vals = lambda key: [int(v, 0) for v in kv[key].split(",")] if kv.get(key) else []
        m, b, sh = vals("m"), vals("b"), int(kv["s"], 0)
        if len(m) > 8 or len(b) > 8:
            raise ValueError("PARAMS: at most 8 channels per tile")
        m += [0] * (8 - len(m))
        b += [0] * (8 - len(b))
        for v in m:
            if not -(1 << 15) <= v < (1 << 15):
                raise ValueError("PARAMS: M = %d does not fit 16 signed bits" % v)
        for v in b:
            if not -(1 << 31) <= v < (1 << 31):
                raise ValueError("PARAMS: B = %d does not fit 32 signed bits" % v)
        if not 0 <= sh < 64:
            raise ValueError("PARAMS: S = %d does not fit 6 bits" % sh)
        words = [(m[2 * w] & 0xffff) | ((m[2 * w + 1] & 0xffff) << 16) for w in range(4)]
        words += [v & 0xffffffff for v in b]
        words.append(sh)
        return words

    def require_mode(self, mode, op):
        if self.cfg["mode"] != mode:
            sys.exit("%s needs CONFIG mode=%s first" % (op, "WS" if mode == 0 else "OS"))

    def check_depth(self, n, op):
        if not 0 < n <= FIFO_DEPTH:
            sys.exit("%s: %d words do not fit a %d-entry FIFO" % (op, n, FIFO_DEPTH))

    def idle_of(self, w):
        """An idle word (both SRAMs disabled) keeping the configuration bits of w, as the
        player's idle_of() does during a wait."""
        keep = 0
        for name in ("INST_MODE", "INST_ACT_SIGNED", "INST_SFU_OP"):
            hi, lo = self.b[name]
            keep = self.field(keep, name, (w >> lo) & ((1 << (hi - lo + 1)) - 1))
        for name in ("INST_CEN_XMEM", "INST_WEN_XMEM", "INST_CEN_PMEM", "INST_WEN_PMEM"):
            keep = self.field(keep, name, 1)
        return keep

    def write(self, out, bubbles, seed, static=False):
        """Write program.txt and expect.txt. Returns (lines, bubbles inserted); with
        static=True also fills self.static_stats (see Timing)."""
        rng = random.Random(seed)
        hexw = (self.b["INST_EXT_BW"][0] + 3) // 4
        os.makedirs(out, exist_ok=True)
        wait_mask = (1 << F["WAIT_QUIET"]) | (1 << F["WAIT_OFIFO"])
        tm = Timing(self.b, self.rows, self.cols) if static else None
        lines, inserted = [], 0
        for idx, (f, w, d, glued) in enumerate(self.lines):
            if bubbles and idx > 0 and not glued and rng.random() < bubbles:
                # an idle word keeping the configuration bits of the next line
                keep = self.idle_of(w)
                lines.append("%02x %0*x %08x" % (0, hexw, keep, 0))
                inserted += 1
                if tm:
                    tm.step(0, keep)
            if tm and f & wait_mask:
                # Static schedule: the idle words the player would have waited, then the
                # line without its WAIT bits. A "#! quiet" directive marks a line that must
                # find corelet `quiet` (checked by core_prog_tb +static).
                n = tm.idles_before(f & (1 << F["WAIT_QUIET"]), f & (1 << F["WAIT_OFIFO"]))
                keep = self.idle_of(w)
                for _ in range(n):
                    lines.append("%02x %0*x %08x" % (0, hexw, keep, 0))
                    tm.step(0, keep)
                if f & (1 << F["WAIT_QUIET"]):
                    lines.append("#! quiet")
                f &= ~wait_mask
            if tm:
                tm.step(f, w)
            lines.append("%02x %0*x %08x" % (f, hexw, w, d))
        with open(os.path.join(out, "program.txt"), "w", newline="\n") as fh:
            fh.write("#! name %s\n#! macs %d\n" % (self.name, self.macs))
            if static:
                fh.write("#! static\n")
                fh.write("# generated by tools/assemble_prog.py --static; flags inst d_xmem (hex). "
                         "No WAIT bits: one line per cycle\n")
            else:
                fh.write("# generated by tools/assemble_prog.py; flags inst d_xmem (hex)\n")
            fh.write("\n".join(lines) + "\n")
        with open(os.path.join(out, "expect.txt"), "w", newline="\n") as fh:
            for e in self.expect:
                fh.write(e + "\n")
        self.static_stats = tm.stats if tm else None
        return sum(1 for l in lines if not l.startswith("#")), inserted


class Timing:
    """Cycle model of one core for the static schedule (--static).

    Steps once per program word, in play order, and tracks what the WAIT bits would poll:
    the corelet `quiet` term (L0 and IFIFO empty, `inflight` = 0) and the OFIFO contents.
    Cycle t is the t-th word played; "edge t" is the rising edge that ends it; a word
    applied in cycle t sees the state after edge t-1 (core_prog_tb.v header). Latencies
    (interfaces.md 5, 6, 13; rtl/corelet.v, rtl/buffers, rtl/array):

      inflight   load / execute / os_drain at t reload it to rows+cols at edge t; it is 0
                 after edge t+rows+cols, so quiet can hold from cycle t+rows+cols+1
      L0, IFIFO  l0_wr / ififo_wr at t push at edge t; rd at t pops row (column) i at
                 edge t+1+i (registered, skewed rd_en), so the last row is empty after
                 edge t+rows (t+cols)
      WS result  execute at t (mode WS): column c captured by the OFIFO at edge
                 t+rows+c+1, so the whole vector (ofifo_valid) after edge t+rows+cols
      OS result  os_drain at t (mode OS): all columns valid in cycle t, captured at edge t
      ofifo_rd   at t pops at edge t+1, so the next ofifo_rd goes at t+2 or later
      reset      a RESET word clears the FIFOs, inflight, the array tokens and the mode

    The mode register (mode_ctrl) is modelled with corelet `busy`, so a rejected mode
    request (mode_switch) leaves the model in the old mode as it leaves the RTL.

    idles_before(quiet, ofifo) returns the exact number of idle words the player's WAIT
    would play before the next word. Every term is exact for programs in which every L0 /
    IFIFO pop finds data (true of every command of this assembler); if a row were read
    while empty, the L0 / IFIFO term would be an upper bound (pop times assume data), so
    the count stays sufficient. A wait that can never end (data left in L0 / IFIFO, no
    result in flight for an ofifo_rd) is an error, as the WAIT would time out.

    The latencies are the ones rtl/corelet.v already assumes (PENDING(PART-A) FLIGHT =
    row + col, PENDING(DECISION) OFIFO pop one cycle after ofifo_rd). If a part changes
    them, static programs must be re-assembled; core_prog_tb +static then catches any
    program that has become too short.
    """

    def __init__(self, bits, rows, cols):
        self.rows, self.cols, self.flight = rows, cols, rows + cols
        bit = lambda name: bits[name][1]
        self.B = {k: 1 << bit("INST_" + k) for k in (
            "LOAD", "EXECUTE", "L0_WR", "L0_RD", "IFIFO_RD", "IFIFO_WR", "OFIFO_RD",
            "ACC", "OS_DRAIN", "L0_TR")}
        self.mode_bit = bit("INST_MODE")
        self.t = 0
        self.stats = {"waits": 0, "quiet_waits": 0, "ofifo_waits": 0, "idle_words": 0,
                      "quiet_idle": 0, "ofifo_idle": 0}
        self.reset()

    def reset(self):
        self.last_tok = None          # cycle of the last load / execute / os_drain
        self.l0_cnt = self.if_cnt = 0  # entries pushed and not yet popped
        self.l0_rd = self.if_rd = None  # cycle of the last rd
        self.vec = []                 # per result vector: (first column captured, last captured) edge
        self.n_rd = 0                 # ofifo_rd words since reset (vector n_rd is the next to read)
        self.pops = []                # edges at which those reads pop
        self.last_ofifo_rd = None
        self.mode = 0
        self.os_open = False
        self.drains = 0
        self.acc_prev = False

    # state seen by the word of cycle t (after edge t-1)
    def quiet_from(self):
        """First cycle (>= now) at which quiet holds if only idle words are played."""
        if self.l0_cnt or self.if_cnt:
            raise ValueError("static schedule: a wait for quiet with %d L0 / %d IFIFO entries never read"
                             % (self.l0_cnt, self.if_cnt))
        t = self.t + 1
        if self.last_tok is not None:
            t = max(t, self.last_tok + self.flight + 1)
        if self.l0_rd is not None:
            t = max(t, self.l0_rd + self.rows + 1)
        if self.if_rd is not None:
            t = max(t, self.if_rd + self.cols + 1)
        return t

    def ofifo_from(self):
        """First cycle (>= now) at which ofifo_valid shows the next vector, not already popped."""
        if self.n_rd >= len(self.vec):
            raise ValueError("static schedule: ofifo_rd with no result vector in flight")
        t = max(self.t + 1, self.vec[self.n_rd][1] + 1)
        if self.last_ofifo_rd is not None:
            t = max(t, self.last_ofifo_rd + 2)
        return t

    def idles_before(self, quiet, ofifo):
        now = self.t + 1
        n = q = o = 0
        if quiet:
            q = self.quiet_from() - now
            self.stats["quiet_waits"] += 1
            self.stats["quiet_idle"] += q
        if ofifo:
            o = self.ofifo_from() - now
            self.stats["ofifo_waits"] += 1
            self.stats["ofifo_idle"] += o
        # The player waits for quiet first, then for the OFIFO; both conditions only
        # become true with time under idle words, so the later of the two is the answer.
        n = max(q, o)
        self.stats["waits"] += 1
        self.stats["idle_words"] += n
        return n

    def _ofifo_empty(self, t):
        popped = sum(1 for e in self.pops if e <= t - 1)
        return popped >= len(self.vec) or self.vec[popped][0] > t - 1

    def step(self, flags, w):
        """Advance one cycle with word w (flags: the program-line flags)."""
        self.t += 1
        t = self.t
        if flags & (1 << F["RESET"]):
            self.reset()
            return
        B = self.B
        tok = w & (B["LOAD"] | B["EXECUTE"] | B["OS_DRAIN"])
        if w & B["L0_TR"] and w & B["L0_WR"]:
            # transposed write (GEMM_TILE OS tr=): one word into one row over the next
            # `rows` edges. `rows` consecutive words fill every row with `rows` entries, so
            # one word counts as one L0 entry per row on average; the busy time is covered
            # because fill_tr spaces the words 9 cycles apart and executes after the last
            # one's busy cycles (core_prog_tb +static checks the quiet points)
            self.l0_cnt += 1
            w &= ~B["L0_WR"]
        # mode_ctrl at edge t (corelet busy, interfaces.md 13.4)
        req = (w >> self.mode_bit) & 1
        new_mode = self.mode
        if req != self.mode:
            quiet = (not self.l0_cnt and not self.if_cnt and
                     (self.last_tok is None or t - 1 >= self.last_tok + self.flight) and
                     (self.l0_rd is None or t - 1 >= self.l0_rd + self.rows) and
                     (self.if_rd is None or t - 1 >= self.if_rd + self.cols))
            idle = quiet and self._ofifo_empty(t) and not self.os_open and not self.acc_prev
            if idle and not tok and not w & B["ACC"]:
                new_mode = req
        if tok:
            self.last_tok = t
        if w & B["EXECUTE"] and self.mode == 0:
            self.vec.append((t + self.rows + 1, t + self.rows + self.cols))
        if w & B["OS_DRAIN"] and self.mode == 1:
            self.vec.append((t, t))
        if w & B["EXECUTE"] and self.mode == 1:
            self.os_open, self.drains = True, 0
        elif w & B["OS_DRAIN"] and self.os_open:
            self.drains += 1
            if self.drains >= self.rows:
                self.os_open = False
        if w & B["L0_WR"]:
            self.l0_cnt += 1
        if w & B["L0_RD"]:
            if self.l0_cnt == 0:
                raise ValueError("static schedule: l0_rd at cycle %d with L0 empty" % t)
            self.l0_cnt -= 1
            self.l0_rd = t
        if w & B["IFIFO_WR"]:
            self.if_cnt += 1
        if w & B["IFIFO_RD"]:
            if self.if_cnt == 0:
                raise ValueError("static schedule: ififo_rd at cycle %d with the IFIFO empty" % t)
            self.if_cnt -= 1
            self.if_rd = t
        if w & B["OFIFO_RD"]:
            self.n_rd += 1
            self.pops.append(t + 1)
            self.last_ofifo_rd = t
            # vectors popped and captured long ago no longer matter to _ofifo_empty
            if len(self.pops) > 256:
                drop = len(self.pops) - 128
                self.pops, self.vec, self.n_rd = self.pops[drop:], self.vec[drop:], self.n_rd - drop
        self.acc_prev = bool(w & B["ACC"])
        self.mode = new_mode


def parse_cmds(path):
    """The command file as a list of (op, args, kv, line number), up to END."""
    cmds = []
    for n, raw in enumerate(open(path), 1):
        text = raw.split("#", 1)[0].strip()
        if not text:
            continue
        toks = text.split()
        op = toks[0].upper()
        if op == "END":
            break
        args = [t for t in toks[1:] if "=" not in t]
        kv = dict(t.split("=", 1) for t in toks[1:] if "=" in t)
        cmds.append((op, args, kv, n))
    return cmds


def write_tight(asm, cmds, out, rows, cols, psum_bw, rearm=False):
    """--static with the tight placement (tools/static_sched.py). Returns (lines, Placer)."""
    import static_sched
    fresh = Asm(asm.b, rows, cols, psum_bw)
    p = static_sched.place(fresh, cmds, rearm)
    lines, expects, stats = p.program()
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "program.txt"), "w", newline="\n") as fh:
        fh.write("#! name %s\n#! macs %d\n#! static\n" % (asm.name, asm.macs))
        if rearm:
            fh.write("#! rearm\n")
        fh.write("# generated by tools/assemble_prog.py --static (tight placement, tools/static_sched.py); "
                 "flags inst d_xmem (hex). No WAIT bits: one line per cycle\n")
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(out, "expect.txt"), "w", newline="\n") as fh:
        for e in expects:
            fh.write(e + "\n")
    if len(expects) != len(asm.expect):
        raise ValueError("tight placement wrote %d expected values, the commands have %d"
                         % (len(expects), len(asm.expect)))
    return stats["lines"], p


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bubbles", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--psum-bw", type=int, default=16)
    ap.add_argument("--static", action="store_true",
                    help="static schedule: no WAIT bits, cycles = lines (+2 player tail idles)")
    ap.add_argument("--placement", choices=("tight", "seq"), default="tight",
                    help="with --static: tight (default; tools/static_sched.py places every operation "
                         "at the earliest cycle the RTL allows, commands overlap) or seq (each command "
                         "after the previous one, the waits as exact idle words: the schedule before "
                         "the tight placement, equal in cycles to the WAIT-bit program)")
    ap.add_argument("--rearm", action="store_true",
                    help="with --static: for a core built with weight_rearm = 1 (rtl/array/mac_tile.v), "
                         "drop each mid-program RESET that only reloads weights; the program starts "
                         "with '#! rearm' and core_prog_tb refuses it on a default core")
    ap.add_argument("--slack", action="append", default=[], metavar="NAME=N",
                    help="test only (make limits): move one tight-placement limit by N cycles, "
                         "see tools/static_sched.py SLACK")
    a = ap.parse_args()

    asm = Asm(load_defs(), a.rows, a.cols, a.psum_bw)
    cmds = parse_cmds(a.cmd)
    if a.slack:
        import static_sched
        for item in a.slack:
            name, n = item.split("=")
            if name not in ("ofrd", "fill", "reset", "drain", "after_drain", "sfu_reset", "os_reapply", "sign_exec", "param_hold"):
                sys.exit("--slack: unknown limit %s" % name)
            static_sched.SLACK[name] = int(n)
    for op, args, kv, n in cmds:
        try:
            asm.cmd(op, args, kv)
        except (ValueError, KeyError, IndexError) as e:
            sys.exit("%s:%d: %s: %s" % (a.cmd, n, op, e))
    if a.rearm and not (a.static and a.placement == "tight"):
        sys.exit("--rearm needs --static with the tight placement")
    if a.static and a.placement == "tight":
        import static_sched
        why = static_sched.tight_capable(cmds, a.bubbles)
        if why is not None and a.rearm:
            sys.exit("%s: --rearm: %s" % (a.cmd, why))
        if why is None:
            try:
                total, p = write_tight(asm, cmds, a.out, a.rows, a.cols, a.psum_bw, a.rearm)
            except ValueError as e:
                sys.exit("%s: %s" % (a.cmd, e))
            s = p.stats
            print("%s: %d cycles of program (static, tight placement%s: %d idle words, %d resets, "
                  "%d SFU windows), %d expected values -> %s" % (
                      asm.name, total, ", weight re-arm: %d resets dropped" % s["resets_dropped"] if a.rearm else "",
                      s["idle_words"], s["resets"], s["sfu_windows"], len(asm.expect), a.out))
            return 0
        print("%s: sequential placement kept: %s" % (asm.name, why))
    try:
        total, inserted = asm.write(a.out, a.bubbles, a.seed, static=a.static)
    except ValueError as e:
        sys.exit("%s: %s" % (a.cmd, e))
    if a.static:
        s = asm.static_stats
        print("%s: %d cycles of program (%d bubbles; static: %d idle words for %d waits), "
              "%d expected values -> %s" % (asm.name, total, inserted, s["idle_words"], s["waits"],
                                            len(asm.expect), a.out))
    else:
        print("%s: %d cycles of program (%d bubbles), %d expected values -> %s" %
              (asm.name, total, inserted, len(asm.expect), a.out))


if __name__ == "__main__":
    sys.exit(main())
