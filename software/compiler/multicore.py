"""N cores, one shared control stream: split a layer by output-channel tile (docs/multicore.md).

New file next to the single-core backend; backend.py is not changed. The single-core compiler
emits each core's program; this module only slices the layer and merges the programs.

    layer (one-op graph, Co output channels = T tiles of 8)
      -> pad Co to 8 * N * ceil(T / N) with zero channels (w = 0, M = B = 0, S = 0)
      -> core i takes the contiguous tiles [i*q, (i+1)*q), q = ceil(T / N): a one-op sub-graph
         with the same input map, Co' = 8q channels, its own reference
      -> backend.compile_graph on each sub-graph (same options), tools/assemble_prog.py --static
      -> merge: every core's control words and flags must be identical line for line (the
         schedule depends on the shape only); the N data words of a line go side by side
      -> hardware/tb/ncore_prog_tb.v on rtl/system/ncore_top.v (make nprog NCORE=N), +static
      -> each core's captures (its x_src writes and sfp_out checks, captures.txt of the player)
         are decoded into its output channels with the host-spill runtime's trace
         (pcie/python/welsi/trace.py: which tensor element every captured word is), the N slices
         are concatenated (pad channels dropped) and compared bit for bit with the 1-core run of
         the unsliced layer (played on the same player with N = 1) and with the integer reference.

A core whose tiles are all padding runs the same schedule on zero weights; its outputs are dropped.
Cycles: the merged program's line count + 2 (static schedule), which must equal the compiler's
estimate of each sub-program.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import backend, reference
from .ir import Conv, Graph, HwConfig, Linear, Requant, Tensor

ROOT = Path(__file__).resolve().parents[2]
HW_DIR = ROOT / "hardware"
ASM = ROOT / "tools" / "assemble_prog.py"

F_RESET, F_CHECK_SFP, F_WAIT_QUIET, F_WAIT_OFIFO = 0, 1, 2, 3
F_CHECK_MODE_ERR, F_CHECK_PMEM, F_CHECK_XMEM, F_CHECK_XSRC = 4, 5, 6, 7
VALUE_FLAGS = (F_CHECK_SFP, F_CHECK_MODE_ERR, F_CHECK_PMEM, F_CHECK_XMEM)   # flags that read expect.txt


# ----------------------------------------------------------------------------- layer slicing
def one_op_graph(op, x: np.ndarray, name: str, signed: bool = False) -> Graph:
    """A one-op graph of `op` (Conv or Linear) on the input codes x [Ci, H, W]."""
    inp = Tensor("input", tuple(int(v) for v in x.shape), signed=signed)
    if isinstance(op, Linear):
        op = Linear(op.name, "input", op.name, op.w, scale=op.scale, bias=op.bias, requant=op.requant)
        out = Tensor(op.name, (int(op.w.shape[0]), 1, 1))
        return Graph(name, inp, [op], {"input": inp, op.name: out})
    op = Conv(op.name, "input", op.name, op.w, stride=op.stride, padding=op.padding, requant=op.requant,
              pool=op.pool, relu=op.relu)
    ho = (x.shape[1] + 2 * op.padding - op.w.shape[2]) // op.stride + 1
    wo = (x.shape[2] + 2 * op.padding - op.w.shape[3]) // op.stride + 1
    if op.pool is not None:
        ho, wo = ho // op.pool.stride, wo // op.pool.stride
    out = Tensor(op.name, (int(op.w.shape[0]), ho, wo))
    return Graph(name, inp, [op], {"input": inp, op.name: out})


def tiles_per_core(co: int, ncore: int) -> int:
    return math.ceil(math.ceil(co / 8) / ncore)


def slice_op(op, ncore: int, core: int):
    """Core `core`'s sub-op: output channels [lo, lo + 8q) of the layer padded with zero channels
    (w = 0; requantized layers also M = B = S = 0). Returns (sub-op, lo, real channels in it).
    A Linear keeps raw sums (checked on sfp_out); its host scale and bias stay with the full op."""
    co = op.w.shape[0]
    q = tiles_per_core(co, ncore)
    cpad = 8 * q * ncore
    w = np.zeros((cpad,) + op.w.shape[1:], dtype=np.int64)
    w[:co] = op.w
    lo, hi = 8 * q * core, 8 * q * (core + 1)
    real = max(0, min(co, hi) - lo)
    if isinstance(op, Linear):
        return Linear(op.name, op.inp, op.out, w[lo:hi], scale=None, bias=None, requant=None), lo, real
    if op.requant is None:
        raise ValueError("%s: N-core split of a Conv needs a requantized layer" % op.name)
    M = np.zeros(cpad, dtype=np.int64); M[:co] = op.requant.M
    B = np.zeros(cpad, dtype=np.int64); B[:co] = op.requant.B
    S = np.zeros(cpad // 8, dtype=np.int64); S[:len(op.requant.S)] = op.requant.S
    sub = Conv(op.name, op.inp, op.out, w[lo:hi], stride=op.stride, padding=op.padding,
               requant=Requant(M=M[lo:hi], B=B[lo:hi], S=S[lo // 8:hi // 8]), pool=op.pool, relu=op.relu)
    return sub, lo, real


# ----------------------------------------------------------------------------- compile + assemble
# Per-core slices: also try the spilled plan and keep the cheaper (compile_one). Off = the backend's
# own choice only (the numbers before 2026-12-02 in docs/multicore.md).
PLAN_CHOICE = True


@contextlib.contextmanager
def _spill_only():
    """While active, the backend's resident trials find nothing, so it takes its spill path."""
    ws, os_ = backend._ws_trial, backend._os_trial
    def os_trial(*a, **kw):
        return os_(*a, **kw) if kw.get("spill") else None
    backend._ws_trial = lambda *a, **kw: None
    backend._os_trial = os_trial
    try:
        yield
    finally:
        backend._ws_trial, backend._os_trial = ws, os_


def _welsi_trace():
    """pcie/python/welsi/trace.py: tags every value the backend emits with its tensor element, so
    each captured x_src word and each sfp_out check maps back to the layer's output map (the
    host-spill runtime's own decoder; the backend is unchanged)."""
    pp = str(ROOT / "pcie" / "python")
    if pp not in sys.path:
        sys.path.insert(0, pp)
    from welsi import trace
    return trace


def compile_one(g: Graph, x: np.ndarray, hw: HwConfig, mode: str, out_dir: Path, check: str = "final") -> dict:
    """Compile a one-op graph (traced), assemble it --static into out_dir. 'outmap' lists, in program
    order, the captures that carry the op's output: ('x', flat element ids) for x_src writes,
    ('s', flat element ids) for sfp_out checks (raw sums); element id -1 = a pad lane."""
    tr = _welsi_trace()
    ref = reference.run(g, x, psum_bw=hw.psum_bw)
    t = tr.Trace()
    with tr.traced(g, t):
        prog = backend.compile_graph(g, x, ref, hw, check=check, mode=mode)
    plan = "resident"
    if PLAN_CHOICE and getattr(backend, "HOST_SPILL", False):
        # The backend spills only when no resident plan fits; for a narrow per-core slice the
        # resident plan it then takes can be slower than the spilled one (docs/multicore.md). Compile
        # the spilled variant too and keep the one with fewer cycles (both exact static estimates).
        t2 = tr.Trace()
        with tr.traced(g, t2), _spill_only():
            try:
                prog2 = backend.compile_graph(g, x, ref, hw, check=check, mode=mode)
            except ValueError:
                prog2 = None
        if prog2 is not None and prog2.stats["est_cycles"] < prog.stats["est_cycles"]:
            prog, t, plan = prog2, t2, "spilled"
    commands, slots = tr.resolve(prog.commands, t)
    prog.commands = commands
    op = g.ops[-1]
    # the output map's slots: the op's output, and without a pool also its pre-pool codes (the
    # same elements: a REQUANT window writes codes tagged as pre-pool)
    keys = {op.out} | ({op.name + ":prepool"} if getattr(op, "pool", None) is None else set())
    out_slots = [sl for sl in t.tensors if sl.key in keys]
    def ids(entry):
        res = []
        for tg in t.entries[entry][1]:
            e = -1
            for sl in out_slots:
                if sl.offset <= tg < sl.offset + sl.size:
                    e = tg - sl.offset
            res.append(e)
        return res
    outmap, n_x, n_s = [], 0, 0
    for sl in slots:                          # program order (command index, then token)
        line = commands[sl.command]
        if sl.what == "xsrc":
            n_x += 1
            if any(i >= 0 for i in ids(sl.entry)):
                outmap.append(("x", n_x - 1, ids(sl.entry)))
        elif sl.what == "expect" and line.startswith("SFU "):
            n_s += 1
            if any(i >= 0 for i in ids(sl.entry)):
                outmap.append(("s", n_s - 1, ids(sl.entry)))
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = out_dir / ("%s.cmd" % g.name)
    backend.write_cmd(prog, str(cmd))
    r = subprocess.run([sys.executable, str(ASM), str(cmd), "--out", str(out_dir), "--psum-bw", str(hw.psum_bw),
                        "--static"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("assemble_prog.py failed on %s:\n%s%s" % (cmd, r.stdout, r.stderr))
    ls = prog.stats["layers"][-1]
    co, ho, wo = g.tensor(op.out).shape
    return dict(dir=out_dir, ref=ref[op.out], est_cycles=prog.stats["est_cycles"], modes=prog.stats["modes"],
                plan=plan, out_base=ls.get("out_base"), out_shape=(co, ho, wo), stats=prog.stats, outmap=outmap,
                psum_bw=hw.psum_bw, n_xsrc=n_x, n_sfp=n_s)


def read_captures(run_dir: Path, ncore: int) -> list[dict]:
    """captures.txt of either player: per core the x_src words and the sfp_out values, in order."""
    caps = [dict(x=[], s=[]) for _ in range(ncore)]
    for l in (Path(run_dir) / "captures.txt").read_text().split("\n"):
        if l:
            c, k, v = l.split()
            caps[int(c)][k].append(int(v, 16) if "x" not in v.lower() else -1)
    return caps


def outmap_decode(c: dict, cap: dict) -> np.ndarray:
    """One core's output map [Co', H, W] from its captures (-1 where nothing was captured)."""
    co, ho, wo = c["out_shape"]
    out = np.full(co * ho * wo, -1, dtype=np.int64)
    bits = 4
    for kind, k, ids in c["outmap"]:
        if kind == "x":
            word, bits = cap["x"][k], 4
        else:
            word, bits = cap["s"][k], c["psum_bw"]
        for lane, e in enumerate(ids):
            if e >= 0:
                v = -1 if word < 0 else (word >> (bits * lane)) & ((1 << bits) - 1)
                if kind == "s" and v >= 0 and v >> (bits - 1):
                    v -= 1 << bits                    # raw sums are signed
                out[e] = v
    return out.reshape(co, ho, wo)


def sfu_param_check(prog_dir: Path) -> dict:
    """tools/check_sfu_params.py (the SFU constants' 2-cycle rule behind the multicycle exception of
    the fitted clocks, interfaces.md 7) on one core's program. Every core of an N-core program has
    the same control words (merge() checks it), so core 0's program stands for all of them."""
    tools = str(ROOT / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    try:
        import check_sfu_params
    except ImportError:                       # a tree without the checker (before PR #36)
        return dict(sfu_params_ok=None)
    r = check_sfu_params.check_file(str(Path(prog_dir) / "program.txt"))
    return dict(sfu_params_ok=bool(r.ok), sfu_params_consumptions=r.consumptions, sfu_params_min_gap=r.min_gap,
                sfu_params_violation=r.violation, sfu_params_error=r.error)


def read_program(d: Path) -> tuple[list[str], list[list[str]]]:
    lines = (d / "program.txt").read_text().splitlines()
    exp = [l.split() for l in (d / "expect.txt").read_text().splitlines() if l.strip()]
    return lines, exp


def merge(dirs: list[Path], out: Path) -> dict:
    """Merge N single-core programs with one control stream into ncore_prog_tb's format."""
    progs = [read_program(d) for d in dirs]
    n = len(dirs)
    plines = [p[0] for p in progs]
    if len({len(p) for p in plines}) != 1:
        raise ValueError("programs differ in length: %s" % [len(p) for p in plines])
    expv = [[tok for row in p[1] for tok in row] for p in progs]
    if len({len(e) for e in expv}) != 1:
        raise ValueError("expect files differ in length: %s" % [len(e) for e in expv])
    out.mkdir(parents=True, exist_ok=True)
    merged, exp_lines, ei = [], [], 0
    macs, words, bus_lines = 0, 0, 0
    for k, row in enumerate(zip(*plines)):
        l0 = row[0]
        if l0.startswith("#"):
            m = re.match(r"#! macs (\d+)", l0)
            if m:
                macs += sum(int(re.match(r"#! macs (\d+)", r).group(1)) for r in row)
                merged.append("#! macs %d" % sum(int(re.match(r"#! macs (\d+)", r).group(1)) for r in row))
                continue
            if any(r != l0 for r in row) and not l0.startswith("#! name"):
                raise ValueError("line %d: directives differ across cores: %s" % (k + 1, row))
            merged.append(l0)
            continue
        f = [r.split() for r in row]
        if any(len(t) != 3 for t in f):
            raise ValueError("line %d: not '<flags> <inst> <data>'" % (k + 1))
        if any(t[0] != f[0][0] or t[1] != f[0][1] for t in f):
            raise ValueError("line %d: control differs across cores (flags/inst %s)"
                             % (k + 1, sorted({(t[0], t[1]) for t in f})))
        flags = int(f[0][0], 16)
        if flags & ((1 << F_WAIT_QUIET) | (1 << F_WAIT_OFIFO)):
            raise ValueError("line %d: WAIT bit (static programs only)" % (k + 1))
        data = "".join(t[2].rjust(8, "0") for t in reversed(f))        # core N-1 first
        merged.append("%s %s %s" % (f[0][0], f[0][1], data))
        words += 1
        for b in VALUE_FLAGS:
            if flags >> b & 1:
                exp_lines.append(" ".join(e[ei] for e in expv))
                ei += 1
    if ei != len(expv[0]):
        raise ValueError("expect values left over: used %d of %d" % (ei, len(expv[0])))
    (out / "program.txt").write_text("\n".join(merged) + "\n")
    (out / "expect.txt").write_text("\n".join(exp_lines) + ("\n" if exp_lines else ""))
    return dict(lines=words, macs=macs, ncore=n)


# ----------------------------------------------------------------------------- play + decode
# Which simulator plays N-core programs: "icarus" (tb/ncore_prog_tb.v, make nprog), "fast" (Verilator,
# tb/ncore_vplay.cpp, make nprog-fast) or "both" (Icarus then Verilator; cycles, checks and every
# xmem word Icarus wrote must agree, else the run fails). The Verilator builds are kept in VBUILD
# (one per N, psum_bw and FIFO option) so later layers reuse them.
SIMULATOR = "icarus"
VBUILD = HW_DIR / "build"


def _parse(log: str) -> dict:
    res = dict(passed="TB_PASS ncore_prog_tb" in log)
    m = re.search(r"^cycles (\d+)\s+checks (\d+)\s+mismatches (\d+)", log, re.M)
    if m:
        res.update(cycles=int(m.group(1)), checks=int(m.group(2)), mismatches=int(m.group(3)))
    m = re.search(r"^program lines (\d+)", log, re.M)
    res["lines"] = int(m.group(1)) if m else None
    m = re.search(r"^counters: bus_wr (\d+)\s+xsrc_wr (\d+)\s+param_wr (\d+)", log, re.M)
    if m:
        res.update(bus_wr=int(m.group(1)), xsrc_wr=int(m.group(2)), param_wr=int(m.group(3)))
    m = re.search(r"^speed: (\d+) cycles/s", log, re.M)
    if m:
        res["cycles_per_s"] = int(m.group(1))
    res["errors"] = [l for l in log.splitlines() if re.match(r"\s*(MISMATCH|ERROR|FATAL|PHYS)", l)][:10]
    return res


def _play_one(run_dir: Path, ncore: int, psum_bw: int, build: Path, simulator: str) -> dict:
    t0 = time.time()
    if simulator == "fast":
        cmd = ["make", "-s", "nprog-fast", "DIR=%s" % run_dir, "NCORE=%d" % ncore, "NPSUM=%d" % psum_bw,
               "BUILD=%s" % VBUILD, "PLUSARGS=+static"]
    else:
        build.mkdir(parents=True, exist_ok=True)
        vvp = build / "vvp_nodump.sh"
        vvp.write_text('#!/bin/sh\nexec vvp "$@" -none\n')
        vvp.chmod(0o755)
        cmd = ["make", "-s", "nprog", "DIR=%s" % run_dir, "NCORE=%d" % ncore, "BUILD=%s" % build,
               "VVP=%s" % vvp, "DEFS=-DPSUM_BW=%d" % psum_bw, "PLUSARGS=+static"]
    r = subprocess.run(cmd, cwd=HW_DIR, capture_output=True, text=True)
    log = r.stdout + r.stderr
    (run_dir / ("run.log" if simulator != "fast" else "run_fast.log")).write_text(log)
    res = _parse(log)
    res.update(sim_seconds=round(time.time() - t0, 1), simulator=simulator)
    return res


def play(run_dir: Path, ncore: int, psum_bw: int, build: Path, simulator: str | None = None) -> dict:
    run_dir = Path(run_dir).resolve()
    simulator = simulator or SIMULATOR
    if simulator != "both":
        return _play_one(run_dir, ncore, psum_bw, build, simulator)
    a = _play_one(run_dir, ncore, psum_bw, build, "icarus")
    dumps = {i: read_xmem(run_dir / ("xmem_c%d.hex" % i)) for i in range(ncore)}
    b = _play_one(run_dir, ncore, psum_bw, build, "fast")
    same = all(a.get(k) == b.get(k) for k in ("passed", "cycles", "checks", "mismatches", "bus_wr", "xsrc_wr"))
    words = diff = 0
    for i in range(ncore):
        fast = read_xmem(run_dir / ("xmem_c%d.hex" % i))
        for x, y in zip(dumps[i], fast):
            if x >= 0:
                words += 1
                diff += x != y
    a.update(cross_check=bool(same and diff == 0), cross_words=words, cross_diff=diff,
             fast_seconds=b["sim_seconds"], fast_cycles_per_s=b.get("cycles_per_s"))
    a["passed"] = bool(a["passed"] and b["passed"] and a["cross_check"])
    if not a["cross_check"]:
        a["errors"] = a["errors"] + ["Icarus/Verilator differ: %s / %s, %d of %d xmem words" % (
            {k: a.get(k) for k in ("cycles", "checks")}, {k: b.get(k) for k in ("cycles", "checks")}, diff, words)]
    return a


def read_xmem(path: Path) -> list[int]:
    words = []
    for l in path.read_text().splitlines():
        l = l.split("//")[0].strip()
        if not l or l.startswith("@"):
            continue
        words.append(int(l, 16) if "x" not in l.lower() else -1)
    return words


def decode(words: list[int], base: int, shape: tuple[int, int, int]) -> np.ndarray:
    """The output map [Co, H, W] at `base` (pad 0, one word per pixel per 8-channel group)."""
    co, h, w = shape
    g = math.ceil(co / 8)
    out = np.zeros((8 * g, h, w), dtype=np.int64)
    for gi in range(g):
        for y in range(h):
            for xx in range(w):
                v = words[base + (gi * h + y) * w + xx]
                for r in range(8):
                    out[8 * gi + r, y, xx] = -1 if v < 0 else (v >> (4 * r)) & 0xF
    return out[:co]


def digest(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.int64).tobytes()).hexdigest()[:16]


# ----------------------------------------------------------------------------- one layer, 1 vs N
def run_layer(op: Conv, x: np.ndarray, name: str, ns: list[int], out: Path, psum_bw: int = 24,
              mode: str = "auto", signed: bool = False, sim: bool = True, log=print) -> dict:
    """1-core run of the whole layer and N-core runs for each N in ns. Returns a JSON-able report."""
    hw = HwConfig(psum_bw=psum_bw)
    out = Path(out)
    build = out / "bin"
    co = op.w.shape[0]
    tiles = math.ceil(co / 8)
    g1 = one_op_graph(op, x, name, signed)
    c1 = compile_one(g1, x, hw, mode, out / "n1" / "core0")
    rep = dict(layer=name, op=op.name, ci=int(op.w.shape[1]), co=int(co), k=int(op.w.shape[2]),
               in_shape=list(x.shape), out_shape=list(c1["out_shape"]), tiles=tiles, psum_bw=psum_bw,
               mode=mode, runs=[])
    ref_full = c1["ref"]
    t0 = time.time()
    merge([c1["dir"]], out / "n1")
    r1 = dict(ncore=1, est_cycles=c1["est_cycles"], modes=c1["modes"], tiles_per_core=tiles)
    if sim:
        r1.update(play(out / "n1", 1, psum_bw, build))
        r1.update(sfu_param_check(c1["dir"]))
        r1["passed"] = bool(r1.get("passed") and r1["sfu_params_ok"] is not False)
        got = outmap_decode(c1, read_captures(out / "n1", 1)[0])
        r1.update(out_equals_reference=bool(np.array_equal(got, ref_full)), digest=digest(got))
    rep["runs"].append(r1)
    log("%-14s N=1  %s" % (name, _line(r1)))
    for n in ns:
        if n == 1:
            continue
        rn = dict(ncore=n, tiles_per_core=tiles_per_core(co, n))
        subs = []
        for i in range(n):
            sub, lo, real = slice_op(op, n, i)
            gs = one_op_graph(sub, x, "%s_n%dc%d" % (name, n, i), signed)
            subs.append((compile_one(gs, x, hw, mode, out / ("n%d" % n) / ("core%d" % i)), lo, real))
        ests = {s[0]["est_cycles"] for s in subs}
        rn.update(est_cycles=max(ests), est_equal=len(ests) == 1, modes=subs[0][0]["modes"])
        try:
            mi = merge([s[0]["dir"] for s in subs], out / ("n%d" % n))
            rn["merged"] = True
        except ValueError as ex:
            rn.update(merged=False, merge_error=str(ex))
            rep["runs"].append(rn)
            log("%-14s N=%d  MERGE FAILED: %s" % (name, n, ex))
            continue
        if sim:
            rn.update(play(out / ("n%d" % n), n, psum_bw, build))
            rn.update(sfu_param_check(subs[0][0]["dir"]))
            rn["passed"] = bool(rn.get("passed") and rn["sfu_params_ok"] is not False)
            parts = []
            caps = read_captures(out / ("n%d" % n), n)
            for i, (c, lo, real) in enumerate(subs):
                parts.append(outmap_decode(c, caps[i])[:real])
            full = np.concatenate(parts, axis=0)
            rn.update(out_equals_reference=bool(np.array_equal(full, ref_full)), digest=digest(full),
                      bit_identical_to_1core=bool(r1.get("digest") == digest(full) and
                                                  np.array_equal(full, ref_full)))
            if rn.get("cycles") and r1.get("cycles"):
                rn["speedup"] = round(r1["cycles"] / rn["cycles"], 2)
        rep["runs"].append(rn)
        log("%-14s N=%d  %s" % (name, n, _line(rn)))
    rep["seconds"] = round(time.time() - t0, 1)
    shutil.rmtree(build, ignore_errors=True)
    return rep


def _line(r: dict) -> str:
    if "cycles" not in r:
        return "est %s cycles (not simulated)" % r.get("est_cycles")
    s = "%s cycles %d (est %d) checks %d mism %d bus_wr %d (%.1f%%)" % (
        "PASS" if r["passed"] else "FAIL", r["cycles"], r["est_cycles"], r["checks"], r["mismatches"],
        r.get("bus_wr", 0), 100.0 * r.get("bus_wr", 0) / max(1, r["cycles"]))
    if "speedup" in r:
        s += " speedup %.2fx" % r["speedup"]
    s += " digest %s %s" % (r.get("digest"), "== ref" if r.get("out_equals_reference") else "!= REF")
    if "bit_identical_to_1core" in r:
        s += " identical-to-1core %s" % r["bit_identical_to_1core"]
    if "sfu_params_ok" in r:
        s += " sfu-params %s" % {True: "ok", False: "VIOLATED", None: "n/a"}[r["sfu_params_ok"]]
    if "cross_check" in r:
        s += " icarus=verilator %s (%d xmem words, verilator %s cycles/s)" % (
            r["cross_check"], r["cross_words"], r.get("fast_cycles_per_s"))
    elif r.get("cycles_per_s"):
        s += " [verilator %d cycles/s]" % r["cycles_per_s"]
    if r.get("errors"):
        s += " errors: %s" % r["errors"][:3]
    return s


# ----------------------------------------------------------------------------- whole network on N cores
def run_network(g: Graph, codes: np.ndarray, n: int, out: Path, psum_bw: int = 24, mode: str = "auto",
                log=print, only: list[str] | None = None) -> dict:
    """The whole graph on N cores, one job per layer (docs/multicore.md "Whole network").

    Job k plays layer k's N-core program (each core: its slice of the output tiles; a layer with
    fewer tiles than cores leaves the other cores on zero weights). The program loads the layer's
    input map from the host, the same words to every core. The host builds that map from job k-1's
    captures: every core's x_src words (and for the last layer its sfp_out raw sums), decoded to
    tensor elements with welsi.trace and concatenated by output channel. So every layer computes on
    what the RTL produced, not on the reference; each layer's map is also compared with the
    integer reference of the whole graph. Cycles per image = the sum of the jobs' cycles (each job
    lines + 2); host time between jobs is not device time and is not counted."""
    hw = HwConfig(psum_bw=psum_bw)
    out = Path(out)
    ref = reference.run(g, codes, psum_bw=psum_bw)
    x = np.asarray(codes, dtype=np.int64)
    rep = dict(graph=g.name, ncore=n, psum_bw=psum_bw, mode=mode, layers=[], simulator=SIMULATOR)
    total = 0
    t_all = time.time()
    for li, op in enumerate(g.ops):
        if only and op.name not in only:
            break
        t0 = time.time()
        signed = g.tensor(op.inp).signed
        co = op.w.shape[0]
        lname = op.name.replace(".", "")
        d = out / lname
        subs = []
        for i in range(n):
            sub, lo, real = slice_op(op, n, i) if n > 1 else (op, 0, co)
            gs = one_op_graph(sub, x, "%s_%s_n%dc%d" % (g.name, lname, n, i), signed)
            subs.append((compile_one(gs, x, hw, mode, d / ("core%d" % i)), lo, real))
        t_comp = time.time() - t0
        ests = {s[0]["est_cycles"] for s in subs}
        merge([s[0]["dir"] for s in subs], d)
        r = play(d, n, psum_bw, d / "bin")
        r.update(sfu_param_check(subs[0][0]["dir"]))
        r["passed"] = bool(r.get("passed") and r["sfu_params_ok"] is not False)
        caps = read_captures(d, n)
        parts = [outmap_decode(c, caps[i])[:real] for i, (c, lo, real) in enumerate(subs)]
        got = np.concatenate(parts, axis=0)
        want = np.asarray(ref[op.out], dtype=np.int64).reshape(got.shape)
        lr = dict(layer=op.name, tiles=math.ceil(co / 8), tiles_per_core=tiles_per_core(co, n) if n > 1 else math.ceil(co / 8),
                  cycles=r.get("cycles"), est_cycles=max(ests), est_equal=len(ests) == 1, passed=r.get("passed"),
                  checks=r.get("checks"), mismatches=r.get("mismatches"), bus_wr=r.get("bus_wr"),
                  modes=subs[0][0]["modes"], plan=subs[0][0]["plan"], out_equals_reference=bool(np.array_equal(got, want)),
                  out_differ=int((got != want).sum()), missing=int((got < 0).sum()) if op.requant is not None else 0,
                  digest=digest(got), compile_s=round(t_comp, 1), sim_s=r.get("sim_seconds"),
                  cycles_per_s=r.get("cycles_per_s"), errors=r.get("errors"),
                  sfu_params_ok=r.get("sfu_params_ok"), sfu_params_min_gap=r.get("sfu_params_min_gap"))
        rep["layers"].append(lr)
        total += r.get("cycles") or 0
        log("%-12s N=%d %s cycles %s (est %s, %s %s) sfu-params %s checks %s mism %s out==ref %s (%d differ) compile %.0fs sim %ss" % (
            op.name, n, "PASS" if r.get("passed") else "FAIL", r.get("cycles"), max(ests), "/".join(lr["modes"]),
            lr["plan"], {True: "ok", False: "VIOLATED", None: "n/a"}[r.get("sfu_params_ok")], r.get("checks"),
            r.get("mismatches"), lr["out_equals_reference"], lr["out_differ"], t_comp, r.get("sim_seconds")))
        shutil.rmtree(d / "bin", ignore_errors=True)
        x = got                                   # the next layer computes on what the RTL produced
    rep["cycles"] = total
    rep["seconds"] = round(time.time() - t_all, 1)
    last = g.ops[-1]
    if not only and isinstance(last, Linear) and last.scale is not None:
        lg = reference.logits(g, {last.out: x})
        lref = reference.logits(g, ref)
        rep.update(logits=[float(v) for v in lg], logits_reference=[float(v) for v in lref],
                   logits_equal=bool(np.array_equal(lg, lref)), pred=int(np.argmax(lg)),
                   pred_reference=int(np.argmax(lref)))
    rep["passed"] = bool(all(l["passed"] and l["out_equals_reference"] for l in rep["layers"])
                         and rep.get("logits_equal", True))
    return rep
