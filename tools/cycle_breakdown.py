#!/usr/bin/env python3
"""WS vs OS cycle breakdown of regression programs, measured on the RTL (TODO T14).

    cycle_breakdown.py [--stubs none] [--search DIR ...] [test ...]       (run from anywhere)

For each command file (default: the WS/OS pairs below), this:
  1. drops the verification-only commands (PSUM_CHECK, XMEM_CHECK, EXPECT_MODE_ERR),
  2. assembles the rest with tools/assemble_prog.py and attributes every program line
     to the command that emitted it,
  3. plays it with tb/core_prog_tb.v through `make prog` (real RTL unless --stubs) and
     reads the measured cycles, wait cycles and useful MACs from the player's report,
  4. prints a markdown table.

Wait cycles are real latency: they are the cycles the test-only WAIT bits idle until the
array or the OFIFO is ready. A compiler's static schedule pays the same cycles as idle
words. The one check line left (CHECK_PMEM after each SFU write-back) is reported as
"check" and left out of "cycles"; nothing waits after it, so the subtraction is exact.
"tail" is the player's 2 trailing idle cycles (core_prog_tb.v report).
Utilisation = useful MACs / (64 x cycles).

Pairs (8->8 = the squeezed features[27], 16->16 = the same layer at 16 channels in 2 x 2
channel tiles, alpha 3):
  ws/os_squeezed            8->8, course flow, random codes, psum_bw 16
  ws/os_tiled               16->16, course flow, random codes, psum_bw 24
  ws/os_tiled_export        16->16, course flow, exported model (regress_gen.py, vectors_c16), 16
  cc_m1_ws/os               8->8, compiled (compile_model.py --m1), psum_bw 16
  cc_c16_ws/os, cc_c16_rq_ws/os
                            16->16, compiled (compile_model.py --c16 [--requant]), psum_bw 16;
                            the auto programs are the os ones after the header line
A program whose file is missing (the C16 ones before the export exists) is skipped with a
note.

--static plays the static programs instead (assemble_prog.py --static, the tight placement
of tools/static_sched.py, +static): commands overlap there, so the program is not split by
phase; the table gives the total cycles, which equal program lines + 2. --search DIR looks a missing file up by its base name in DIR, e.g. a directory with
compile_model.py --c16's DIR/c16_<mode>/c16.cmd copied to c16_<mode>.cmd.
"""
import argparse
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HW = os.path.join(ROOT, "hardware")
sys.path.insert(0, HERE)
import assemble_prog as ap  # noqa: E402

PAIRS = [("ws_squeezed", "regress/ws_squeezed.cmd", 16),
         ("os_squeezed", "regress/os_squeezed.cmd", 16),
         ("ws_tiled", "regress/ws_tiled.cmd", 24),
         ("os_tiled", "regress/os_tiled.cmd", 24),
         ("ws_tiled_export", "regress/ws_tiled_export.cmd", 16),
         ("os_tiled_export", "regress/os_tiled_export.cmd", 16),
         ("cc_m1_ws", "compiled/examples/m1_ws.cmd", 16),
         ("cc_m1_os", "compiled/examples/m1_os.cmd", 16),
         ("cc_c16_ws", "compiled/examples/c16_ws.cmd", 16),
         ("cc_c16_os", "compiled/examples/c16_os.cmd", 16),
         ("cc_c16_rq_ws", "compiled/examples/c16_rq_ws.cmd", 16),
         ("cc_c16_rq_os", "compiled/examples/c16_rq_os.cmd", 16)]
CHECK_ONLY = {"PSUM_CHECK", "XMEM_CHECK", "EXPECT_MODE_ERR"}
PHASE = {"LOAD": "load", "FILL": "load", "PRELOAD_W": "w_preload", "GEMM_TILE": "compute",
         "DRAIN_OS": "drain", "STORE_PSUM": "psum_store", "SFU": "sfu", "STORE": "sfu", "XSRC_WRITE": "sfu",
         "PARAMS": "sfu", "REQUANT": "sfu", "POOL": "sfu",
         "RESET": "control", "CONFIG": "control", "IDLE": "control", "CLEAR_OS_ACC": "control",
         "NAME": "control"}
COLS = ["load", "w_preload", "compute", "drain", "psum_store", "sfu", "control"]
CHECK_BITS = (1 << ap.F["CHECK_PMEM"]) | (1 << ap.F["CHECK_XMEM"]) | (1 << ap.F["CHECK_MODE_ERR"])


def parse(path):
    for raw in open(path):
        text = raw.split("#", 1)[0].strip()
        if not text:
            continue
        toks = text.split()
        op = toks[0].upper()
        if op == "END":
            return
        yield op, [t for t in toks[1:] if "=" not in t], dict(t.split("=", 1) for t in toks[1:] if "=" in t)


def assemble(cmd_path, psum_bw, out):
    asm = ap.Asm(ap.load_defs(), 8, 8, psum_bw)
    phases = dict.fromkeys(COLS + ["check"], 0)
    for op, args, kv in parse(cmd_path):
        if op in CHECK_ONLY:
            continue
        before = len(asm.lines)
        asm.cmd(op, args, kv)
        for f, _w, _d, _g in asm.lines[before:]:
            phases["check" if f & CHECK_BITS else PHASE[op]] += 1
    total, _ = asm.write(out, 0.0, 1)
    assert total == sum(phases.values())
    return asm.name, phases


def assemble_static(cmd_path, psum_bw, out):
    """The program without its verification-only commands, assembled with --static."""
    os.makedirs(out, exist_ok=True)
    stripped = os.path.join(out, "stripped.cmd")
    with open(stripped, "w") as fh:
        for raw in open(cmd_path):
            text = raw.split("#", 1)[0].strip()
            if text and text.split()[0].upper() in CHECK_ONLY:
                continue
            fh.write(raw)
    r = subprocess.run([sys.executable, os.path.join(HERE, "assemble_prog.py"), stripped, "--out", out,
                        "--psum-bw", str(psum_bw), "--static"], capture_output=True, text=True)
    if r.returncode:
        sys.exit("%s: assembler failed:\n%s%s" % (cmd_path, r.stdout, r.stderr))
    asm = ap.Asm(ap.load_defs(), 8, 8, psum_bw)
    for op, args, kv in parse(stripped):
        asm.cmd(op, args, kv)
    return asm.name


def run(out, stubs, psum_bw, plus=""):
    log = subprocess.run(["make", "-s", "prog", "DIR=" + out, "STUBS=" + stubs,
                          "BUILD=" + os.path.join(out, "bin"), "DEFS=-DPSUM_BW=%d" % psum_bw,
                          "PLUSARGS=" + plus],
                         cwd=HW, capture_output=True, text=True).stdout
    if "TB_PASS core_prog_tb" not in log:
        sys.exit("%s: the player did not pass:\n%s" % (out, log[-2000:]))
    m = re.search(r"^cycles (\d+) \(wait cycles (\d+)\)", log, re.M)
    macs = re.search(r"^useful MACs (\d+)", log, re.M)
    return int(m.group(1)), int(m.group(2)), int(macs.group(1))


def find(cmd, search):
    """hardware/<cmd>, else <dir>/<base name> for the first --search dir that has it."""
    for path in [os.path.join(HW, cmd)] + [os.path.join(d, os.path.basename(cmd)) for d in search]:
        if os.path.isfile(path):
            return path
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("tests", nargs="*", help="names from the default list (all if none)")
    p.add_argument("--stubs", default="none")
    p.add_argument("--build", default=os.path.join(HW, "build", "cycle_breakdown"))
    p.add_argument("--search", action="append", default=[],
                   help="directory to look a missing command file up in by base name (repeatable)")
    p.add_argument("--static", action="store_true",
                   help="the static programs (tight placement), total cycles only")
    a = p.parse_args()
    if a.static:
        print("| test | program | **cycles** | useful MACs | util. |")
        print("|---|---|---|---|---|")
        for name, cmd, bw in PAIRS:
            if a.tests and name not in a.tests:
                continue
            path = find(cmd, a.search)
            if path is None:
                print("skipped %s: %s not found" % (name, cmd), file=sys.stderr)
                continue
            out = os.path.join(a.build, "static", name)
            prog = assemble_static(path, bw, out)
            cycles, waits, macs = run(out, a.stubs, bw, "+static")
            assert waits == 0
            print("| %s | `%s` | **%d** | %d | %.1f%% |" % (name, prog, cycles, macs, 100.0 * macs / (64 * cycles)))
        print("\nSTUBS=%s, static schedule (tight placement), played with +static; cycles = lines + 2; "
              "verification-only commands removed." % a.stubs)
        return 0
    rows = []
    for name, cmd, bw in PAIRS:
        if a.tests and name not in a.tests:
            continue
        path = find(cmd, a.search)
        if path is None:
            print("skipped %s: %s not found" % (name, cmd), file=sys.stderr)
            continue
        out = os.path.join(a.build, name)
        os.makedirs(out, exist_ok=True)
        prog, ph = assemble(path, bw, out)
        cycles, waits, macs = run(out, a.stubs, bw)
        tail = cycles - waits - sum(ph.values())
        rows.append((name, prog, ph, waits, tail, cycles - ph["check"], macs))
    head = ["test", "program"] + COLS + ["waits", "tail", "**cycles**", "useful MACs", "util."]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for name, prog, ph, waits, tail, cycles, macs in rows:
        cells = [name, "`%s`" % prog] + [str(ph[c]) for c in COLS] + [
            str(waits), str(tail), "**%d**" % cycles, str(macs), "%.1f%%" % (100.0 * macs / (64 * cycles))]
        print("| " + " | ".join(cells) + " |")
    print("\nSTUBS=%s. Columns are program lines by phase plus measured wait cycles; "
          "cycles = their sum, without the %s verification lines." %
          (a.stubs, "/".join(str(r[2]["check"]) for r in rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
