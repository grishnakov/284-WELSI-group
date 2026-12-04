"""Cycle estimate of a command list, without the RTL. OWNER: backend (README.md, "OS and mode selection").

The commands are placed by the assembler's own static scheduler, run in-process: the tight
placement of tools/static_sched.py (assemble_prog.py --static, the default of run.py) or, with
placement="seq", the sequential one (class Timing, --static --placement seq). Either way the
estimate is the static program's line count by construction, so estimate + TAIL = RTL cycles.

With the tight placement commands overlap, so the cost of a layer depends on what comes
before it. estimate() of a layer's commands alone (from an idle core) is what the WS/OS
selector compares; program_estimate() of the whole program is the exact total, and its
`marks` give each layer's marginal cost in place (they sum exactly to the total).

Fallback (an assembler without Timing): a model calibrated on RTL runs before the static
schedule existed, exact on every WS and OS program of README.md "OS and mode selection":

    quiet      QUIET cycles after the last word with load / execute / os_drain
    OFIFO      a WS execute word's result vector is ready WS_OFIFO cycles after it,
               an os_drain word's vector OS_OFIFO cycles after it

The player's 2 trailing idle cycles (TAIL) are added once per program by the backend.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

QUIET = 17          # WAIT_QUIET ends this many cycles after the last load/execute/drain word
WS_OFIFO = 17       # a WS execute word's vector can be popped this many cycles later
OS_OFIFO = 2        # an os_drain word's vector can be popped this many cycles later
TAIL = 2            # core_prog_tb plays 2 idle cycles after the last program word


@lru_cache(maxsize=1)
def _asm_module():
    tools = str(ROOT / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import assemble_prog
    return assemble_prog


@lru_cache(maxsize=1)
def _bits():
    return _asm_module().load_defs()


def assemble_lines(commands: list[str], mode: int = 0, act_signed: int = 0, sfu_op: int = 0,
                   psum_bw: int = 24):
    """Run the assembler over `commands` from the given configuration; returns the Asm."""
    ap = _asm_module()
    a = ap.Asm(_bits(), 8, 8, psum_bw)
    a.cfg = {"mode": mode, "act_signed": act_signed, "sfu_op": sfu_op}
    for n, raw in enumerate(commands, 1):
        text = raw.split("#", 1)[0].strip()
        if not text:
            continue
        toks = text.split()
        op = toks[0].upper()
        if op == "END":
            break
        args = [t for t in toks[1:] if "=" not in t]
        kv = dict(t.split("=", 1) for t in toks[1:] if "=" in t)
        try:
            a.cmd(op, args, kv)
        except SystemExit as e:             # the assembler exits on a bad program
            raise ValueError("line %d %r: %s" % (n, raw, e)) from None
    return a


def _parsed(commands: list[str]) -> list[tuple]:
    out = []
    for n, raw in enumerate(commands, 1):
        text = raw.split("#", 1)[0].strip()
        if not text:
            continue
        toks = text.split()
        op = toks[0].upper()
        if op == "END":
            break
        out.append((op, [t for t in toks[1:] if "=" not in t],
                    dict(t.split("=", 1) for t in toks[1:] if "=" in t), n))
    return out


def _tight(commands, mode, act_signed, sfu_op, psum_bw, rearm=False):
    """The tight placement of `commands` (None if the assembler would keep the sequential one).
    A command list the placement rejects is run through the sequential assembler first, so an
    error it would report is the one raised."""
    ap = _asm_module()
    import static_sched
    cmds = _parsed(commands)
    if static_sched.tight_capable(cmds) is not None:
        return None, cmds
    a = ap.Asm(_bits(), 8, 8, psum_bw)
    a.cfg = {"mode": mode, "act_signed": act_signed, "sfu_op": sfu_op}
    try:
        p = static_sched.place(a, cmds, rearm)
    except static_sched.PlacementError as e:
        assemble_lines(commands, mode, act_signed, sfu_op, psum_bw)
        raise ValueError(str(e)) from None
    return p, cmds


def estimate(commands: list[str], mode: int = 0, act_signed: int = 0, sfu_op: int = 0,
             psum_bw: int = 24, placement: str = "tight", rearm: bool = False) -> dict:
    """{'lines': program words, 'wait': idle words, 'cycles': lines} of the static program
    (the TAIL is not included). The tight placement is counted without building the words
    (Placer.end, Placer.idle_words); the sequential one steps the assembled lines."""
    if placement == "tight":
        p, _ = _tight(commands, mode, act_signed, sfu_op, psum_bw, rearm)
        if p is not None:
            n = p.end()
            return {"lines": n, "wait": p.idle_words(), "cycles": n}
    elif placement != "seq":
        raise ValueError("placement must be tight or seq")
    a = assemble_lines(commands, mode, act_signed, sfu_op, psum_bw)     # validates the commands
    ap = _asm_module()
    if hasattr(ap, "Timing"):
        tm = ap.Timing(a.b, a.rows, a.cols)
        tm.mode = mode
        wait_mask = (1 << ap.F["WAIT_QUIET"]) | (1 << ap.F["WAIT_OFIFO"])
        wait = 0
        for flags, w, _d, _glued in a.lines:
            if flags & wait_mask:
                n = tm.idles_before(flags & (1 << ap.F["WAIT_QUIET"]), flags & (1 << ap.F["WAIT_OFIFO"]))
                keep = a.idle_of(w)
                for _ in range(n):
                    tm.step(0, keep)
                wait += n
                flags &= ~wait_mask
            tm.step(flags, w)
        return {"lines": len(a.lines), "wait": wait, "cycles": len(a.lines) + wait}
    return _estimate_calibrated(a, ap)


def program_estimate(commands: list[str], marks: list[int] | None = None, psum_bw: int = 24,
                     rearm: bool = False) -> dict:
    """The whole program from reset: {'cycles': static lines, 'marks': [lines placed after
    commands[:m] for each m in marks]} (tight placement; the sequential one if the program
    tests the mode guard)."""
    marks = marks or []
    p, cmds = _tight(commands, 0, 0, 0, psum_bw, rearm)
    if p is None:
        total = estimate(commands, psum_bw=psum_bw, placement="seq")["cycles"]
        return {"cycles": total, "marks": [estimate(commands[:m], psum_bw=psum_bw, placement="seq")["cycles"]
                                           for m in marks]}
    total = p.end()
    out = []
    for m in marks:
        k = sum(1 for c in cmds if c[3] <= m)       # commands within commands[:m]
        out.append(p.trace[k - 1] if k else 0)
    return {"cycles": total, "marks": out}


def _estimate_calibrated(a, ap) -> dict:
    b = a.b
    bit = lambda name: 1 << b[name][1]
    issue = bit("INST_LOAD") | bit("INST_EXECUTE") | bit("INST_OS_DRAIN")
    ex, drain, mode_bit = bit("INST_EXECUTE"), bit("INST_OS_DRAIN"), bit("INST_MODE")
    rd = bit("INST_OFIFO_RD")
    wq, wo = 1 << ap.F["WAIT_QUIET"], 1 << ap.F["WAIT_OFIFO"]
    t = 0                   # cycle at which the current line plays
    wait = 0
    quiet_at = 0
    ready = []              # ready times of OFIFO vectors not yet popped
    head = 0
    for flags, w, _d, _glued in a.lines:
        if flags & wq and quiet_at > t:
            wait += quiet_at - t
            t = quiet_at
        if flags & wo and head < len(ready) and ready[head] > t:
            wait += ready[head] - t
            t = ready[head]
        if w & issue:
            quiet_at = t + QUIET
            if w & ex and not w & mode_bit:
                ready.append(t + WS_OFIFO)
            if w & drain:
                ready.append(t + OS_OFIFO)
        if w & rd:
            head += 1
        t += 1
    return {"lines": len(a.lines), "wait": wait, "cycles": len(a.lines) + wait}
