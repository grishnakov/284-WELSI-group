"""tools/assemble_prog.py --static (static schedule, no WAIT bits): assembler-only checks, no RTL.

Most tests here cover the sequential placement (--placement seq, Asm.write(static=True)), which
equals the WAIT-bit program in cycles. The tight placement (the default of --static,
tools/static_sched.py) is checked at the end against it. The RTL proofs are `make
regress-static` (every regression program assembled with --static and played with
core_prog_tb +static, whose physical monitors fail a program that is too short) and `make
limits` (each tight-placement limit one cycle tighter must fail).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import assemble_prog as ap  # noqa: E402

HW = ROOT / "hardware"
WAIT_MASK = (1 << ap.F["WAIT_QUIET"]) | (1 << ap.F["WAIT_OFIFO"])

# Measured on the RTL (make regress, WAIT bits): cycles = static program lines + 2.
WAIT_CYCLES = {"ws_squeezed.cmd": 2299, "os_squeezed.cmd": 882, "mode_switch.cmd": 486,
               "ws_os_ws.cmd": 670, "os_tiled.cmd": 2836}


def assemble(cmd: Path, out: Path, static: bool, bubbles: float = 0.0, seed: int = 1):
    asm = ap.Asm(ap.load_defs(), 8, 8, 16)
    for raw in open(cmd):
        text = raw.split("#", 1)[0].strip()
        if not text:
            continue
        toks = text.split()
        if toks[0].upper() == "END":
            break
        asm.cmd(toks[0].upper(), [t for t in toks[1:] if "=" not in t],
                dict(t.split("=", 1) for t in toks[1:] if "=" in t))
    n, _ = asm.write(str(out), bubbles, seed, static=static)
    words = [l.split() for l in (out / "program.txt").read_text().splitlines() if not l.startswith("#")]
    return asm, n, words, (out / "program.txt").read_text().splitlines()


@pytest.mark.parametrize("name", sorted(WAIT_CYCLES))
def test_static_lines_equal_wait_cycles(name, tmp_path):
    _, n, words, text = assemble(HW / "regress" / name, tmp_path, static=True)
    assert n == len(words) == WAIT_CYCLES[name] - 2
    assert all(int(w[0], 16) & WAIT_MASK == 0 for w in words)
    assert "#! static" in text and "#! quiet" in text


@pytest.mark.parametrize("bubbles,seed", [(0.0, 1), (0.3, 17)])
def test_static_is_the_wait_program_plus_idle_words(bubbles, seed, tmp_path):
    """Dropping the inserted idle words and the directives gives back the WAIT program
    with its WAIT bits cleared (same bubbles too)."""
    cmd = HW / "regress" / "ws_squeezed.cmd"
    asm_w, _, wait_words, _ = assemble(cmd, tmp_path / "w", False, bubbles, seed)
    asm_s, _, static_words, _ = assemble(cmd, tmp_path / "s", True, bubbles, seed)
    assert (tmp_path / "w" / "expect.txt").read_text() == (tmp_path / "s" / "expect.txt").read_text()
    want = [("%02x" % (int(f, 16) & ~WAIT_MASK), i, d) for f, i, d in wait_words]
    got, k = [], 0
    for f, i, d in static_words:            # walk the static program, skipping inserted idles
        if k < len(want) and (f, i, d) == want[k]:
            got.append((f, i, d))
            k += 1
    assert got == want
    assert len(static_words) - len(wait_words) == asm_s.static_stats["idle_words"]


def test_short_burst_waits_for_the_ofifo(tmp_path):
    """A 4-pixel WS burst: the first ofifo_rd needs idle words (last column of the first
    vector reaches the OFIFO rows + cols edges after its execute)."""
    cmd = tmp_path / "short.cmd"
    cmd.write_text("NAME short\nRESET\nCONFIG mode=WS\nLOAD 0x000 1 2 3 4\nLOAD 0x400 1 2 3 4 5 6 7 8\n"
                   "PRELOAD_W 0x400 8\nGEMM_TILE WS act=0x000 n=4\nSTORE_PSUM 0x000 4\nEXPECT_MODE_ERR 0\n")
    asm, _, words, _ = assemble(cmd, tmp_path / "out", True)
    s = asm.static_stats
    assert s["ofifo_idle"] == 16 - 4 + 1 and s["quiet_idle"] == 16
    rd = [k for k, w in enumerate(words) if int(w[1], 16) >> ap.load_defs()["INST_OFIFO_RD"][1] & 1]
    assert [b - a for a, b in zip(rd, rd[1:])] == [2, 2, 2]


def test_wait_that_never_ends_is_an_error(tmp_path):
    asm = ap.Asm(ap.load_defs(), 8, 8, 16)
    asm.cmd("RESET", [], {})
    asm.cmd("CONFIG", [], {"mode": "WS"})
    asm.cmd("STORE_PSUM", ["0", "1"], {})            # nothing executed: no result to wait for
    with pytest.raises(ValueError, match="no result vector"):
        asm.write(str(tmp_path), 0.0, 1, static=True)


# ----------------------------------------------------------------------------- tight placement
import static_sched  # noqa: E402

PROGRAMS = sorted((HW / "regress").glob("*.cmd")) + sorted((HW / "compiled" / "examples").glob("*.cmd"))


@pytest.mark.parametrize("cmd", [p for p in PROGRAMS if "video_diff" not in p.name
                                 and "video_conventional" not in p.name], ids=lambda p: p.name)
def test_tight_placement_keeps_the_checks_and_is_never_longer(cmd, tmp_path):
    """The same expected values as the sequential schedule (a check word may move to an idle
    port cycle, so the order of expect.txt follows the play order), never more lines; programs
    that test the mode guard keep the sequential placement."""
    cmds = ap.parse_cmds(str(cmd))
    asm = ap.Asm(ap.load_defs(), 8, 8, 24)
    for op, args, kv, _n in cmds:
        asm.cmd(op, args, kv)
    seq_lines, _ = asm.write(str(tmp_path / "seq"), 0.0, 1, static=True)
    if static_sched.tight_capable(cmds) is not None:
        assert cmd.name == "mode_switch.cmd"
        return
    p = static_sched.place(ap.Asm(asm.b, 8, 8, 24), cmds)
    lines, expects, stats = p.program()
    words = [l for l in lines if not l.startswith("#")]
    assert len(words) == stats["lines"] <= seq_lines
    assert sorted(expects) == sorted(asm.expect)
    assert not any(int(w.split()[0], 16) & WAIT_MASK for w in words)


def test_tight_m1_counts():
    """The compiled M1 programs (RTL: cc_m1 646, cc_m1_os 564 cycles = lines + 2; 700 / 588 before
    the compiler's WS gather and shared im2col words, PR #28)."""
    for name, lines in (("m1_ws.cmd", 644), ("m1_os.cmd", 562)):
        cmds = ap.parse_cmds(str(HW / "compiled" / "examples" / name))
        p = static_sched.place(ap.Asm(ap.load_defs(), 8, 8, 16), cmds)
        assert p.program()[2]["lines"] == lines


# ----------------------------------------------------------------------------- weight re-arm
def test_rearm_drops_only_the_weight_resets(tmp_path):
    """--rearm (optional weight re-arm core): the mid-program RESETs before a PRELOAD_W go, the
    first RESET and every SFU window's reset stay, the expected values are unchanged, and the
    program is marked for the player (RTL: cc_m1 646 cycles default, 510 re-arm)."""
    cmds = ap.parse_cmds(str(HW / "compiled" / "examples" / "m1_ws.cmd"))
    n_reset = sum(1 for c in cmds if c[0] == "RESET")
    base = static_sched.place(ap.Asm(ap.load_defs(), 8, 8, 16), cmds)
    re = static_sched.place(ap.Asm(ap.load_defs(), 8, 8, 16), cmds, rearm=True)
    lines_b, exp_b, st_b = base.program()
    lines_r, exp_r, st_r = re.program()
    assert st_r["resets_dropped"] == n_reset - 1 == 8
    assert st_b["sfu_windows"] == st_r["sfu_windows"] == 16
    assert sorted(exp_r) == sorted(exp_b)
    assert (st_b["lines"], st_r["lines"]) == (644, 508)
    out = tmp_path / "r"
    import subprocess
    subprocess.run([sys.executable, str(ROOT / "tools" / "assemble_prog.py"), str(HW / "compiled" / "examples" / "m1_ws.cmd"),
                    "--out", str(out), "--psum-bw", "16", "--static", "--rearm"], check=True, capture_output=True)
    assert "#! rearm" in (out / "program.txt").read_text().splitlines()[:5]
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "assemble_prog.py"), str(HW / "compiled" / "examples" / "m1_ws.cmd"),
                        "--out", str(tmp_path / "w"), "--rearm"], capture_output=True, text=True)
    assert r.returncode != 0 and "--rearm needs --static" in r.stderr


def test_rearm_os_program_unchanged():
    """An OS program has no weight reloads: --rearm changes nothing."""
    cmds = ap.parse_cmds(str(HW / "compiled" / "examples" / "m1_os.cmd"))
    a = static_sched.place(ap.Asm(ap.load_defs(), 8, 8, 16), cmds).program()
    b = static_sched.place(ap.Asm(ap.load_defs(), 8, 8, 16), cmds, rearm=True).program()
    assert a[0] == b[0] and a[1] == b[1]
