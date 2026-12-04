"""tools/static_sched.py keeps the placed cycles in flat arrays (FAST, the default) instead of one
dict per cycle (the original storage, Placer(fast=False)). The placement is the same code; this
checks that the program text, expected values, idle words and per-command trace are identical on
every committed example and regression command file and on every backend case (all modes), and
that cycles.estimate counts the same cycles as the placed text."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "software"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import assemble_prog  # noqa: E402
import static_sched  # noqa: E402
from compiler import backend, cycles  # noqa: E402
import test_compiler_backend as T  # noqa: E402

FILES = sorted((ROOT / "hardware" / "compiled" / "examples").glob("*.cmd")) + \
    sorted((ROOT / "hardware" / "regress").glob("*.cmd"))


def both(lines, psum_bw, rearm=False):
    parsed = cycles._parsed(lines)
    if static_sched.tight_capable(parsed) is not None:
        pytest.skip("sequential placement")
    run = lambda fast: static_sched.place(assemble_prog.Asm(assemble_prog.load_defs(), 8, 8, psum_bw), parsed,
                                          rearm, fast=fast)
    return run(True), run(False)


def same(f, s):
    pf, ps = f.program(), s.program()
    assert pf == ps
    assert f.trace == s.trace and f.idle_words() == s.idle_words() == pf[2]["idle_words"]
    assert f.end() == len([l for l in pf[0] if not l.startswith("#")])


@pytest.mark.parametrize("cmd", FILES, ids=lambda p: p.parent.name[:3] + "_" + p.stem)
def test_committed_programs(cmd):
    bw = 16 if cmd.stem.startswith(("m1", "c16")) or cmd.parent.name == "regress" else 24
    same(*both(cmd.read_text().splitlines(), bw))


@pytest.mark.parametrize("mode", backend.MODES)
@pytest.mark.parametrize("name", list(T.cases()) + ["mixed"])
def test_backend_cases(name, mode):
    g, x = dict(T.cases(), mixed=T.mixed_case())[name]
    prog = backend.compile_graph(g, x, T.reference(g, x), T.hw_of(name), check="layer", mode=mode)
    same(*both(prog.commands, prog.psum_bw))
    same(*both(prog.commands, prog.psum_bw, rearm=True))
    est = cycles.estimate(prog.commands, psum_bw=prog.psum_bw)
    f, _s = both(prog.commands, prog.psum_bw)
    assert est["cycles"] == f.end() and est["wait"] == f.idle_words()


def test_arrays_match_text():
    """program_arrays() is the text program as arrays."""
    g, x = T.cases()["stream_overlap"]
    prog = backend.compile_graph(g, x, T.reference(g, x), T.hw_of("stream_overlap"), check="layer")
    f, _s = both(prog.commands, prog.psum_bw)
    lines, expects, _st = f.program()
    flags, inst, d, big, quiet, exp2, _st2 = f.program_arrays()
    words = [l for l in lines if not l.startswith("#")]
    assert len(words) == len(flags) and expects == exp2 and not big
    for i, l in enumerate(words):
        a, b, c = l.split()
        assert (int(a, 16), int(b, 16), int(c, 16)) == (int(flags[i]), int(inst[i]), int(d[i]))
