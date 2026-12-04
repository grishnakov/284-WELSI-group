"""The fast paths that make a full VGG16-sq stream tractable (docs/vgg16_full.md) equal the
original ones on every program small enough for both:

  tools/static_sched.py   array storage (FAST) vs the per-cycle dict storage: program() text
  welsi.asm.assemble      arrays from the placement vs sequential expansion + text parsed back
  welsi.progbin.encode    numpy encoder vs encode_slow: command entries and every check table

on every committed example and regression command file, the compiled example models (traced, so
with placeholder words and checks of every kind) and a host-spilled network."""
import numpy as np
import pytest

from conftest import REPO
from welsi import asm as wasm
from welsi import progbin
from welsi._compiler import asm_module

EXAMPLES = sorted((REPO / "hardware" / "compiled" / "examples").glob("*.cmd"))
REGRESS = sorted((REPO / "hardware" / "regress").glob("*.cmd"))


def bw_of(cmd):
    return 16 if cmd.stem.startswith(("m1", "c16")) or cmd.parent.name == "regress" else 24


def same_program(a, b):
    assert (a.flags == b.flags).all() and (a.inst == b.inst).all() and (a.d == b.d).all()
    assert a.expects == b.expects and a.quiet == b.quiet and a.name == b.name and a.macs == b.macs
    assert a.placement == b.placement and a.xwrites == b.xwrites and a.raw_expects == b.raw_expects
    assert a.program_text() == b.program_text()


def same_encoding(p, **kw):
    f, s = progbin.encode(p, fast=True, **kw), progbin.encode(p, fast=False, **kw)
    assert f.cmds.tobytes() == s.cmds.tobytes()
    for k in ("cap_line", "cap_kind", "cap_addr", "cap_pair", "cap_check", "chk_line", "chk_flag", "chk_addr", "chk_cap"):
        assert np.array_equal(getattr(f, k), getattr(s, k)), k
    assert f.cap_expect == s.cap_expect and f.chk_expect == s.chk_expect and f.chk_how == s.chk_how
    assert f.chk_why == s.chk_why and f.converted == s.converted and f.unused_expects == s.unused_expects
    assert f.checks_text() == s.checks_text()


@pytest.mark.parametrize("cmd", EXAMPLES + REGRESS, ids=lambda p: p.parent.name[:3] + "_" + p.stem)
def test_placement_storage(cmd):
    ap = asm_module()
    import static_sched
    cmds = [(op, args, kv, n) for op, args, kv, n, _ci in wasm._parse(cmd.read_text().splitlines())]
    if static_sched.tight_capable(cmds) is not None:
        pytest.skip("sequential placement")
    run = lambda fast: static_sched.place(ap.Asm(ap.load_defs(), 8, 8, bw_of(cmd)), cmds, fast=fast)
    fast, slow = run(True), run(False)
    assert fast.program() == slow.program()
    assert fast.trace == slow.trace and fast.idle_words() == slow.idle_words()


@pytest.mark.parametrize("cmd", EXAMPLES + REGRESS, ids=lambda p: p.parent.name[:3] + "_" + p.stem)
def test_assemble_and_encode(cmd):
    lines = cmd.read_text().splitlines()
    fast = wasm.assemble(lines, psum_bw=bw_of(cmd), fast=True)
    same_program(fast, wasm.assemble(lines, psum_bw=bw_of(cmd), fast=False))
    same_encoding(fast, psum_bw=bw_of(cmd))
    sfp = np.nonzero(fast.flags & (1 << wasm.F_CHECK_SFP))[0].tolist()
    same_encoding(fast, psum_bw=bw_of(cmd), captures="keep", keep_lines=sfp, keep_xd=True)


def traced(cm):
    from welsi.trace import _PH_RE
    tr = cm.trace

    def true_word(text):
        m = _PH_RE.fullmatch(text)
        return tr.entries[int(m.group(1), 16)][0] if m else None
    return cm.build.traced_commands, true_word


@pytest.mark.parametrize("name", ["lenet16", "bottleneck"])
@pytest.mark.parametrize("check", ["final", "layer"])
def test_compiled_models(name, check):
    import welsi
    from welsi.data import load_model
    model, shape, _ = load_model(name)
    cm = welsi.compile(model, shape, check=check, name=name)
    raw, words = traced(cm)
    fast = wasm.assemble(raw, words=words, fast=True)
    same_program(fast, wasm.assemble(raw, words=words, fast=False))
    same_program(fast, cm.build.program)
    same_encoding(fast)


def test_spilled_network():
    """A small network with the activation region cut so that it spills (spill in and out)."""
    from test_spill import spilled_model
    cm = spilled_model("layer")
    raw, words = traced(cm)
    fast = wasm.assemble(raw, words=words, fast=True)
    same_program(fast, wasm.assemble(raw, words=words, fast=False))
    same_encoding(fast)
