"""welsi.compile without the device: the traced compile is the plain compile, the patch map is
proved against fresh full compiles, and forward() runs end to end on a reference stand-in."""
import numpy as np
import pytest
import torch

import welsi
from conftest import EchoDevice
from welsi import hw
from welsi._compiler import modules
from welsi.asm import F_CHECK_MODE_ERR
from welsi.data import load_model
from welsi.runtime import CheckMismatch, build_program

MODELS = ["mlp", "lenet16", "bottleneck", "lenet32"]
_cache = {}


def compiled(name, check):
    if (name, check) not in _cache:
        model, shape, prep = load_model(name)
        _cache[(name, check)] = (welsi.compile(model, shape, check=check, name=name), model, prep)
    return _cache[(name, check)]


def random_codes(g, rng):
    lo, hi = (-8, 7) if g.input.signed else (0, 15)
    return rng.integers(lo, hi + 1, size=tuple(g.input.shape), dtype=np.int64)


@pytest.mark.parametrize("check", ["final", "layer"])
@pytest.mark.parametrize("name", MODELS)
def test_traced_compile_is_the_plain_compile(name, check):
    cm, _, _ = compiled(name, check)
    from welsi.runtime import example_codes
    plain, _ = build_program(cm.graph, example_codes(cm.graph), check=check)
    assert cm.build.commands == plain.commands
    assert cm.build.program.program_text() == plain.program.program_text()
    assert cm.build.program.expects == plain.program.expects


@pytest.mark.parametrize("check", ["final", "layer", "none"])
@pytest.mark.parametrize("name", MODELS)
def test_patch_map_equals_fresh_compile(name, check):
    """For several random inputs: the cached command array with the input words patched in is
    byte for byte the command array of a fresh full compile of that input, and the check map
    gives exactly the fresh compile's expect values."""
    cm, model, prep = compiled(name, check)
    rng = np.random.default_rng(7)
    inputs = [random_codes(cm.graph, rng) for _ in range(3 if name != "lenet32" else 1)]
    x = torch.randn(1, *cm.input_shape) * 1.5                       # a float input through the quantizer
    inputs.append(cm.input_codes(x)[0])
    inputs.append(np.full(cm.graph.input.shape, -8 if cm.graph.input.signed else 15, dtype=np.int64))
    for codes in inputs:
        fresh, _ = build_program(cm.graph, codes, check=check)
        mine = cm.commands_for_codes(codes)
        assert mine.tobytes() == fresh.enc.cmds.tobytes()
        enc = fresh.enc
        assert enc.cap_line.tolist() == cm.build.enc.cap_line.tolist()
        assert enc.checks_text() == cm.build.enc.checks_text()
        exp = cm._expected_lanes(cm._ref(codes))
        n_cmp = 0
        for k, c in enumerate(enc.chk_cap.tolist()):
            if enc.chk_flag[k] == F_CHECK_MODE_ERR:
                continue
            assert c >= 0 and cm.cap_has_prov[c]                       # every check is verified
            bits = int(cm.cap_bits[c])
            assert sum((int(v) & ((1 << bits) - 1)) << (bits * j) for j, v in enumerate(exp[c])) == enc.chk_expect[k]
            n_cmp += 1
        assert n_cmp == sum(f != F_CHECK_MODE_ERR for f in enc.chk_flag.tolist())
        assert n_cmp > 0 or check == "none"


def test_input_words_are_all_the_input_dependent_words():
    """Two fresh compiles of different inputs differ exactly on the patch lines."""
    cm, _, _ = compiled("lenet16", "final")
    rng = np.random.default_rng(1)
    a, _ = build_program(cm.graph, random_codes(cm.graph, rng), check="final")
    b, _ = build_program(cm.graph, random_codes(cm.graph, rng), check="final")
    differ = set(np.nonzero(a.enc.cmds["d_xmem"] != b.enc.cmds["d_xmem"])[0].tolist())
    assert differ <= set(cm.patch_lines.tolist()) and len(differ) > 0.9 * len(cm.patch_lines)
    assert (a.enc.cmds["w0"] == b.enc.cmds["w0"]).all()


@pytest.mark.parametrize("check", ["final", "layer", "none"])
@pytest.mark.parametrize("name", ["mlp", "lenet16", "bottleneck"])
def test_forward_on_reference_stand_in(name, check):
    cm, model, prep = compiled(name, check)
    m = modules()
    dev = EchoDevice(cm)
    cm._device = dev
    torch.manual_seed(0)
    x = torch.randn(3, *cm.input_shape)
    out = cm(x)
    assert out.dtype == torch.float64 and tuple(out.shape) == (3, cm.n_out)
    codes = m.frontend.input_codes(model, x)
    ref = m.reference.run(cm.graph, codes, psum_bw=24)
    want = m.reference.logits(cm.graph, ref)
    assert np.array_equal(out.numpy(), want)                       # bit-identical float64
    st = cm.last_stats
    assert st["images"] == 3 and st["mismatches"] == [] and dev.runs == 3
    assert st["checked"] == (0 if check == "none" else 3 * cm.build.enc.n_results)
    one = cm(x[0])
    assert tuple(one.shape) == (cm.n_out,) and np.array_equal(one.numpy(), want[0])


def test_mismatch_raises_and_records():
    cm, _, _ = compiled("lenet16", "layer")
    x = torch.randn(1, *cm.input_shape)
    cm._device = EchoDevice(cm, corrupt=100)
    with pytest.raises(CheckMismatch) as ei:
        cm(x)
    assert len(ei.value.mismatches) == 1 and ei.value.mismatches[0]["index"] == 100
    cm.on_mismatch = "record"
    cm(x)
    assert len(cm.last_stats["mismatches"]) == 1
    cm.on_mismatch = "raise"


def test_unsupported_model_raises_frontend_error():
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.ReLU())
    with pytest.raises(NotImplementedError):
        welsi.compile(model, (3, 16, 16))
