"""Alpha 3, channel tiling: the 16 -> 16 version of the squeezed layer (features[27] at 16
channels, 3x3, padding 1, 4x4 output) through the compiler (run.compile_c16 / run.run_c16) and
the course-flow regression programs (tools/regress_gen.py ws/os_tiled_export).

The real export (hardware/model_export_c16/, hardware/vectors_c16/) comes from the trained model.
These tests run on a FAKE export in the same layout, from seeded random codes with plausible
requant constants (qvgg.requant.integer_constants, 16/32/6 bits), plus vectors_c16 files written
from it in the agreed text format. The RTL runs (assemble + `make prog`, static schedule, psum_bw
16) take about a minute each and run only with W284_RTL=1:

    W284_RTL=1 .venv/bin/python -m pytest tests/test_compiler_c16.py -k rtl -s

    .venv/bin/python tests/test_compiler_c16.py --export DIR [--vectors DIR] [--seed N]
writes a fake export (and vectors) for tools/compile_model.py --c16 --export DIR --vectors DIR.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compiler import run  # noqa: E402
from qvgg.requant import integer_constants, requant_code  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import regress_gen  # noqa: E402

CI = CO = 16
HW_ = 4


# ----------------------------------------------------------------------------- fake export
def conv_sums(xp: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(psum_kij [9, Co, 6, 6], psum_int [Co, 4, 4]) as the export defines them."""
    kij = np.einsum("ocij,cyx->ijoyx", w, xp).reshape(9, w.shape[0], *xp.shape[1:])
    acc = np.zeros((w.shape[0], HW_, HW_), dtype=np.int64)
    for kh in range(3):
        for kw in range(3):
            acc += kij[kh * 3 + kw, :, kh:kh + HW_, kw:kw + HW_]
    return kij, acc


def fake_export(out, seed: int = 284) -> Path:
    """Write a fake model_export_c16 to `out`: random codes, a batch-norm-like affine per output
    channel and the next layer's scale chosen so the codes spread over 0..15."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 16, (CI, HW_, HW_)).astype(np.int64)
    w = rng.integers(-8, 8, (CO, CI, 3, 3)).astype(np.int64)
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    kij, acc = conv_sums(xp, w)
    s_x, s_w = 0.1153, 0.0430
    a = rng.uniform(0.5, 1.5, CO)                      # gamma / sigma
    shift = rng.normal(0.0, 0.4, CO)                   # beta - a * mean, in units of the output
    real = a[:, None, None] * s_x * s_w * acc + shift[:, None, None]
    s_next = float(np.percentile(np.maximum(real, 0), 95)) / 15.0
    m, b = a * s_x * s_w / s_next, shift / s_next
    M, B, S = (t.numpy() for t in integer_constants(torch.from_numpy(m), torch.from_numpy(b), 16, 32, 6))
    S_tile = S[::8]
    codes = np.array([[[requant_code(int(acc[c, y, xx]), int(M[c]), int(B[c]), int(S_tile[c // 8]))
                        for xx in range(HW_)] for y in range(HW_)] for c in range(CO)], dtype=np.int64)
    torch_codes = torch.round(torch.from_numpy(np.maximum(real, 0) / s_next)).clamp(0, 15).numpy().astype(np.int64)
    np.save(out / "x_int.npy", x)
    np.save(out / "x_int_padded.npy", xp)
    np.save(out / "w_int.npy", w)
    np.save(out / "psum_int.npy", acc)
    np.save(out / "psum_relu_int.npy", np.maximum(acc, 0))
    np.save(out / "psum_kij.npy", kij)
    np.save(out / "next_codes_int.npy", codes)
    np.save(out / "next_codes_torch.npy", torch_codes)
    (out / "scales.json").write_text(json.dumps(dict(
        fake=True, seed=seed, layer="features[27]", next_layer="features[29]", channels=CI,
        s_x=s_x, s_w=s_w, s_x_times_s_w=s_x * s_w, s_next=s_next, x_range=[0, 15], w_range=[-8, 7]), indent=1))
    (out / "requant.json").write_text(json.dumps(dict(
        M=[int(v) for v in M], B=[int(v) for v in B], S=[int(v) for v in S_tile], s_next=s_next,
        mult_bits=16, bias_bits=32, shift_bits=6,
        mismatches_int_vs_torch=int((codes != torch_codes).sum())), indent=1))
    return out


def _word(lanes, bits: int) -> str:
    v = 0
    for i, a in enumerate(lanes):
        v |= (int(a) & ((1 << bits) - 1)) << (bits * i)
    return format(v, "0%db" % (bits * len(lanes)))


def write_vectors(export, out, source: str | None = None) -> Path:
    """vectors_c16 text files from an export, in the agreed format (3 one-token header lines, then
    binary words, lane 7 first). source: the third header token (default '#export:<dir name>#')."""
    export, out = Path(export), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    src = source or "#export:%s#" % export.name
    xp = np.load(export / "x_int_padded.npy")
    w = np.load(export / "w_int.npy")
    acc = np.load(export / "psum_int.npy")

    def put(name, h1, h2, words):
        (out / name).write_text("\n".join([h1, h2, src] + words) + "\n")

    for i in range(2):
        put(f"activation_tile{i}.txt", f"#activation_tile{i}:36_padded_pixels,lane_r=in_ch_{8 * i}+r#",
            "#lane7_first,32b_per_line#",
            [_word(xp[8 * i:8 * i + 8, n // 6, n % 6], 4) for n in range(36)])
        for o in range(2):
            for k in range(9):
                put(f"weight_itile{i}_otile{o}_kij{k}.txt",
                    f"#weight_kij{k}:line_t=out_ch_{8 * o}+t,lane_r=in_ch_{8 * i}+r#", "#lane7_first,signed_4b#",
                    [_word(w[8 * o + t, 8 * i:8 * i + 8, k // 3, k % 3], 4) for t in range(8)])
    for o in range(2):
        put(f"out_otile{o}.txt", f"#out:16_output_pixels,lane_c=out_ch_{8 * o}+c#", "#lane7_first,16b_after_relu#",
            [_word(np.maximum(acc[8 * o:8 * o + 8, p // 4, p % 4], 0), 16) for p in range(16)])
        put(f"raw_otile{o}.txt", f"#raw:16_output_pixels,lane_c=out_ch_{8 * o}+c#", "#lane7_first,16b_before_relu#",
            [_word(acc[8 * o:8 * o + 8, p // 4, p % 4], 16) for p in range(16)])
    return out


@pytest.fixture(scope="module")
def c16(tmp_path_factory):
    d = tmp_path_factory.mktemp("c16")
    exp = fake_export(d / "model_export_c16")
    return exp, write_vectors(exp, d / "vectors_c16")


def body(prog) -> list[str]:
    """The command lines after the header comment (it names the mode)."""
    assert prog.commands[0].startswith("# ")
    return prog.commands[1:]


# ----------------------------------------------------------------------------- compile-time proofs
def test_fake_export_layout(c16):
    exp, _ = c16
    assert np.load(exp / "x_int.npy").shape == (16, 4, 4) and np.load(exp / "w_int.npy").shape == (16, 16, 3, 3)
    assert np.load(exp / "psum_kij.npy").shape == (9, 16, 6, 6)
    codes = np.load(exp / "next_codes_int.npy")
    assert codes.shape == (16, 4, 4) and codes.min() >= 0 and codes.max() <= 15 and len(np.unique(codes)) > 8
    rq = json.loads((exp / "requant.json").read_text())
    assert len(rq["M"]) == 16 and len(rq["B"]) == 16 and len(rq["S"]) == 2 and rq["mult_bits"] == 16


@pytest.mark.parametrize("mode", ("ws", "os", "auto"))
def test_c16_raw(c16, mode):
    exp, vec = c16
    c = run.compile_c16(mode, export=exp, vectors=vec)
    info = c["info"]
    assert info["c16_match"] and info["vectors_match"] is True and info["sfp_checks"] == 32
    assert info["vectors_source"] == "#export:model_export_c16#" and info["notes"] == []
    assert np.array_equal(run.c16_out_words(vec)[:16], [int(l, 2) for l in
                                                         (vec / "out_otile0.txt").read_text().split()[3:]])
    # the schedule depends on the shapes only: 36 passes and 18 pass words per output in WS,
    # 2 x 2 OS tiles with K = 144 in 3 chunks each and one pmem word per output in OS. Cycles of
    # the tight placement with WS gather and shared im2col words (without them 2670 / 1860;
    # sequential placement 5614 / 2772)
    if mode == "ws":
        assert info["modes"] == ["ws"] and info["array_passes"] == 36 and info["weight_loads"] == 36
        assert info["sfu_accumulations"] == 32 * 18 and info["est_cycles"] == 2454
    else:
        assert info["modes"] == ["os"] and info["os_tiles"] == 4 and info["os_chunks"] == 12
        assert info["sfu_accumulations"] == 32 and info["est_cycles"] == 1812
    assert "CONFIG sfu_op" not in " ".join(c["prog"].commands)           # ACC_RELU = sfu_op 0
    assert run.compile_c16(mode, psum_bw=24, export=exp, vectors=vec)["info"]["vectors_match"] is True


@pytest.mark.parametrize("mode", ("ws", "os", "auto"))
def test_c16_requant(c16, mode):
    exp, vec = c16
    info = run.compile_c16(mode, requant=True, export=exp, vectors=vec)["info"]
    assert info["codes_match"] and info["xmem_checks"] == 32 and info["param_loads"] == 2
    assert info["torch_mismatches"] == json.loads((exp / "requant.json").read_text())["mismatches_int_vs_torch"]
    assert info["modes"] == (["ws"] if mode == "ws" else ["os"])
    assert info["est_cycles"] == (2488 if mode == "ws" else 1859)   # 2704 / 1907 without gather and
    # shared im2col words, 5705 / 2863 sequential


@pytest.mark.parametrize("requant", (False, True))
def test_c16_auto_is_os(c16, requant):
    exp, vec = c16
    a = run.compile_c16("auto", requant=requant, export=exp, vectors=vec)
    o = run.compile_c16("os", requant=requant, export=exp, vectors=vec)
    w = run.compile_c16("ws", requant=requant, export=exp, vectors=vec)
    assert body(a["prog"]) == body(o["prog"])
    assert a["info"]["est_cycles"] == o["info"]["est_cycles"] < w["info"]["est_cycles"]


def test_c16_proofs_fail_loudly(c16, tmp_path):
    exp, vec = c16
    bad = tmp_path / "vectors_c16"
    bad.mkdir()
    for f in vec.iterdir():
        (bad / f.name).write_text(f.read_text())
    lines = (bad / "out_otile1.txt").read_text().splitlines()
    lines[5] = lines[5][:-1] + ("1" if lines[5][-1] == "0" else "0")
    (bad / "out_otile1.txt").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="out_otile0 \\+ out_otile1"):
        run.compile_c16("os", export=exp, vectors=bad)
    rnd = write_vectors(exp, tmp_path / "random", source="#random_seed_284#")
    info = run.compile_c16("ws", export=exp, vectors=rnd)["info"]
    assert info["vectors_match"] is None and "random_seed_284" in info["notes"][0]
    info = run.compile_c16("ws", export=exp, vectors=tmp_path / "absent")["info"]
    assert info["vectors_match"] is None and "absent" in info["notes"][0]
    ex2 = tmp_path / "export2"
    ex2.mkdir()
    for f in exp.iterdir():
        (ex2 / f.name).write_bytes(f.read_bytes())
    codes = np.load(ex2 / "next_codes_int.npy")
    codes[1, 2, 3] = (codes[1, 2, 3] + 1) % 16
    np.save(ex2 / "next_codes_int.npy", codes)
    with pytest.raises(ValueError, match="next_codes_int"):
        run.compile_c16("ws", requant=True, export=ex2, vectors=vec)


def test_c16_no_sim(c16, tmp_path):
    exp, vec = c16
    rep = run.run_c16("os", tmp_path / "os", sim=False, requant=True, export=exp, vectors=vec)
    assert (tmp_path / "os" / "c16.cmd").is_file() and (tmp_path / "os" / "program.txt").is_file()
    assert json.loads((tmp_path / "os" / "report.json").read_text())["model"] == "c16"
    assert run.ok(rep) and "COMPILED" in run.summary_line(rep)


# ----------------------------------------------------------------------------- course-flow programs
def _sfu_expects(prog) -> list[int]:
    return [int(l.split("expect=")[1].split()[0], 16) for l in prog.lines if l.startswith("SFU ")]


def test_regress_gen_export(c16, tmp_path):
    exp, vec = c16
    assert regress_gen.c16_vectors_note(vec) is None
    assert "absent" in regress_gen.c16_vectors_note(tmp_path / "none")
    rnd = write_vectors(exp, tmp_path / "random", source="#random_seed_284#")
    assert "not #export:" in regress_gen.c16_vectors_note(rnd)
    words = run.c16_out_words(vec)
    ws, os_ = regress_gen.ws_tiled_export(vec), regress_gen.os_tiled_export(vec)
    assert _sfu_expects(ws) == words and _sfu_expects(os_) == words          # otile-major, pixel order
    assert ws.lines[1] == "NAME ws_tiled_export_c16" and os_.lines[1] == "NAME os_tiled_export_c16_k144"
    x, w = regress_gen.tiled_export_data(vec)
    assert ws.text() == regress_gen.ws_tiled(16, data=(x, w), name="ws_tiled_export_c16",
                                             desc=ws.lines[0][2:].split(" (generated")[0]).text()
    # the default programs are unchanged by the data argument
    assert regress_gen.ws_tiled().text() == regress_gen.ws_tiled(data=regress_gen.layer_tiled(401)).text()
    assert regress_gen.os_tiled().text() == regress_gen.os_tiled(data=regress_gen.layer_tiled(401)).text()


# ----------------------------------------------------------------------------- RTL
rtl = pytest.mark.skipif(os.environ.get("W284_RTL") != "1", reason="RTL runs need W284_RTL=1")


@rtl
@pytest.mark.parametrize("requant", (False, True))
@pytest.mark.parametrize("mode", ("ws", "os", "auto"))
def test_rtl_c16(c16, tmp_path, mode, requant):
    exp, vec = c16
    rep = run.run_c16(mode, tmp_path / run.c16_dir_name(mode, requant), requant=requant, export=exp, vectors=vec)
    print(run.summary_line(rep))
    assert run.ok(rep) and rep["static_ok"] and rep["cycles"] == rep["est_cycles"], rep.get("errors")


@rtl
@pytest.mark.parametrize("name", ("ws_tiled_export", "os_tiled_export"))
def test_rtl_regress_export(c16, tmp_path, name):
    _, vec = c16
    prog = getattr(regress_gen, name)(vec)
    cmd = tmp_path / (name + ".cmd")
    cmd.write_text(prog.text())
    run.assemble(cmd, tmp_path, 16, static=True)
    res = run.simulate(tmp_path, 16, static=True)
    print(name, "PASS" if res["static_ok"] else "FAIL", "cycles", res["cycles"], "checks", res["checks"])
    assert res["static_ok"], res["errors"]


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="write a fake model_export_c16 (and vectors_c16)")
    ap.add_argument("--export", required=True)
    ap.add_argument("--vectors")
    ap.add_argument("--seed", type=int, default=284)
    a = ap.parse_args(argv)
    exp = fake_export(a.export, a.seed)
    print("wrote", exp)
    if a.vectors:
        print("wrote", write_vectors(exp, a.vectors))


if __name__ == "__main__":
    main()
