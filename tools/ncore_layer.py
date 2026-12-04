#!/usr/bin/env python3
"""N cores, one shared control stream: one layer split by output-channel tile, 1 core vs N cores.

    software/.venv/bin/python tools/ncore_layer.py --layer c16 --n 2,4 [--out DIR] [--mode auto]
    software/.venv/bin/python tools/ncore_layer.py --layer lenet32:3,lenet32:6 --n 2,4
    software/.venv/bin/python tools/ncore_layer.py --layer vgg:features.29 --n 2,4,8
    software/.venv/bin/python tools/ncore_layer.py --regress [--build DIR]      (make ncore-regress)
    ... [--sim icarus|fast|both]   fast = Verilator player (make nprog-fast), both = cross-check

Layers: c16 (the 16 -> 16 tiled layer, requantized, psum_bw 16), <model>:<op name> (a trained
example model's layer on CIFAR-10 test image --image-index, its integer-reference input codes as
the graph input), vgg:<op name> (VGG16-sq, checkpoint $W284_VGG_CKPT or --vgg-ckpt). --regress: random 8 -> 32 and
16 -> 24 layers (no trained model), N = 2, 3, 4; every run must PASS and be bit-identical to 1 core.

Logic in software/compiler/multicore.py; design and results in docs/multicore.md. Every N-core
number is N cores with one shared control word and N data words per cycle (rtl/system/ncore_top.v)
against one graded core (the same player with N = 1, cycles = core_prog_tb's), same compiler options.
Writes DIR/<layer>/n<N>/ and DIR/report.json. Exit status 1 if any run fails.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "software"))

import numpy as np  # noqa: E402

from compiler import multicore as mc  # noqa: E402
from compiler.ir import Conv, Requant  # noqa: E402

VGG_SHA_PREFIX = "62c5f52d"     # the trained VGG16-sq (software/compiler/README.md)


def model_layer(model: str, opname: str, image_index: int, vgg_ckpt: Path):
    import torch
    from compiler import frontend, models, reference, run
    xs, _ = run.cifar_test(None)
    x_u8 = torch.from_numpy(xs[image_index:image_index + 1].copy())
    if model == "vgg":
        import hashlib
        if vgg_ckpt is None:
            raise SystemExit("vgg layers need the VGG16-sq checkpoint: set $W284_VGG_CKPT or pass --vgg-ckpt")
        if not Path(vgg_ckpt).is_file():
            raise SystemExit("%s: VGG16-sq checkpoint not found ($W284_VGG_CKPT / --vgg-ckpt)" % vgg_ckpt)
        h = hashlib.sha256(Path(vgg_ckpt).read_bytes()).hexdigest()
        if not h.startswith(VGG_SHA_PREFIX):
            raise SystemExit("%s: sha256 %s..., expected %s... (not the trained VGG16-sq)" % (vgg_ckpt, h[:8], VGG_SHA_PREFIX))
        from qvgg.data import Normalizer
        from qvgg.models import load_model_from_ckpt
        m, _ = load_model_from_ckpt(str(vgg_ckpt))
        m = m.double().eval()
        x_f = Normalizer("cpu")(x_u8, dtype=torch.float64)
        shape = (3, 32, 32)
    else:
        m = models.load(model)
        sp = models.spec(model)
        x_f = models.prepare(sp, x_u8)
        shape = sp.input_shape
    codes = frontend.input_codes(m, x_f)[0]
    g = frontend.from_torch(m, shape, model)
    ops = {op.name: op for op in g.ops}
    if opname not in ops:
        raise SystemExit("%s: no op %s (ops: %s)" % (model, opname, ", ".join(ops)))
    op = ops[opname]
    if not isinstance(op, Conv):
        raise SystemExit("%s:%s is not a Conv" % (model, opname))
    # the layer's input codes: run the reference up to it
    idx = list(ops).index(opname)
    sub = type(g)(g.name, g.input, g.ops[:idx + 1], g.tensors)
    ref = reference.run(sub, codes, psum_bw=24)
    x = codes if op.inp == g.input.name else ref[op.inp]
    signed = g.tensor(op.inp).signed
    return op, np.asarray(x, dtype=np.int64), signed


def regress_layers():
    rng = np.random.default_rng(284)
    out = []
    for name, ci, co, hw_, pool in (("rnd_c8_o32", 8, 32, 4, None), ("rnd_c16_o24_pool", 16, 24, 4, True)):
        from compiler.ir import MaxPool
        w = rng.integers(-8, 8, size=(co, ci, 3, 3), dtype=np.int64)
        x = rng.integers(0, 16, size=(ci, hw_, hw_), dtype=np.int64)
        rq = Requant(M=rng.integers(200, 900, size=co, dtype=np.int64), B=rng.integers(-2000, 2000, size=co,
                     dtype=np.int64), S=np.full((co + 7) // 8, 12, dtype=np.int64))
        op = Conv(name, "input", name, w, stride=1, padding=1, requant=rq, pool=MaxPool() if pool else None)
        out.append((name, op, x, False, 24))
    return out


def negative_sfu_params(src: Path, dst: Path) -> bool:
    """Negative case of the SFU constants' rule (PR #36): one sfu_param_wr in the word just before
    a REQUANT x_src write of a 2-core program; the player in use must fail it as
    'phys: SFU constants unstable', and tools/check_sfu_params.py must flag it."""
    import shutil
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.hex", "captures.txt", "*.log", "bin"))
    lines = (dst / "program.txt").read_text().split("\n")
    prev = None
    for k, l in enumerate(lines):
        if not l or l.startswith("#"):
            continue
        f, i, d = l.split()
        w = int(i, 16)
        if (w >> 37) & 7 == 2 and not (w >> 19) & 1 and not (w >> 18) & 1 and (w >> 40) & 1 and prev is not None:
            f2, i2, d2 = lines[prev].split()
            lines[prev] = "%s %011x %s" % (f2, int(i2, 16) | (1 << 41), d2)
            break
        prev = k
    (dst / "program.txt").write_text("\n".join(lines))
    r = mc.play(dst, 2, 24, dst / "bin")
    hit = any("SFU constants unstable" in e for e in r.get("errors", []))
    sys.path.insert(0, str(ROOT / "tools"))
    import check_sfu_params
    single = dst / "single"
    single.mkdir(exist_ok=True)
    (single / "program.txt").write_text("\n".join(" ".join(l.split()[:2] + [l.split()[2][-8:]])
                                                 if l and not l.startswith("#") else l for l in lines))
    offline = not check_sfu_params.check_file(str(single / "program.txt")).ok
    good = (not r.get("passed")) and hit and offline
    print("negative SFU-parameter case: player %s, check_sfu_params %s -> %s" % (
        "fails it" if hit and not r.get("passed") else "MISSED it", "flags it" if offline else "MISSED it",
        "PASS" if good else "FAIL"), flush=True)
    return good


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layer", help="comma list: c16 | <model>:<op> | vgg:<op>")
    ap.add_argument("--regress", action="store_true")
    ap.add_argument("--n", default="2,4", help="core counts (comma list)")
    ap.add_argument("--mode", default="auto")
    ap.add_argument("--image-index", type=int, default=0)
    ap.add_argument("--vgg-ckpt", type=Path, default=os.environ.get("W284_VGG_CKPT") or None,
                    help="VGG16-sq checkpoint (default $W284_VGG_CKPT; sha256 62c5f52d... checked)")
    ap.add_argument("--sim", choices=("icarus", "fast", "both"), default="icarus",
                    help="icarus: tb/ncore_prog_tb.v; fast: Verilator (make nprog-fast); both: play both and "
                         "require identical cycles, checks and xmem")
    ap.add_argument("--out", "--build", dest="out", type=Path, default=ROOT / "hardware" / "build" / "ncore")
    ap.add_argument("--no-sim", action="store_true")
    a = ap.parse_args(argv)
    ns = [int(v) for v in a.n.split(",")]
    jobs = []
    if a.regress:
        jobs = regress_layers()
        ns = [2, 3, 4]
    for spec in (a.layer.split(",") if a.layer else []):
        if spec == "c16":
            from compiler import run
            g, x = run.tiled_graph(requant=True)
            jobs.append(("c16", g.ops[0], x, False, 16))
        else:
            model, opname = spec.split(":")
            op, x, signed = model_layer(model, opname, a.image_index, a.vgg_ckpt)
            jobs.append(("%s_%s" % (model, opname.replace(".", "")), op, x, signed, 24))
    if not jobs:
        ap.error("give --layer or --regress")
    mc.SIMULATOR = a.sim
    reps, ok = [], True
    for name, op, x, signed, pbw in jobs:
        rep = mc.run_layer(op, x, name, ns, a.out / name, psum_bw=pbw, mode=a.mode, signed=signed,
                           sim=not a.no_sim, log=lambda s: print(s, flush=True))
        reps.append(rep)
        for r in rep["runs"]:
            if not r.get("merged", True):
                ok = False
            if not a.no_sim and not (r.get("passed") and r.get("out_equals_reference")
                                     and r.get("cycles") == r.get("est_cycles")
                                     and r.get("bit_identical_to_1core", True)):
                ok = False
    if a.regress and not a.no_sim:
        ok = negative_sfu_params(a.out / "rnd_c8_o32" / "n2", a.out / "neg_sfu_params") and ok
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "report.json").write_text(json.dumps(reps, indent=1, default=str))
    print("ncore_layer: %s (%s)" % ("PASS" if ok else "FAIL", a.out / "report.json"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
