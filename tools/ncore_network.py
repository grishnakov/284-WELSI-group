#!/usr/bin/env python3
"""A whole model on N cores with one shared control stream, one job per layer (RTL).

    W284_VGG_CKPT=<vgg16_sq_4b.pt> W284_CIFAR_ROOT=<dir> software/.venv/bin/python tools/ncore_network.py \
        --model vgg16_sq --n 8 [--image-index 0] [--sim fast|icarus|both] [--out DIR] [--only features.0,..]
    ... --model lenet32 --n 4

Each layer's N-core program is played on rtl/system/ncore_top.v (fast = Verilator, make nprog-fast);
the next layer's input is decoded from the cores' captures (software/compiler/multicore.py
run_network, docs/multicore.md "Whole network"). Prints one line per layer, the cycles per image
(sum over the jobs), the logits and prediction against the integer reference. Exit 1 on any failure.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "software"))

from compiler import frontend, models, multicore as mc, run  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="vgg16_sq or an example model (" + ", ".join(models.REGISTRY) + ")")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--image-index", type=int, default=0)
    ap.add_argument("--mode", default="auto")
    ap.add_argument("--sim", choices=("icarus", "fast", "both"), default="fast")
    ap.add_argument("--vgg-ckpt", type=Path, default=os.environ.get("W284_VGG_CKPT") or None)
    ap.add_argument("--only", default=None, help="stop after these layers (comma list, in order)")
    ap.add_argument("--out", type=Path, default=ROOT / "hardware" / "build" / "ncore_net")
    a = ap.parse_args(argv)
    import torch
    xs, ys = run.cifar_test(None)
    x_u8 = torch.from_numpy(xs[a.image_index:a.image_index + 1].copy())
    if a.model == "vgg16_sq":
        if a.vgg_ckpt is None or not Path(a.vgg_ckpt).is_file():
            raise SystemExit("vgg16_sq needs the checkpoint: set $W284_VGG_CKPT or pass --vgg-ckpt")
        h = hashlib.sha256(Path(a.vgg_ckpt).read_bytes()).hexdigest()
        if not h.startswith("62c5f52d"):
            raise SystemExit("%s: sha256 %s..., not the trained VGG16-sq (62c5f52d...)" % (a.vgg_ckpt, h[:8]))
        from qvgg.data import Normalizer
        from qvgg.models import load_model_from_ckpt
        m, _ = load_model_from_ckpt(str(a.vgg_ckpt))
        m = m.double().eval()
        x_f = Normalizer("cpu")(x_u8, dtype=torch.float64)
        shape = (3, 32, 32)
    else:
        m = models.load(a.model)
        sp = models.spec(a.model)
        x_f = models.prepare(sp, x_u8)
        shape = sp.input_shape
    with torch.no_grad():
        torch_pred = int(m(x_f)[0].argmax())
    codes = frontend.input_codes(m, x_f)[0]
    g = frontend.from_torch(m, shape, a.model)
    mc.SIMULATOR = a.sim
    out = a.out / ("%s_n%d_img%d" % (a.model, a.n, a.image_index))
    rep = mc.run_network(g, codes, a.n, out, mode=a.mode, log=lambda s: print(s, flush=True),
                         only=a.only.split(",") if a.only else None)
    rep.update(image_index=a.image_index, label=int(ys[a.image_index]), pred_torch=torch_pred)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    print("%s N=%d image %d: %s  cycles per image %d (sum of %d layer jobs)  pred %s (reference %s, torch %s, label %d)  logits equal %s  [%s]" % (
        a.model, a.n, a.image_index, "PASS" if rep["passed"] else "FAIL", rep["cycles"], len(rep["layers"]),
        rep.get("pred"), rep.get("pred_reference"), torch_pred, rep["label"], rep.get("logits_equal"),
        out / "report.json"))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
