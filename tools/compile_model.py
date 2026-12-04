#!/usr/bin/env python3
"""Compile a trained example model for one CIFAR-10 test image and play it on the RTL.

    software/.venv/bin/python tools/compile_model.py --model lenet16 [--image-index 0[,1,..]]
        [--mode auto|ws|os[,..]] [--check final|layer] [--out DIR] [--no-sim] [--jobs N] [--data DIR] [--no-static] [--search] [--pool-fuse]
    software/.venv/bin/python tools/compile_model.py --all [--image-index 0,1] [--jobs 8]
    software/.venv/bin/python tools/compile_model.py --m1 [--mode ws,os] [--psum-bw 16] [--no-static]
    software/.venv/bin/python tools/compile_model.py --c16 [--requant] [--mode ws,os,auto] [--psum-bw 16]
        [--export DIR] [--vectors DIR] [--no-static]

--mode picks the dataflow per layer (backend.compile_graph): auto (default) = the mode with fewer
estimated cycles per layer, ws = weight stationary everywhere, os = output stationary wherever it
is legal (today: the layer that reads the host-loaded graph input). A comma list runs each mode;
runs other than auto go to DIR/<model>_<mode>_img<i>/. --search (any form) ranks each layer's band
plans by the exact cycle estimate instead of taking the first legal one (backend.PLAN_SEARCH;
fewer cycles on lenet32 only, compile several times slower).

--m1 compiles the squeezed VGG layer of M1 (features[27], hardware/model_export/x_int.npy and
w_int.npy, ReLU of the raw sums) and checks, at compile time, that the program's sfp_out
expectations are the words of hardware/vectors/out.txt (bit for bit at the default psum_bw 16),
then plays it: DIR/m1_<mode>/.

--c16 compiles the 16 -> 16 version of that layer (alpha 3, channel tiling: 2 x 2 channel tiles
on the 8x8 core; hardware/model_export_c16/, or --export) and checks, at compile time, that the
reference is the export's psum_relu_int.npy and that the program's 32 sfp_out expectations are
the words of hardware/vectors_c16/out_otile0.txt then out_otile1.txt (or --vectors; not compared
when absent or random). --requant ends the layer with requant.json's M, B, S instead of ReLU:
the program's REQUANT checks must be next_codes_int.npy, and the codes that differ from torch's
(next_codes_torch.npy) are counted. Runs go to DIR/c16_<mode>/ or DIR/c16_rq_<mode>/.

Per (model, image): models.load -> frontend.input_codes -> frontend.from_torch -> reference.run
(psum_bw 24) -> backend.compile_graph -> command file -> tools/assemble_prog.py --static ->
`make prog` (core_prog_tb +static, VCD off). Prints one line per run: PASS/FAIL, cycles, array passes, bus words,
MACs, utilisation (useful MACs / (64 * cycles)), and the predicted class of the hardware (= the
integer reference on a PASS), of the 4-bit torch model, and the label.

Files: DIR/<model>_img<i>/{<model>.cmd, program.txt, expect.txt, run.log, report.json} and
DIR/report.json (all runs). DIR defaults to hardware/build/compiled/. --no-sim stops after the
assembler (seconds). Simulation runs at about 150-200 cycles per second; --jobs plays several
runs in parallel. CIFAR-10 is read from --data, $W284_CIFAR_ROOT or software/data (the directory
that holds cifar-10-batches-py). Runs on the CPU only.
Static schedule (default): no WAIT bits, cycles = program lines + 2, and the player fails the
run if any idle word is missing; --no-static keeps the assembler's test-only WAIT bits. Shared logic: software/compiler/run.py.
Exit status 1 if any run fails.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")      # CPU only: nothing here needs the GPU
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "software"))

from compiler import models, run  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--model", help="one of: " + ", ".join(list(models.REGISTRY) + list(models.LARGE))
                     + " (comma list allowed; vgg16_sq needs $W284_VGG_CKPT and, to play in Icarus, about a day: use "
                     "--no-sim and the PCIe device, docs/vgg16_full.md)")
    who.add_argument("--all", action="store_true", help="every example model")
    who.add_argument("--m1", action="store_true", help="the M1 squeezed layer against hardware/vectors/out.txt")
    who.add_argument("--c16", action="store_true",
                     help="the 16->16 tiled layer (alpha 3) against hardware/model_export_c16 and vectors_c16")
    ap.add_argument("--mode", default="auto", help="auto, ws or os, or a comma list (default auto)")
    ap.add_argument("--search", action="store_true",
                    help="rank each layer's band plans by the exact cycle estimate (slower compile; "
                         "backend.PLAN_SEARCH)")
    ap.add_argument("--pool-fuse", action="store_true",
                    help="requantize + 2x2 max-pool in one SFU window (REQUANT_POOL, sfu_op 5) where "
                         "every M_c of the output group is >= 0 (backend.SFU_POOL_FUSE)")
    ap.add_argument("--psum-bw", type=int, default=16, help="--m1/--c16 only: psum width (default 16, as out.txt)")
    ap.add_argument("--requant", action="store_true", help="--c16 only: end with requant.json's M, B, S (codes)")
    ap.add_argument("--export", default=str(run.C16_EXPORT), help="--c16 only: export directory (default %(default)s)")
    ap.add_argument("--vectors", default=str(run.C16_VECTORS), help="--c16 only: vectors directory (default %(default)s)")
    ap.add_argument("--image-index", default="0", help="CIFAR-10 test image index, or a comma list (default 0)")
    ap.add_argument("--check", choices=("final", "layer"), default="final",
                    help="final: check the last op's outputs; layer: every code word every layer writes")
    ap.add_argument("--out", default=str(run.DEFAULT_OUT), help="output directory (default %(default)s)")
    ap.add_argument("--rearm", action="store_true",
                    help="compile, assemble and play for a weight re-arm core (rtl/array/mac_tile.v "
                         "weight_rearm = 1: weights reload without a reset); optional configuration")
    ap.add_argument("--no-sim", action="store_true", help="compile and assemble only")
    ap.add_argument("--jobs", type=int, default=1, help="simulations in parallel (default 1)")
    ap.add_argument("--data", default=None, help="directory holding cifar-10-batches-py")
    ap.add_argument("--static", action=argparse.BooleanOptionalAction, default=True,
                    help="static schedule, no WAIT bits (default); --no-static keeps the WAIT bits")
    a = ap.parse_args(argv)

    if a.search:
        from compiler import backend
        backend.PLAN_SEARCH = True
    if a.pool_fuse:
        from compiler import backend
        backend.SFU_POOL_FUSE = True
    run.WEIGHT_REARM = a.rearm
    modes = [m.strip() for m in a.mode.split(",") if m.strip()]
    for m in modes:
        if m not in ("auto", "ws", "os"):
            ap.error("--mode: %r is not auto, ws or os" % m)
    if a.m1:
        from concurrent.futures import ThreadPoolExecutor

        def one(m):
            try:
                rep = run.run_m1(m, Path(a.out) / f"m1_{m}", not a.no_sim, a.psum_bw, a.static)
            except Exception as e:
                rep = dict(model="m1", mode=m, error="%s: %s" % (type(e).__name__, e))
                print("m1 %s ERROR %s" % (m, rep["error"]), flush=True)
                return rep
            print(run.summary_line(rep), flush=True)
            return rep
        with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
            reps = list(ex.map(one, modes))
        bad = [r for r in reps if not run.ok(r)]
        print("%d run(s), %d failed -> %s" % (len(reps), len(bad), Path(a.out) / "m1_<mode>/report.json"))
        return 1 if bad else 0
    if a.c16:
        from concurrent.futures import ThreadPoolExecutor

        def one_c16(m):
            try:
                rep = run.run_c16(m, Path(a.out) / run.c16_dir_name(m, a.requant), not a.no_sim, a.psum_bw,
                                  a.static, a.requant, a.export, a.vectors)
            except Exception as e:
                rep = dict(model="c16", mode=m, requant=a.requant, error="%s: %s" % (type(e).__name__, e))
                print("c16 %s%s ERROR %s" % ("rq " if a.requant else "", m, rep["error"]), flush=True)
                return rep
            print(run.summary_line(rep), flush=True)
            for n in rep["notes"]:
                print("  note: %s" % n, flush=True)
            return rep
        with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
            reps = list(ex.map(one_c16, modes))
        bad = [r for r in reps if not run.ok(r)]
        print("%d run(s), %d failed -> %s" % (len(reps), len(bad),
                                              Path(a.out) / (run.c16_dir_name("<mode>", a.requant) + "/report.json")))
        return 1 if bad else 0
    names = list(models.REGISTRY) if a.all else [n.strip() for n in a.model.split(",") if n.strip()]
    for n in names:
        models.spec(n)                                   # unknown names fail before any work
    images = [int(i) for i in a.image_index.split(",") if i.strip()]
    jobs = [(n, i, m) for n in names for i in images for m in modes]
    reps = run.run_many(jobs, a.check, Path(a.out), not a.no_sim, a.data, a.jobs,
                        log=lambda s: print(s, flush=True), static=a.static)
    bad = [r for r in reps if not run.ok(r)]
    print("%d run(s), %d failed -> %s" % (len(reps), len(bad), Path(a.out) / "report.json"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
