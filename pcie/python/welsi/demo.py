"""python -m welsi.demo: classify CIFAR-10 test images with a trained example model on the WELSI
device, through welsi.compile, and check everything against the integer reference.

    python -m welsi.demo --model lenet16 --images 0:8 [--check layer|final|none] [--data DIR]
                         [--device /dev/welsi0|sim|LIB.so] [--checkpoint FILE] [--mode auto|ws|os]

Per image: label, device prediction, 4-bit torch prediction, whether the device logits are
bit-identical to reference.logits and every checked value equals reference.run, core cycles and
three times: "hw ms", the modelled hardware time of the device run (JOB_CLOCKS / CLK_HZ: the
bus clocks the device was busy at its clock, over the modelled PCIe link, device.md 7), "sim
ms", the wall time of the device call here (Verilator simulation, plus QEMU in the guest: NOT
hardware time), and "py ms", the host Python around it. Exit status 1 on any mismatch (a checked value, or logits that differ from the reference),
0 otherwise. A device prediction that differs from the 4-bit torch model's is reported but is not a
device error (the integer pipeline matches torch on 99.98-100% of images, compiler README).
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import torch

from . import __version__, data
from ._compiler import modules
from .runtime import compile as welsi_compile
from .transport import open as open_device

CLS = data.CLASSES


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m welsi.demo", description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="lenet16", choices=data.MODELS + data.LARGE)
    ap.add_argument("--images", default="0:8", help="test-set indices: 0:8, 5, 0,3,9, 0:100:10")
    ap.add_argument("--check", default="final", choices=("final", "layer", "none"))
    ap.add_argument("--data", default=None, help="directory holding cifar-10-batches-py")
    ap.add_argument("--device", default=None, help="/dev/welsi0, sim, or a libwelsidev.so (default: welsi.open())")
    ap.add_argument("--checkpoint", default=None, help="checkpoint file (default: the packaged one)")
    ap.add_argument("--mode", default="auto", choices=("auto", "ws", "os"))
    ap.add_argument("--link", default=None, help="simulator only: modelled PCIe link, gen4x4 (default), gen1x1, none ...")
    ap.add_argument("--clk-hz", type=float, default=None, help="simulator only: bus clock (default 74e6)")
    a = ap.parse_args(argv)

    m = modules()
    t0 = time.perf_counter()
    dev = open_device(a.device, link=a.link, clk_hz=a.clk_hz)
    info = dev.info()
    xs, ys = data.cifar_test(a.data)
    idx = data.parse_range(a.images, len(xs))
    model, shape, prep = data.load_model(a.model, a.checkpoint)
    t1 = time.perf_counter()
    cm = welsi_compile(model, shape, device=dev, check=a.check, mode=a.mode, name=a.model, on_mismatch="record")
    t2 = time.perf_counter()
    s = cm.summary()
    hz = info.get("clk_hz")
    print("welsi %s  device: %s %s (psum_bw %s%s)" % (
        __version__, info.get("transport"), info.get("path"), info.get("psum_bw"),
        ", irq " + info["irq_mode"] if "irq_mode" in info else ""))
    print("modelled hardware: clock %s, link %s" % ("%.3f MHz" % (hz / 1e6) if hz else "?", info.get("link")))
    print("model %s %s: %s, check=%s, %d entries, %d captures %s, %d input words; compile %.2f s (load %.2f s)"
          % (a.model, shape, "/".join(x.upper() for x in s["modes"] or []), a.check, s["entries"], s["captures"],
             {k: v for k, v in s["capture_kinds"].items() if v}, s["input_words"], t2 - t1, t1 - t0))
    print("hw ms = modelled hardware time of the device run (job_clocks / clk_hz); "
          "sim ms = wall time of the simulated device call (not hardware time); py ms = host Python")
    print("%5s  %-10s  %-10s  %-10s  %-6s  %9s  %8s  %8s  %6s  %8s  %8s" % (
        "image", "label", "device", "torch4b", "ref", "checks", "cycles", "hw ms", "duty", "sim ms", "py ms"))
    n_bad = n_correct = n_same = 0
    cycles = set()
    dev_t = py_t = 0.0
    hw_t, hw_known = 0.0, True
    for i in idx:
        x = prep(torch.from_numpy(xs[i:i + 1].copy()))
        tt = time.perf_counter()
        logits = cm(x)
        total = time.perf_counter() - tt
        st = cm.last_stats
        with torch.no_grad():
            pt = int(model(x)[0].argmax())
        codes = m.frontend.input_codes(model, x)
        ref_logits = m.reference.logits(cm.graph, m.reference.run(cm.graph, codes, psum_bw=cm.psum_bw))
        exact = np.array_equal(logits.numpy(), ref_logits)
        ok = exact and not st["mismatches"]
        pd = int(logits[0].argmax())
        n_bad += not ok
        n_correct += pd == int(ys[i])
        n_same += pd == pt
        cycles.update(st["cycles"])
        dev_t += st["device_wall"]
        py_t += total - st["device_wall"]
        p0 = st["per_image"][0]
        if p0.get("hw_time") is None:
            hw_known = False
        else:
            hw_t += p0["hw_time"]
        print("%5d  %-10s  %-10s  %-10s  %-6s  %9s  %8d  %8s  %6s  %8.1f  %8.1f%s" % (
            i, CLS[ys[i]], CLS[pd], CLS[pt], "match" if ok else "DIFF",
            "%d/%d" % (st["checked"] - len(st["mismatches"]), st["checked"]) if a.check != "none" else "-",
            st["cycles"][0], "%.3f" % (1e3 * p0["hw_time"]) if p0.get("hw_time") is not None else "-",
            "%.0f%%" % (100 * p0["duty"]) if p0.get("duty") is not None else "-",
            1e3 * st["device_wall"], 1e3 * (total - st["device_wall"]),
            "" if pd == pt else "   (device != torch)"))
        for mm in st["mismatches"][:3]:
            print("      mismatch:", mm)
    n = len(idx)
    if hw_known and hw_t > 0:
        hw_txt = "modelled hw %.3f ms/image = %.0f images/s (%s, %s)" % (
            1e3 * hw_t / n, n / hw_t, info.get("link"), "%.0f MHz" % (hz / 1e6) if hz else "?")
    else:
        hw_txt = "modelled hw time not reported"
    print("summary: %s %s on %s, %d images: %d/%d integer-reference match, %d/%d device = 4-bit torch, "
          "%d/%d correct; cycles/image %s; %s; simulation %.1f ms/image, python %.1f ms/image; %s"
          % (a.model, a.check, info.get("transport"), n, n - n_bad, n, n_same, n, n_correct, n,
             "/".join(str(c) for c in sorted(cycles)), hw_txt, 1e3 * dev_t / max(n, 1), 1e3 * py_t / max(n, 1),
             "PASS" if n_bad == 0 else "FAIL"))
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
