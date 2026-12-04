#!/usr/bin/env python3
"""Modelled hardware time per image of the example models under several PCIe links
(pcie/docs/device.md 7), from the Verilated device model (SimTransport).

    python pcie/python/tools/link_table.py [--check none|final|layer] [--clk-hz 74e6]
                                           [--models mlp,lenet16,bottleneck,lenet32]
                                           [--links gen1x1,gen1x4,gen3x1,gen4x1,gen4x4,none]
                                           [--data DIR] [--image 0] [--out FILE.md]

`make -C pcie/python link-table` runs it. Each model is compiled once and one image (CIFAR-10
test image --image, or fixed pseudo-random input codes without --data) runs as one job on a
fresh device per link. Per link: modelled ms per image (JOB_CLOCKS / CLK_HZ) and images/s
(1 / that: back-to-back images, the host's time between jobs not modelled). Checks that the
results are byte-identical under every link. Prints a Markdown table (and writes it to --out).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))           # the source tree's welsi (or an installed one)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import welsi  # noqa: E402
from welsi import data, hw  # noqa: E402
from welsi.transport import SimTransport  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", default="none", choices=("none", "final", "layer"))
    ap.add_argument("--clk-hz", type=float, default=hw.CLK_HZ_DEFAULT)
    ap.add_argument("--models", default="mlp,lenet16,bottleneck,lenet32")
    ap.add_argument("--links", default="gen1x1,gen1x4,gen3x1,gen4x1,gen4x4,none")
    ap.add_argument("--data", default=None, help="directory holding cifar-10-batches-py (default: random codes)")
    ap.add_argument("--image", type=int, default=0)
    ap.add_argument("--lib", default=None, help="libwelsidev.so (default: as welsi.open finds it)")
    ap.add_argument("--out", default=None, help="also write the Markdown table here")
    a = ap.parse_args(argv)
    links = [hw.parse_link(x) for x in a.links.split(",")]
    hz = int(a.clk_hz + 0.5)
    xs = data.cifar_test(a.data)[0] if a.data else None

    rows, ok = [], True
    t0 = time.perf_counter()
    for name in a.models.split(","):
        model, shape, prep = data.load_model(name)
        cm = welsi.compile(model, shape, check=a.check, name=name)
        if xs is not None:
            cmds = cm.commands_for(prep(torch.from_numpy(xs[a.image:a.image + 1].copy())))
        else:
            rng = np.random.default_rng(284)
            lo = -8 if cm.graph.input.signed else 0
            cmds = cm.commands_for_codes(rng.integers(lo, lo + 16, size=cm.graph.input.shape))
        ref, cells = None, []
        for g, w in links:
            with SimTransport(a.lib, link=(g, w), clk_hz=hz) as t:
                res, st = t.run(cmds)
            if ref is None:
                ref = res.tobytes()
            elif res.tobytes() != ref:
                ok = False
                print("RESULTS DIFFER: %s under %s" % (name, hw.link_name(g, w)), file=sys.stderr)
            cells.append(st)
        rows.append((name, len(cmds), cm.build.enc.n_results, cells))
        print("%s: %d entries, %d results: %s" % (name, len(cmds), cm.build.enc.n_results, "  ".join(
            "%s %d clk" % (hw.link_name(g, w), st.job_clocks) for (g, w), st in zip(links, cells))), file=sys.stderr)

    head = ["model", "cycles"] + ["%s ms (img/s)" % ("no limit" if g == 0 else "Gen%d x%d" % (g, w)) for g, w in links]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---:" if i else "---" for i in range(len(head))) + "|"]
    for name, n, nres, cells in rows:
        lines.append("| `%s` | %s | " % (name, format(n, ",")) + " | ".join(
            "%.3f (%s)" % (1e3 * st.hw_time, format(round(1 / st.hw_time), ",")) for st in cells) + " |")
    caption = ("check=%s, %.0f MHz, one image per job; cycles = core clocks = command entries; "
               "ms = JOB_CLOCKS / CLK_HZ (modelled hardware time); results byte-identical under every link: %s"
               % (a.check, hz / 1e6, "yes" if ok else "NO"))
    table = "\n".join(lines) + "\n\n" + caption + "\n"
    print(table)
    print("(%.1f s)" % (time.perf_counter() - t0), file=sys.stderr)
    if a.out:
        Path(a.out).write_text(table)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
