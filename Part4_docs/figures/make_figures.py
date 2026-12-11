#!/usr/bin/env python3
"""Regenerate the final-report charts (Part4_docs/figures/*.pdf).

    python Part4_docs/figures/make_figures.py        # needs numpy and matplotlib

Numbers come from docs/results.md and the files named next to each figure.
The per-layer multicore figure reads layers_ncore.json, which holds the per-layer
cycle lines printed by tools/ncore_network.py --model vgg16_sq --n 1 and --n 8.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# Reference categorical slots 1-3 (validated light-mode order) and text inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "axes.labelsize": 7.5,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
W = 3.4  # IEEE column width in inches, a little under 3.5 for the bbox pad


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(HERE / name)
    plt.close(fig)


def fig_requant():
    """docs/results.md, integer requantization sweep (software/final/requant_sweep.txt)."""
    m = [8, 10, 12, 14, 16, 20]
    tile = [98.80, 99.06, 99.24, 99.25, 99.36, 99.52]
    chan = [99.21, 99.20, 99.31, 99.44, 99.66, 100.00]
    fig, ax = plt.subplots(figsize=(W, 1.75))
    ax.plot(m, chan, color=ORANGE, lw=2, marker="s", ms=4, label="Per-channel shift")
    ax.plot(m, tile, color=BLUE, lw=2, marker="o", ms=4, label="One shift per 8-channel tile")
    ax.plot([16], [99.36], marker="o", ms=9, mfc="none", mec=INK, mew=1)
    ax.annotate("hardware: 16-bit M,\none shift per tile", (16, 99.36), xytext=(16.9, 98.9),
                fontsize=6.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xticks(m)
    ax.set_xlabel("Requantization multiplier M width (bits)")
    ax.set_ylabel("Same prediction as\nfloat model (%)")
    ax.set_ylim(98.6, 100.1)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88))
    ax.text(8, 99.98, "Top-1 accuracy stays 95.62-95.81% at every width", fontsize=6.5, color=INK2, va="top")
    grid(ax)
    save(fig, "fig_requant.pdf")


def _bars(ax, labels, a, b, la, lb, fmt="{:,}"):
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2 - 0.01, a, w, color=BLUE, label=la, edgecolor="white", linewidth=0.8)
    ax.bar(x + w / 2 + 0.01, b, w, color=ORANGE, label=lb, edgecolor="white", linewidth=0.8, hatch="////")
    ax.set_xticks(x, labels)
    return x, w


def fig_wsos():
    """docs/results.md, WS and OS cycle counts (tools/cycle_breakdown.py --static)."""
    labels = ["8→8\ncourse flow", "16→16\ncourse flow", "8→8\ncompiled", "16→16\ncompiled"]
    ws = [778, 2925, 646, 2454]
    os_ = [589, 1861, 564, 1812]
    fig, ax = plt.subplots(figsize=(W, 1.85))
    x, w = _bars(ax, labels, ws, os_, "Weight stationary", "Output stationary")
    for xi, a, b in zip(x, ws, os_):
        ax.text(xi, max(a, b) + 90, "%.2f×" % (a / b), ha="center", fontsize=6.5, color=INK)
    ax.set_ylabel("Cycles for one layer")
    ax.set_ylim(0, 3400)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    grid(ax)
    save(fig, "fig_wsos.pdf")


def fig_breakdown():
    """docs/results.md, sequential schedule breakdown (phases do not overlap there)."""
    progs = ["WS 8→8", "OS 8→8", "WS 16→16", "OS 16→16"]
    cats = ["Activation load", "Weight preload", "Array compute", "Drain + psum store", "SFU",
            "Control + waits"]
    cols = [BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac", "#008a17"]  # palette slots 1-6 in order
    v = np.array([[108, 171, 666, 648, 192, 173],
                  [216, 0, 444, 50, 64, 75],
                  [360, 684, 2664, 2592, 672, 659],
                  [576, 0, 1764, 100, 128, 203]], float)
    fig, ax = plt.subplots(figsize=(W, 1.6))
    y = np.arange(len(progs))[::-1]
    left = np.zeros(len(progs))
    for k, (c, col) in enumerate(zip(cats, cols)):
        ax.barh(y, v[:, k], 0.6, left=left, color=col, edgecolor="white", linewidth=0.8, label=c)
        left += v[:, k]
    for yi, t in zip(y, left):
        ax.text(t + 80, yi, f"{int(t):,}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(y, progs)
    ax.set_xlabel("Cycles (earlier sequential schedule)")
    ax.set_xlim(0, 8600)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, columnspacing=0.8, handlelength=1.2)
    grid(ax, "x")
    save(fig, "fig_breakdown.pdf")


def fig_compiled():
    """docs/results.md, compiled example models (hardware/compiled/RESULTS*.md)."""
    names = ["lenet16", "lenet32", "mlp", "bottleneck"]
    ws = [24788, 126780, 28436, 23954]
    auto = [19101, 104086, 20791, 18267]
    sp = [a / b for a, b in zip(ws, auto)]
    fig, ax = plt.subplots(figsize=(W, 1.2))
    y = np.arange(len(names))[::-1]
    ax.barh(y, [s - 1 for s in sp], 0.55, left=1, color=BLUE)
    ax.axvline(1, color=INK2, lw=0.6)
    for yi, s, a, b in zip(y, sp, ws, auto):
        ax.text(s + 0.01, yi, "%.2f×  (%s → %s cycles)" % (s, f"{a:,}", f"{b:,}"),
                va="center", fontsize=6.5, color=INK)
    ax.set_yticks(y, names)
    ax.set_xlim(1.0, 1.75)
    ax.set_xlabel("Speedup of per-layer WS/OS choice over WS only")
    grid(ax, "x")
    save(fig, "fig_compiled.pdf")


def fig_scaling():
    """docs/results.md, N cores on one control stream (tools/ncore_network.py)."""
    n = [1, 2, 4, 6, 8]
    cyc = [11262153, 5653311, 2846869, 2186984, 1439622]
    sp = [cyc[0] / c for c in cyc]
    fig, ax = plt.subplots(figsize=(W, 1.75))
    ax.plot([1, 8], [1, 8], color=INK2, lw=1, ls="--")
    ax.text(5.0, 6.5, "ideal (N×)", color=INK2, fontsize=6.5)
    ax.plot(n, sp, color=BLUE, lw=2, marker="o", ms=4.5)
    for ni, s in zip(n, sp):
        ax.text(ni + 0.15, s - 0.55, "%.2f×" % s, fontsize=6.5, color=INK)
    ax.set_xticks(n)
    ax.set_yticks([1, 2, 4, 6, 8])
    ax.set_xlabel("Cores sharing one control stream")
    ax.set_ylabel("Speedup per image")
    ax.set_xlim(0.7, 8.6)
    ax.set_ylim(0, 8.6)
    grid(ax)
    save(fig, "fig_scaling.pdf")


def fig_layers():
    """Per-layer cycles, 1 vs 8 cores (layers_ncore.json from tools/ncore_network.py)."""
    p = HERE / "layers_ncore.json"
    if not p.exists():
        print("skip fig_layers: no", p.name)
        return
    d = json.loads(p.read_text())
    names = [r["layer"] for r in d["layers"]]
    c1 = np.array([r["n1"] for r in d["layers"]], float)
    c8 = np.array([r["n8"] for r in d["layers"]], float)
    fig, ax = plt.subplots(figsize=(W, 2.1))
    x = np.arange(len(names))
    ax.bar(x - 0.2, c1 / 1e6, 0.38, color=BLUE, label="1 core", edgecolor="white", linewidth=0.6)
    ax.bar(x + 0.2, c8 / 1e6, 0.38, color=ORANGE, label="8 cores", edgecolor="white", linewidth=0.6, hatch="////")
    for xi, a, b in zip(x, c1, c8):
        ax.text(xi, a / 1e6 + 0.03, "%.1f×" % (a / b), ha="center", fontsize=6.5, color=INK, rotation=90, va="bottom")
    ax.set_xticks(x, d.get("labels", names))
    ax.set_ylabel("Cycles (millions)")
    ax.set_xlabel(d.get("xlabel", "Layer"))
    ax.set_ylim(0, max(c1) / 1e6 * 1.38)
    ax.legend(loc="upper right")
    grid(ax)
    save(fig, "fig_layers.pdf")


def fig_deltas():
    """Delta histograms from Part2_Diff_Processing/sim/X0..X3.txt."""
    X = [np.loadtxt(ROOT / ("Part2_Diff_Processing/sim/X%d.txt" % i), dtype=int) for i in range(4)]
    ref = np.concatenate([X[i] - X[0] for i in (1, 2, 3)])
    prev = np.concatenate([X[i] - X[i - 1] for i in (1, 2, 3)])
    edges = np.arange(-15.5, 15.5, 1)
    fig, ax = plt.subplots(figsize=(W, 1.75))
    ax.axvspan(-8.5, 7.5, color="#f2f2f2", zorder=0)
    ax.text(-8.2, 0.97, "signed 4-bit\nrange [−8, 7]", fontsize=6.5, color=INK2, va="top",
            transform=ax.get_xaxis_transform())
    h_ref, _ = np.histogram(ref, edges)
    h_prev, _ = np.histogram(prev, edges)
    c = (edges[:-1] + edges[1:]) / 2
    ax.bar(c - 0.21, 100 * h_ref / len(ref), 0.4, color=BLUE, label=r"$X_i - X_0$ (used, 0% clipped)")
    ax.bar(c + 0.21, 100 * h_prev / len(prev), 0.4, color=ORANGE, hatch="////", edgecolor="white", linewidth=0.5,
           label=r"$X_i - X_{i-1}$ (3.6% clipped)")
    ax.set_xlabel("Pixel difference")
    ax.set_ylabel("Share of values (%)")
    ax.set_xlim(-15.5, 14.5)
    ax.set_xticks([-14, -8, -4, 0, 4, 7, 13])
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, columnspacing=1.0, handlelength=1.5)
    grid(ax)
    save(fig, "fig_deltas.pdf")


def fig_video():
    """docs/results.md, differential video cycles (make regress-static FULL_VIDEO=1)."""
    labels = ["Tight static\n(submitted)", "Tight static\nwith gather", "Earlier\nsequential"]
    conv = [65857, 42817, 201372]
    diff = [46069, 31669, 132028]
    fig, ax = plt.subplots(figsize=(W, 1.7))
    x, w = _bars(ax, labels, [c / 1e3 for c in conv], [d / 1e3 for d in diff], "Conventional (2 nibble passes/frame)",
                 r"Differential ($Y_0$ reuse + signed $\Delta X$)")
    for xi, a, b in zip(x, conv, diff):
        ax.text(xi, a / 1e3 + 4, "−%.1f%%" % (100 * (a - b) / a), ha="center", fontsize=6.5, color=INK)
    ax.set_ylabel("Cycles, four frames (thousands)")
    ax.set_ylim(0, 235)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1)
    grid(ax)
    save(fig, "fig_video.pdf")


if __name__ == "__main__":
    for f in (fig_requant, fig_wsos, fig_breakdown, fig_compiled, fig_scaling, fig_layers, fig_deltas, fig_video):
        f()
