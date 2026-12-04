"""End-to-end driver: trained example model + CIFAR-10 test image -> RTL simulation. OWNER: integration.

    from compiler import run
    rep = run.run_model("lenet16", image_index=0, check="final", out="hardware/build/compiled/lenet16_img0")
    print(run.summary_line(rep))

Steps (run_model): load the trained model (models.load), take CIFAR-10 test image i, host-quantize
it (frontend.input_codes), lower it (frontend.from_torch), run the bit-exact integer reference
(reference.run, psum_bw 24), compile (backend.compile_graph), write the command file, assemble it
(tools/assemble_prog.py --psum-bw 24 --static), play it on the RTL (`make prog` with core_prog_tb
+static, VCD off), parse PASS/FAIL and the cycle count, and compute the host logits from the
reference raw sums.

Static schedule (default, static=True): the program has no WAIT bits, so its cycle count is its
line count (+ the player's 2 trailing idle cycles); the player's +static check fails it if any
idle word is missing (README.md "Static schedule"). A static run passes only if the player passes,
it played no wait cycle and cycles == program lines + 2 (report key static_ok). static=False keeps
the assembler's test-only WAIT bits (the cycle count is the same).
The RTL checks the final raw sums word for word against the reference (sfp_out, ACC_RAW), so on a
PASS the logits of the hardware are exactly the reference logits.

The CLI is tools/compile_model.py. Everything here runs on the CPU (torch only for the model's own
4-bit prediction).
"""
from __future__ import annotations

import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import backend, frontend, models, reference
from .ir import Conv, Graph, HwConfig, Requant, Tensor

ROOT = Path(__file__).resolve().parents[2]
HW_DIR = ROOT / "hardware"
ASM = ROOT / "tools" / "assemble_prog.py"
DEFAULT_OUT = HW_DIR / "build" / "compiled"
CIFAR_CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


# ----------------------------------------------------------------------------- data
def data_root(root=None) -> Path:
    """Directory holding cifar-10-batches-py: `root`, else $W284_CIFAR_ROOT, else software/data."""
    if root is None:
        root = os.environ.get("W284_CIFAR_ROOT")
    if root is None:
        from qvgg.data import DATA_ROOT
        root = DATA_ROOT
    return Path(root)


def cifar_test(root=None) -> tuple[np.ndarray, np.ndarray]:
    """CIFAR-10 test set: uint8 [10000, 3, 32, 32] and int64 labels. Reads the python pickle
    directly (no torchvision, never downloads)."""
    f = data_root(root) / "cifar-10-batches-py" / "test_batch"
    if not f.is_file():
        raise FileNotFoundError(f"{f} not found: set --data / W284_CIFAR_ROOT to the directory that holds "
                                "cifar-10-batches-py (software/reproduce.sh downloads it to software/data)")
    with open(f, "rb") as fh:
        d = pickle.load(fh, encoding="bytes")
    x = np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
    return x, np.asarray(d[b"labels"], dtype=np.int64)


# ----------------------------------------------------------------------------- compile
def compile_model(name: str, image_index: int = 0, check: str = "final", data=None,
                  hw: HwConfig | None = None, mode: str = "auto") -> dict:
    """Everything up to the program: {'graph', 'x', 'ref', 'prog', 'info'} (info is JSON-able)."""
    hw = hw if hw is not None else hw_default()
    t0 = time.time()
    sp = models.spec(name)
    model = models.load(name)
    xs, ys = cifar_test(data)
    if not 0 <= image_index < len(xs):
        raise IndexError(f"image index {image_index} outside the test set (0..{len(xs) - 1})")
    x_u8 = torch.from_numpy(xs[image_index:image_index + 1].copy())
    x_f = models.prepare(sp, x_u8)
    with torch.no_grad():
        torch_logits = model(x_f)[0].double().numpy()
    codes = frontend.input_codes(model, x_f)[0]
    g = frontend.from_torch(model, sp.input_shape, name, hw)
    ref = reference.run(g, codes, psum_bw=hw.psum_bw)
    logits = reference.logits(g, ref)
    prog = backend.compile_graph(g, codes, ref, hw, check=check, mode=mode)
    est = frontend.array_passes(g, hw)
    st = prog.stats
    label = int(ys[image_index])
    info = dict(
        model=name, image_index=image_index, check=check, mode=mode, modes=st["modes"],
        est_cycles=st["est_cycles"], psum_bw=prog.psum_bw,
        label=label, label_name=CIFAR_CLASSES[label],
        pred_reference=int(np.argmax(logits)), pred_torch=int(np.argmax(torch_logits)),
        logits_reference=[float(v) for v in logits], logits_torch=[float(v) for v in torch_logits],
        final_raw_sums=[int(v) for v in np.asarray(ref[prog.final_output]).reshape(-1)],
        input_signed=bool(g.input.signed), input_shape=list(sp.input_shape),
        ops=[dict(name=op.name, kind=type(op).__name__, inp=list(g.tensor(op.inp).shape),
                  out=list(g.tensor(op.out).shape)) for op in g.ops],
        array_passes=st["array_passes"], array_passes_estimate=sum(r["passes"] for r in est),
        bus_words=st["bus_words"], macs=st["macs"], macs_estimate=sum(r["macs"] for r in est),
        stats={k: v for k, v in st.items() if k != "layers"}, layers=st["layers"],
        compile_seconds=round(time.time() - t0, 2),
    )
    return dict(graph=g, x=codes, ref=ref, prog=prog, info=info)


# Optional core configuration (rtl/array/mac_tile.v weight_rearm = 1, weights reload without a
# reset): compile_model.py --rearm sets it. Programs are then estimated and assembled for such a
# core (assemble_prog.py --rearm) and played on a -DWEIGHT_REARM=1 build of core_prog_tb.
WEIGHT_REARM = False


def hw_default(**kw) -> HwConfig:
    return HwConfig(weight_rearm=WEIGHT_REARM, **kw)


def assemble(cmd_path: Path, out_dir: Path, psum_bw: int = 24, static: bool = True) -> str:
    r = subprocess.run([sys.executable, str(ASM), str(cmd_path), "--out", str(out_dir), "--psum-bw", str(psum_bw)]
                       + (["--static"] if static else []) + (["--rearm"] if WEIGHT_REARM else []),
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"assemble_prog.py failed on {cmd_path}:\n{r.stdout}{r.stderr}")
    return r.stdout.strip()


# ----------------------------------------------------------------------------- simulate
_RE = {
    "cycles": r"^cycles (\d+) \(wait cycles (\d+)\)\s+checks (\d+)\s+mismatches (\d+)",
    "timeouts": r"timeouts (\d+)",
    "macs": r"^useful MACs (\d+)",
    "lines": r"^program lines (\d+)",
    "static": r"^static schedule check \(\+static\): (\d+) quiet points and (\d+) ofifo reads checked",
}


def parse_log(log: str) -> dict:
    res = {"pass": "TB_PASS core_prog_tb" in log, "cycles": None, "wait_cycles": None, "checks": None,
           "mismatches": None, "timeouts": None, "tb_macs": None, "program_lines": None,
           "static_checked": None}
    m = re.search(_RE["cycles"], log, re.M)
    if m:
        res.update(cycles=int(m.group(1)), wait_cycles=int(m.group(2)), checks=int(m.group(3)),
                   mismatches=int(m.group(4)))
    m = re.search(_RE["timeouts"], log)
    res["timeouts"] = int(m.group(1)) if m else None
    m = re.search(_RE["macs"], log, re.M)
    res["tb_macs"] = int(m.group(1)) if m else None
    m = re.search(_RE["lines"], log, re.M)
    res["program_lines"] = int(m.group(1)) if m else None
    m = re.search(_RE["static"], log, re.M)
    res["static_checked"] = dict(quiet=int(m.group(1)), ofifo_rd=int(m.group(2))) if m else None
    res["errors"] = [l for l in log.splitlines() if re.match(r"\s*(MISMATCH|TIMEOUT|ERROR|FATAL)", l)][:10]
    return res


def simulate(run_dir: Path, psum_bw: int = 24, static: bool = True) -> dict:
    """Play run_dir/program.txt + expect.txt with core_prog_tb (`make prog`, VCD off; +static
    checks the static schedule)."""
    run_dir = Path(run_dir).resolve()
    vvp = run_dir / "vvp_nodump.sh"                 # `-none`: no VCD (long runs make GBs of it)
    vvp.write_text('#!/bin/sh\nexec vvp "$@" -none\n')
    vvp.chmod(0o755)
    t0 = time.time()
    r = subprocess.run(["make", "-s", "prog", "DIR=%s" % run_dir, "BUILD=%s" % (run_dir / "bin"),
                        "VVP=%s" % vvp, "DEFS=-Pcore_prog_tb.psum_bw=%d%s" % (
                            psum_bw, " -DWEIGHT_REARM=1" if WEIGHT_REARM else ""),
                        "PLUSARGS=%s" % ("+static" if static else "")],
                       cwd=HW_DIR, capture_output=True, text=True)
    wall = time.time() - t0
    log = r.stdout + r.stderr
    (run_dir / "run.log").write_text(log)
    shutil.rmtree(run_dir / "bin", ignore_errors=True)
    res = parse_log(log)
    res["sim_seconds"] = round(wall, 1)
    if static:
        res["static_ok"] = bool(res["pass"] and res["wait_cycles"] == 0 and res["static_checked"] is not None
                                and res["cycles"] == res["program_lines"] + 2)
    return res


# ----------------------------------------------------------------------------- driver
def run_dir_for(out, name: str, image_index: int, mode: str = "auto") -> Path:
    """out/<name>_img<i> for the default mode 'auto', out/<name>_<mode>_img<i> otherwise."""
    return Path(out) / (f"{name}_img{image_index}" if mode == "auto" else f"{name}_{mode}_img{image_index}")


def run_model(name: str, image_index: int = 0, check: str = "final", out=None, sim: bool = True,
              data=None, hw: HwConfig | None = None, static: bool = True, mode: str = "auto") -> dict:
    """Compile (and unless sim=False, simulate) one model on one test image. Writes
    out/<name>.cmd, program.txt, expect.txt, run.log and report.json; returns the report."""
    hw = hw if hw is not None else hw_default()
    out = Path(out) if out is not None else run_dir_for(DEFAULT_OUT, name, image_index, mode)
    out.mkdir(parents=True, exist_ok=True)
    c = compile_model(name, image_index, check, data, hw, mode)
    rep = c["info"]
    cmd = out / f"{name}.cmd"
    backend.write_cmd(c["prog"], str(cmd))
    rep["assemble"] = assemble(cmd, out, c["prog"].psum_bw, static)
    rep["static"] = static
    rep["weight_rearm"] = WEIGHT_REARM
    rep["dir"] = str(out)
    rep["simulated"] = sim
    if sim:
        s = simulate(out, c["prog"].psum_bw, static)
        rep.update(s)
        if s["cycles"]:
            rep["utilization"] = rep["macs"] / (hw.rows * hw.cols * s["cycles"])
        # a PASS means the final raw sums matched the reference word for word, so the
        # hardware's logits are the reference logits
        rep["pred_hw"] = rep["pred_reference"] if s["pass"] else None
    (out / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep


def summary_line(rep: dict) -> str:
    if rep.get("model") == "m1":
        return m1_summary_line(rep)
    if rep.get("model") == "c16":
        return c16_summary_line(rep)
    cls = lambda k: "-" if rep.get(k) is None else "%d %s" % (rep[k], CIFAR_CLASSES[rep[k]])
    head = "%-10s img %-5d %-5s %-4s %s" % (rep["model"], rep["image_index"], rep["check"], rep.get("mode", "ws"),
                                            "/".join(m.upper() for m in rep.get("modes", [])))
    if not rep.get("simulated"):
        status = "COMPILED"
        perf = ""
    else:
        status = "PASS" if ok(rep) else "FAIL"
        util = rep.get("utilization")
        if rep.get("static"):
            sched = "lines %s, static %s" % (rep.get("program_lines"), "ok" if rep.get("static_ok") else "FAIL")
        else:
            sched = "wait %s" % rep["wait_cycles"]
        perf = " cycles %s (%s) util %s sim %ss checks %s" % (
            rep["cycles"], sched, "-" if util is None else "%.2f%%" % (100 * util),
            rep["sim_seconds"], rep["checks"])
    return ("%s %-8s est %s passes %d bus %d MACs %d%s | pred hw %s, ref %s, torch %s, label %s" % (
        head, status, rep.get("est_cycles", "-"), rep["array_passes"], rep["bus_words"], rep["macs"], perf,
        cls("pred_hw"), cls("pred_reference"), cls("pred_torch"), cls("label")))


def run_many(jobs_list: list[tuple], check: str = "final", out=None, sim: bool = True,
             data=None, jobs: int = 1, log=print, static: bool = True, mode: str = "auto") -> list[dict]:
    """Several (model, image) or (model, image, mode) runs, simulated up to `jobs` in parallel.
    Results land in out/<model>[_<mode>]_img<i>/ and the list in out/report.json."""
    from concurrent.futures import ThreadPoolExecutor
    out = Path(out) if out is not None else DEFAULT_OUT

    def one(job):
        name, idx, m = (tuple(job) + (mode,))[:3]
        try:
            rep = run_model(name, idx, check, run_dir_for(out, name, idx, m), sim, data, static=static, mode=m)
        except Exception as e:            # report and carry on with the other models
            rep = dict(model=name, image_index=idx, check=check, mode=m, error="%s: %s" % (type(e).__name__, e))
            log("%-10s img %-5d %-4s ERROR %s" % (name, idx, m, rep["error"]))
            return rep
        log(summary_line(rep))
        return rep

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        reps = list(ex.map(one, jobs_list))
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(reps, indent=1) + "\n")
    return reps


def ok(rep: dict) -> bool:
    if "error" in rep:
        return False
    if not rep.get("simulated"):
        return True
    return (bool(rep.get("pass")) and (not rep.get("static") or bool(rep.get("static_ok")))
            and rep.get("m1_match", True) and rep.get("c16_match", True))


# ----------------------------------------------------------------------------- M1 (milestone M2 criterion)
M1_EXPORT = HW_DIR / "model_export"
M1_VECTORS = HW_DIR / "vectors"
M1_LAYER = "features.27"


def m1_graph(export=M1_EXPORT) -> tuple[Graph, np.ndarray]:
    """The squeezed VGG layer of M1 (features[27]: 8 -> 8, 3x3, padding 1, 4x4 output) as a
    one-op graph on the exported input codes: a Conv with no requant and relu=True, so its
    output is ReLU of the raw sums (ACC_RELU), as hardware/vectors/out.txt."""
    x = np.load(Path(export) / "x_int.npy").astype(np.int64)            # [8, 4, 4], codes 0..15
    w = np.load(Path(export) / "w_int.npy").astype(np.int64)            # [8, 8, 3, 3], -8..7
    inp = Tensor("input", tuple(int(v) for v in x.shape), signed=False)
    op = Conv(M1_LAYER, "input", M1_LAYER, w, stride=1, padding=1, requant=None, relu=True)
    out = Tensor(M1_LAYER, (int(w.shape[0]), int(x.shape[1]), int(x.shape[2])))
    return Graph("m1_squeezed", inp, [op], {"input": inp, M1_LAYER: out}), x


def m1_out_words(vectors=M1_VECTORS) -> list[int]:
    """The 16 data words of out.txt (one per output pixel y*4+x, binary, lane 7 first)."""
    lines = (Path(vectors) / "out.txt").read_text().split()
    return [int(l, 2) for l in lines if l and not l.startswith("#")]


def m1_expected(vectors=M1_VECTORS, bits: int = 16, shape=(8, 4, 4)) -> np.ndarray:
    """out.txt as int64 [C, H, W]: line p = output pixel (p // W, p % W), lane c = channel c."""
    c, h, w = shape
    out = np.zeros(shape, dtype=np.int64)
    words = m1_out_words(vectors)
    if len(words) != h * w:
        raise ValueError("out.txt has %d words, expected %d" % (len(words), h * w))
    for p, word in enumerate(words):
        for ch in range(c):
            v = (word >> (bits * ch)) & ((1 << bits) - 1)
            out[ch, p // w, p % w] = v - (1 << bits) if v >> (bits - 1) else v
    return out


def compile_m1(mode: str = "auto", psum_bw: int = 16, check: str = "final") -> dict:
    """Compile M1 and prove, before any simulation, that the program checks exactly out.txt:
    the reference equals out.txt (and model_export/psum_relu_int.npy), and the program's sfp_out
    expectations, in output-pixel order, are the out.txt words (bit for bit at psum_bw 16)."""
    g, x = m1_graph()
    hw = hw_default(psum_bw=psum_bw)
    ref = reference.run(g, x, psum_bw=psum_bw)
    want = m1_expected()
    got = ref[M1_LAYER]
    if not np.array_equal(got, want):
        raise ValueError("M1: reference ReLU sums differ from out.txt in %d values" % int((got != want).sum()))
    if not np.array_equal(got, np.load(M1_EXPORT / "psum_relu_int.npy").astype(np.int64)):
        raise ValueError("M1: reference differs from model_export/psum_relu_int.npy")
    prog = backend.compile_graph(g, x, ref, hw, check=check, mode=mode)
    exp = [int(c.split("expect=")[1].split()[0], 16) for c in prog.commands if c.startswith("SFU ") and "expect=" in c]
    lanes = lambda word, bits: [(word >> (bits * ch)) & ((1 << bits) - 1) for ch in range(8)]
    words = m1_out_words()
    if psum_bw == 16:
        match = exp == words
    else:
        match = len(exp) == len(words) and all(
            [v if v < (1 << 15) else v - (1 << 16) for v in lanes(b, 16)] ==
            [v if v < (1 << (psum_bw - 1)) else v - (1 << psum_bw) for v in lanes(a, psum_bw)]
            for a, b in zip(exp, words))
    st = prog.stats
    info = dict(model="m1", layer=M1_LAYER, image_index=0, check=check, mode=mode, modes=st["modes"],
                est_cycles=st["est_cycles"], psum_bw=psum_bw, m1_match=bool(match), sfp_checks=len(exp),
                array_passes=st["array_passes"], os_tiles=st["os_tiles"], bus_words=st["bus_words"],
                macs=st["macs"], stats={k: v for k, v in st.items() if k != "layers"}, layers=st["layers"])
    if not match:
        raise ValueError("M1: the program's sfp_out checks are not the out.txt words")
    return dict(graph=g, x=x, ref=ref, prog=prog, info=info)


def run_m1(mode: str = "auto", out=None, sim: bool = True, psum_bw: int = 16, static: bool = True) -> dict:
    """compile_m1, write out/m1.cmd, assemble at psum_bw (static schedule by default), play it
    (make prog, +static), report.json."""
    out = Path(out) if out is not None else DEFAULT_OUT / f"m1_{mode}"
    out.mkdir(parents=True, exist_ok=True)
    c = compile_m1(mode, psum_bw)
    rep = c["info"]
    cmd = out / "m1.cmd"
    backend.write_cmd(c["prog"], str(cmd))
    rep["assemble"] = assemble(cmd, out, psum_bw, static)
    rep["static"] = static
    rep["weight_rearm"] = WEIGHT_REARM
    rep["dir"] = str(out)
    rep["simulated"] = sim
    if sim:
        s = simulate(out, psum_bw, static)
        rep.update(s)
        if s["cycles"]:
            rep["utilization"] = rep["macs"] / (64 * s["cycles"])
    (out / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep


def m1_summary_line(rep: dict) -> str:
    status = "COMPILED" if not rep.get("simulated") else ("PASS" if ok(rep) else "FAIL")
    sched = ("lines %s, static %s" % (rep.get("program_lines"), "ok" if rep.get("static_ok") else "FAIL")
             if rep.get("static") else "wait %s" % rep.get("wait_cycles"))
    perf = "" if not rep.get("simulated") else " cycles %s (%s) checks %s" % (rep["cycles"], sched, rep["checks"])
    return ("m1 %s (%s, psum_bw %d) %-8s est %s%s | %d sfp_out checks = hardware/vectors/out.txt: %s" % (
        rep["mode"], "/".join(m.upper() for m in rep["modes"]), rep["psum_bw"], status, rep["est_cycles"], perf,
        rep["sfp_checks"], "yes" if rep["m1_match"] else "NO"))


# ----------------------------------------------------------------------------- C16 (alpha 3: channel tiling)
C16_EXPORT = HW_DIR / "model_export_c16"
C16_VECTORS = HW_DIR / "vectors_c16"
C16_LAYER = M1_LAYER


def tiled_graph(export_dir=C16_EXPORT, requant: bool = False) -> tuple[Graph, np.ndarray]:
    """The 16 -> 16 version of the squeezed layer (features[27] retrained at 16 channels: 3x3,
    padding 1, 4x4 output) as a one-op graph on export_dir/x_int.npy and w_int.npy. It runs as
    2 x 2 channel tiles on the 8x8 core. requant=False: no requant and relu=True, the output is
    ReLU of the raw sums (ACC_RELU, as psum_relu_int.npy and out_otile{o}.txt). requant=True:
    export_dir/requant.json's M, B, S (one S per 8-channel output tile), the output is the next
    layer's input codes (REQUANT, as next_codes_int.npy)."""
    e = Path(export_dir)
    x = np.load(e / "x_int.npy").astype(np.int64)            # [16, 4, 4], codes 0..15
    w = np.load(e / "w_int.npy").astype(np.int64)            # [16, 16, 3, 3], -8..7
    if x.ndim != 3 or w.ndim != 4 or w.shape[1] != x.shape[0] or w.shape[2:] != (3, 3):
        raise ValueError("%s: x_int %s and w_int %s are not [Ci, H, W] and [Co, Ci, 3, 3]" % (e, x.shape, w.shape))
    if x.min() < 0 or x.max() > 15 or w.min() < -8 or w.max() > 7:
        raise ValueError("%s: codes outside x 0..15 / w -8..7" % e)
    co = int(w.shape[0])
    rq = None
    if requant:
        r = json.loads((e / "requant.json").read_text())
        hw = HwConfig()
        for k, want in (("mult_bits", hw.mult_bits), ("bias_bits", hw.bias_bits), ("shift_bits", hw.shift_bits)):
            if int(r.get(k, want)) != want:
                raise ValueError("%s/requant.json: %s = %s, the SFU has %d" % (e, k, r[k], want))
        rq = Requant(M=np.asarray(r["M"], dtype=np.int64), B=np.asarray(r["B"], dtype=np.int64),
                     S=np.asarray(r["S"], dtype=np.int64))
        if rq.M.shape != (co,) or rq.B.shape != (co,) or rq.S.shape != ((co + 7) // 8,):
            raise ValueError("%s/requant.json: M %s, B %s, S %s for Co = %d" % (e, rq.M.shape, rq.B.shape,
                                                                              rq.S.shape, co))
    inp = Tensor("input", tuple(int(v) for v in x.shape), signed=False)
    op = Conv(C16_LAYER, "input", C16_LAYER, w, stride=1, padding=1, requant=rq, relu=not requant)
    out = Tensor(C16_LAYER, (co, int(x.shape[1]), int(x.shape[2])))
    name = "c16_tiled_rq" if requant else "c16_tiled"
    return Graph(name, inp, [op], {"input": inp, C16_LAYER: out}), x


def vector_file(path) -> tuple[list[str], list[int]]:
    """A course vector file: (the 3 header tokens, the binary data words, lane 7 first)."""
    toks = Path(path).read_text(encoding="ascii").split()
    head = [t for t in toks[:3]]
    if len(head) != 3 or not all(t.startswith("#") for t in head):
        raise ValueError("%s: expected 3 '#' header tokens" % path)
    return head, [int(t, 2) for t in toks[3:]]


def c16_vectors_source(vectors=C16_VECTORS) -> str | None:
    """The third header token of vectors/out_otile0.txt ('#export:<dir>#' or '#random_seed_284#'),
    None if the file is absent."""
    f = Path(vectors) / "out_otile0.txt"
    return vector_file(f)[0][2] if f.is_file() else None


def c16_out_words(vectors=C16_VECTORS, n_otiles: int = 2) -> list[int]:
    """out_otile0.txt words then out_otile1.txt words (one per output pixel y*4+x each, 128 bits,
    lane c = output channel 8o+c, 16-bit ReLU sums): the order of the program's sfp_out checks."""
    return [wd for o in range(n_otiles) for wd in vector_file(Path(vectors) / f"out_otile{o}.txt")[1]]


def _lanes(word: int, bits: int, signed: bool = True) -> list[int]:
    v = [(word >> (bits * c)) & ((1 << bits) - 1) for c in range(8)]
    return [a - (1 << bits) if signed and a >> (bits - 1) else a for a in v]


def compile_c16(mode: str = "auto", psum_bw: int = 16, requant: bool = False, export=C16_EXPORT,
                vectors=C16_VECTORS, check: str = "final") -> dict:
    """Compile the 16 -> 16 tiled layer and prove, before any simulation, what the program checks:

    - the reference's raw sums equal export/psum_int.npy;
    - raw (requant=False): the reference's ReLU sums equal export/psum_relu_int.npy, and if
      vectors/out_otile{0,1}.txt come from an export ('#export:' header) the program's 32 sfp_out
      expectations, in program order, are the out_otile0 then out_otile1 words (bit for bit at
      psum_bw 16, lane for lane otherwise);
    - requant: the reference's codes and the program's REQUANT expectations equal
      export/next_codes_int.npy. The count of codes that differ from next_codes_torch.npy (torch's
      features[29] input; a 16-bit M can round a tie the other way) is reported, not enforced.

    Any failed proof is a ValueError. Missing or random vectors are a note in info['notes']."""
    export = Path(export)
    g, x = tiled_graph(export, requant)
    hw = hw_default(psum_bw=psum_bw)
    ref = reference.run(g, x, psum_bw=psum_bw, keep_acc=True)
    acc, got = ref[C16_LAYER + ":acc"], ref[C16_LAYER]
    co, h, w = got.shape
    notes = []
    if not np.array_equal(acc, np.load(export / "psum_int.npy").astype(np.int64)):
        raise ValueError("C16: reference raw sums differ from %s/psum_int.npy" % export)
    prog = backend.compile_graph(g, x, ref, hw, check=check, mode=mode)
    sfu = [int(c.split("expect=")[1].split()[0], 16) for c in prog.commands if c.startswith("SFU ") and "expect=" in c]
    rqx = [int(c.split("expect=")[1].split()[0], 16) for c in prog.commands
           if c.startswith("REQUANT ") and "expect=" in c]
    g_out = (co + 7) // 8
    # program checks in output order (otile-major, then pixel y*W+x): [Co, H, W]
    as_map = lambda words, bits, signed: np.array(
        [[_lanes(words[o * h * w + p], bits, signed)[c] for p in range(h * w)] for o in range(g_out) for c in range(8)]
    ).reshape(g_out * 8, h, w)[:co]
    info = dict(model="c16", layer=C16_LAYER, image_index=0, check=check, mode=mode, requant=requant,
                export=str(export), vectors=str(vectors), psum_bw=psum_bw)
    vec_src = c16_vectors_source(vectors)
    vectors_match = None
    if not requant:
        if not np.array_equal(got, np.load(export / "psum_relu_int.npy").astype(np.int64)):
            raise ValueError("C16: reference ReLU sums differ from %s/psum_relu_int.npy" % export)
        if len(sfu) != g_out * h * w or not np.array_equal(as_map(sfu, psum_bw, True), got):
            raise ValueError("C16: the program's sfp_out checks are not the reference's ReLU sums")
        if vec_src is None:
            notes.append("%s/out_otile*.txt absent: sfp_out checks not compared with the vectors" % vectors)
        elif not vec_src.startswith("#export:"):
            notes.append("%s holds %s vectors, not an export: not compared" % (vectors, vec_src))
        else:
            words = c16_out_words(vectors, g_out)
            if psum_bw == 16:
                vectors_match = sfu == words
            else:
                vectors_match = len(sfu) == len(words) and all(
                    _lanes(a, psum_bw) == _lanes(b, 16) for a, b in zip(sfu, words))
            if not vectors_match:
                raise ValueError("C16: the program's sfp_out checks are not the out_otile0 + out_otile1 words "
                                 "of %s (%s)" % (vectors, vec_src))
        info.update(sfp_checks=len(sfu))
    else:
        want = np.load(export / "next_codes_int.npy").astype(np.int64)
        if not np.array_equal(got, want):
            raise ValueError("C16: reference codes differ from %s/next_codes_int.npy in %d values"
                             % (export, int((got != want).sum())))
        if len(rqx) != g_out * h * w or not np.array_equal(as_map(rqx, 4, False), want):
            raise ValueError("C16: the program's REQUANT checks are not next_codes_int.npy")
        torch_codes = np.load(export / "next_codes_torch.npy").astype(np.int64).reshape(want.shape)
        rqj = json.loads((export / "requant.json").read_text())
        info.update(xmem_checks=len(rqx), codes_match=True,
                    torch_mismatches=int((got != torch_codes).sum()),
                    torch_mismatches_export=rqj.get("mismatches_int_vs_torch"))
    st = prog.stats
    info.update(vectors_source=vec_src, vectors_match=vectors_match, c16_match=True, notes=notes,
                modes=st["modes"], est_cycles=st["est_cycles"], array_passes=st["array_passes"],
                os_tiles=st["os_tiles"], os_chunks=st["os_chunks"], weight_loads=st["weight_loads"],
                param_loads=st["param_loads"], sfu_windows=st["sfu_windows"],
                sfu_accumulations=st["sfu_accumulations"], pmem_words=st["pmem_high"],
                bus_words=st["bus_words"], macs=st["macs"],
                stats={k: v for k, v in st.items() if k != "layers"}, layers=st["layers"])
    return dict(graph=g, x=x, ref=ref, prog=prog, info=info)


def c16_dir_name(mode: str, requant: bool = False) -> str:
    return "c16_%s%s" % ("rq_" if requant else "", mode)


def run_c16(mode: str = "auto", out=None, sim: bool = True, psum_bw: int = 16, static: bool = True,
            requant: bool = False, export=C16_EXPORT, vectors=C16_VECTORS) -> dict:
    """compile_c16, write out/c16.cmd, assemble at psum_bw (static schedule by default), play it
    (make prog, +static), report.json. Default out: DEFAULT_OUT/c16_[rq_]<mode>."""
    out = Path(out) if out is not None else DEFAULT_OUT / c16_dir_name(mode, requant)
    out.mkdir(parents=True, exist_ok=True)
    c = compile_c16(mode, psum_bw, requant, export, vectors)
    rep = c["info"]
    cmd = out / "c16.cmd"
    backend.write_cmd(c["prog"], str(cmd))
    rep["assemble"] = assemble(cmd, out, psum_bw, static)
    rep["static"] = static
    rep["weight_rearm"] = WEIGHT_REARM
    rep["dir"] = str(out)
    rep["simulated"] = sim
    if sim:
        s = simulate(out, psum_bw, static)
        rep.update(s)
        if s["cycles"]:
            rep["utilization"] = rep["macs"] / (64 * s["cycles"])
    (out / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep


def c16_summary_line(rep: dict) -> str:
    status = "COMPILED" if not rep.get("simulated") else ("PASS" if ok(rep) else "FAIL")
    sched = ("lines %s, static %s" % (rep.get("program_lines"), "ok" if rep.get("static_ok") else "FAIL")
             if rep.get("static") else "wait %s" % rep.get("wait_cycles"))
    perf = "" if not rep.get("simulated") else " cycles %s (%s) util %s checks %s" % (
        rep["cycles"], sched, "-" if rep.get("utilization") is None else "%.2f%%" % (100 * rep["utilization"]),
        rep["checks"])
    if rep["requant"]:
        proof = "%d REQUANT checks = next_codes_int.npy: yes; torch codes differ in %d" % (
            rep["xmem_checks"], rep["torch_mismatches"])
    else:
        proof = "%d sfp_out checks = psum_relu_int.npy: yes; = out_otile0+1: %s" % (
            rep["sfp_checks"], {True: "yes", False: "NO", None: "not compared"}[rep["vectors_match"]])
    return ("c16 %s%s (%s, psum_bw %d) %-8s est %s passes %d os_tiles %d weight loads %d pmem %d%s | %s" % (
        "rq " if rep["requant"] else "", rep["mode"], "/".join(m.upper() for m in rep["modes"]), rep["psum_bw"],
        status, rep["est_cycles"], rep["array_passes"], rep["os_tiles"], rep["weight_loads"], rep["pmem_words"],
        perf, proof))


__all__ = ["cifar_test", "compile_model", "simulate", "run_model", "run_many", "summary_line", "ok",
           "m1_graph", "m1_expected", "compile_m1", "run_m1", "tiled_graph", "compile_c16", "run_c16",
           "c16_out_words", "CIFAR_CLASSES", "DEFAULT_OUT"]
