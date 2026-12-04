"""Per-layer N-core estimate with the host-spill compiler snapshot (vgg-host-spill @ fcb3904).
For N in 1,2,4,6,8: compile the layer's core-0 slice (Co' = 8*ceil(T/N)) as a one-op graph on its
integer-reference input; est_cycles is the static program's exact cycle count = that N-core program."""
import json, math, sys, time, os
from pathlib import Path
SNAP = Path(os.environ.get("WELSI_COMPILER_ROOT", Path(__file__).resolve().parents[2]))   # repo (or snapshot) whose software/compiler to use
sys.path.insert(0, str(SNAP / "software"))
import numpy as np, torch
from compiler import frontend, reference, backend, run
from compiler.ir import Conv, Linear, Graph, Tensor, Requant, HwConfig

name = sys.argv[1]
ns = [int(v) for v in sys.argv[2].split(",")]
from qvgg.models import load_model_from_ckpt
from qvgg.data import Normalizer
m, _ = load_model_from_ckpt("/home/user/Documents/dev/school/284/final_project/model/final/vgg16_sq_4b.pt")
m = m.double().eval()
xs, _ = run.cifar_test("/home/user/Documents/dev/school/284/284-WELSI/software/data")
x_f = Normalizer("cpu")(torch.from_numpy(xs[0:1].copy()), dtype=torch.float64)
codes = frontend.input_codes(m, x_f)[0]
g = frontend.from_torch(m, (3, 32, 32), "vgg16_sq")
ops = {op.name: op for op in g.ops}
op = ops[name]
idx = list(ops).index(name)
ref = reference.run(Graph(g.name, g.input, g.ops[:idx + 1], g.tensors), codes, psum_bw=24)
x = codes if op.inp == g.input.name else ref[op.inp]
x = np.asarray(x, dtype=np.int64)
signed = g.tensor(op.inp).signed
hw = HwConfig(psum_bw=24)

def sliced(op, n):
    co = op.w.shape[0]
    q = math.ceil(math.ceil(co / 8) / n)
    cs = min(8 * q, co) if n == 1 else 8 * q
    w = np.zeros((cs,) + op.w.shape[1:], dtype=np.int64); r = min(cs, co); w[:r] = op.w[:r]
    if isinstance(op, Linear):
        return Linear(op.name, op.inp, op.out, w, scale=None if op.scale is None else np.resize(op.scale, cs),
                      bias=None if op.bias is None else np.resize(op.bias, cs), requant=None), q
    rq = None
    if op.requant is not None:
        M = np.zeros(cs, dtype=np.int64); M[:r] = op.requant.M[:r]
        B = np.zeros(cs, dtype=np.int64); B[:r] = op.requant.B[:r]
        S = np.zeros(math.ceil(cs / 8), dtype=np.int64); S[:min(len(S), len(op.requant.S))] = op.requant.S[:len(S)]
        rq = Requant(M=M, B=B, S=S)
    return Conv(op.name, op.inp, op.out, w, stride=op.stride, padding=op.padding, requant=rq, pool=op.pool, relu=op.relu), q

out = []
for n in ns:
    t0 = time.time()
    sub, q = sliced(op, n) if n > 1 else (op, math.ceil(op.w.shape[0] / 8))
    inp = Tensor("input", tuple(x.shape), signed=signed)
    outshape = g.tensor(op.out).shape
    ot = Tensor(op.out, (sub.w.shape[0],) + tuple(outshape[1:]))
    sub = type(sub)(**{**sub.__dict__, "inp": "input"})
    gs = Graph("%s_n%d" % (name, n), inp, [sub], {"input": inp, op.out: ot})
    r = reference.run(gs, x, psum_bw=24)
    p = backend.compile_graph(gs, x, r, hw, check="final", mode="auto", search=len(sys.argv) > 3)
    st = p.stats
    rec = dict(layer=name, n=n, tiles_per_core=q, co_sub=int(sub.w.shape[0]), est_cycles=st["est_cycles"],
               modes=st["modes"], bus_words=st.get("bus_words"), seconds=round(time.time() - t0, 1),
               spill=[{k: v for k, v in ls.items() if "spill" in k or k in ("in_host", "rows_per_band")} for ls in st["layers"]])
    print(json.dumps(rec), flush=True)
