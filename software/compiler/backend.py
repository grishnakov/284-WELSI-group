"""ir.Graph -> ir.Program (a tools/assemble_prog.py command file). OWNER: backend (README.md).

Weight-stationary and output-stationary code generation for the 8x8 core (hardware/docs/
interfaces.md sections 5, 6, 7, 8). compile_graph(mode=) picks the dataflow per layer: 'ws', 'os'
(wherever legal) or 'auto' (the variant with fewer estimated cycles, compiler/cycles.py). OS feeds
the graph-input layer from host-packed im2col words and a chained layer through the transposed L0
write (os_legality and the OS section below). The rest of this docstring describes the WS
lowering; the OS lowering is described above os_legality.

Every op is lowered to one "conv-like" layer: a Conv as it is; a Linear on a [C, H, W] map as a
convolution with an H x W kernel, no padding and a 1 x 1 output (element c*H*W + h*W + w of the
torch flatten is channel c of pixel (h, w), so the codes a conv wrote in the pixel layout feed the
Linear with no data movement); a Linear on the graph input as a 1 x 1 conv on one pixel whose
C*H*W channels are the flattened input, 8 per word, packed by the host.

Layout
  activations  xmem 0x000..0x3FF. One 32-bit word per (padded) pixel per 8-channel group, lane r =
               channel 8g + r (channels zero-padded to a multiple of 8); address =
               base + (g*PH + y)*PW + x in padded coordinates. A layer reads its input map at one
               end of the region and writes the next layer's padded input map at the other end
               (ping-pong). The zero border is filled (FILL) after the layer's last input read.
  weights      xmem 0x400.. : 8 words per pass (output group o, input group g, kernel position
               kh, kw), word t = output channel 8o + t, lane r = input channel 8g + r. The whole
               layer if it fits 1024 words, else one output group, else chunks of passes.
  pass psums   pmem. Pass j of a batch streams only the input pixels its kernel position uses,
               starting at padded pixel (y0*s + kh, kw): C = (R-1)*s*PW + (Wo-1)*s + 1 words,
               stored at j*C, so output (y, x) of the band reads j*C + (y-y0)*s*PW + x*s in every
               pass (the acc_address.txt scheme with each pass shifted to its first used pixel).
               When the passes of a band do not fit pmem they run in batches; after each batch
               but the last, the SFU adds the batch (plus the previous partial word) under ACC_RAW
               and writes the raw partial sum to a partial region at the top of pmem.

Schedule of a layer: for each band of R output rows, for each output group: the passes (RESET 1,
PRELOAD_W, GEMM_TILE WS bursts of <= 64 pixels, STORE_PSUM), then PARAMS (when the group
changes), then one REQUANT window per output pixel (code_out -> xmem with x_src = 1), or ACC_RAW
windows checked on sfp_out for raw outputs; then the max-pool of the band's rows (POOL from a
temporary band of pre-pool codes, sfu_op = 3, x_src write into the next layout).

Memory plan (plan_candidates): R comes from a small cycle model (band_cost), restricted to what
fits. When the input map, the output map and the pool temp do not fit the activation region
side by side: the graph input is streamed band by band from the host into a band buffer; the
pool temp moves to the free tail of the weight region; and the output map may overlap the
input map, in which case the layer is emitted and accepted only if every overlapping address is
written after its last read (liveness check on the emitted program). Otherwise: a clear
"does not fit" error.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np

from . import cycles
from .ir import Conv, Graph, HwConfig, Linear, Program, Requant

LOAD_PER_LINE = 12


# ----------------------------------------------------------------------------- numerics
def round_half_even_shift(v: np.ndarray, s: int) -> np.ndarray:
    """round_half_even(v / 2^s), int64, bit exact with qvgg.requant.round_half_even_shift."""
    v = np.asarray(v, dtype=np.int64)
    if s == 0:
        return v.copy()
    q = v >> s
    rem = v - (q << s)
    half = 1 << (s - 1)
    return q + ((rem > half) | ((rem == half) & ((q & 1) == 1))).astype(np.int64)


def requant_codes(acc: np.ndarray, rq: Requant, code_max: int = 15) -> np.ndarray:
    """acc [Co, H, W] -> codes with per-channel M, B and one S per 8-channel tile (qvgg.requant)."""
    acc = np.asarray(acc, dtype=np.int64)
    out = np.empty_like(acc)
    for c in range(acc.shape[0]):
        v = int(rq.M[c]) * acc[c] + int(rq.B[c])
        out[c] = np.clip(round_half_even_shift(v, int(rq.S[c // 8])), 0, code_max)
    return out


def conv_acc(x: np.ndarray, w: np.ndarray, stride: int, pad: int) -> np.ndarray:
    """Integer convolution: x [Ci, H, W], w [Co, Ci, Kh, Kw] -> acc [Co, Ho, Wo] (int64)."""
    x = np.asarray(x, dtype=np.int64)
    w = np.asarray(w, dtype=np.int64)
    kh_, kw_ = w.shape[2], w.shape[3]
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    ho = (xp.shape[1] - kh_) // stride + 1
    wo = (xp.shape[2] - kw_) // stride + 1
    acc = np.zeros((w.shape[0], ho, wo), dtype=np.int64)
    for kh in range(kh_):
        for kw in range(kw_):
            patch = xp[:, kh:kh + stride * (ho - 1) + 1:stride, kw:kw + stride * (wo - 1) + 1:stride]
            acc += np.einsum("oc,chw->ohw", w[:, :, kh, kw], patch)
    return acc


def maxpool_codes(codes: np.ndarray, k: int, s: int) -> np.ndarray:
    c, h, w = codes.shape
    ho, wo = (h - k) // s + 1, (w - k) // s + 1
    out = np.zeros((c, ho, wo), dtype=np.int64)
    for y in range(ho):
        for x in range(wo):
            out[:, y, x] = codes[:, y * s:y * s + k, x * s:x * s + k].reshape(c, -1).max(axis=1)
    return out


def vec(values, bits: int) -> str:
    """Lane 0 in the least significant bits; hex, lanes*bits/4 digits."""
    word = 0
    for i, v in enumerate(values):
        word |= (int(v) & ((1 << bits) - 1)) << (bits * i)
    return "%0*x" % ((bits * len(values) + 3) // 4, word)


# ----------------------------------------------------------------------------- plan types
@dataclass
class Layout:
    """A [C, H, W] code map in xmem with a zero border of `pad`, one word per pixel per group."""
    base: int
    groups: int
    h: int
    w: int
    pad: int = 0

    @property
    def ph(self) -> int:
        return self.h + 2 * self.pad

    @property
    def pw(self) -> int:
        return self.w + 2 * self.pad

    @property
    def words(self) -> int:
        return self.groups * self.ph * self.pw

    def addr(self, g: int, y: int, x: int) -> int:
        """Padded coordinates."""
        return self.base + (g * self.ph + y) * self.pw + x

    def at(self, g: int, y: int, x: int) -> int:
        """Interior (unpadded) coordinates."""
        return self.addr(g, y + self.pad, x + self.pad)


@dataclass
class Window:
    """The output of a spilled layer (host spill, docs/vgg16_full.md): the map lives in host RAM.
    The SFU writes the codes of one output group of one tile (rows x cols codes, post-pool) into
    this window; each write is captured by the host (CHECK_XSRC / CAP_XD, plus an XMEM_CHECK
    against the reference) and the next group or tile overwrites it. Tiles are aligned to
    multiples of rows / cols, so the address needs no tile origin."""
    base: int
    rows: int
    cols: int
    pad: int = 0                  # no border: the next layer pads from host RAM (fill_border: no-op)
    host: bool = True             # every code written here goes to the host (forced checks)

    @property
    def words(self) -> int:
        return self.rows * self.cols

    def at(self, g: int, y: int, x: int) -> int:
        return self.base + (y % self.rows) * self.cols + (x % self.cols)


@dataclass
class Layer:
    """One op as a convolution on codes."""
    name: str
    inp: str
    out: str
    w: np.ndarray                 # [Co, Ci, Kh, Kw]
    stride: int
    pad: int
    requant: Requant | None
    pool: tuple[int, int] | None  # (kernel, stride)
    in_shape: tuple[int, int, int]
    signed_in: bool
    kind: str                     # 'conv' | 'linear'
    linear: Linear | None = None
    relu: bool = False            # raw output with ReLU (Conv.relu without requant): ACC_RELU

    @property
    def co(self) -> int:
        return self.w.shape[0]

    @property
    def ci(self) -> int:
        return self.w.shape[1]

    @property
    def kh(self) -> int:
        return self.w.shape[2]

    @property
    def kw(self) -> int:
        return self.w.shape[3]

    @property
    def conv_hw(self) -> tuple[int, int]:
        _, h, w = self.in_shape
        return ((h + 2 * self.pad - self.kh) // self.stride + 1,
                (w + 2 * self.pad - self.kw) // self.stride + 1)

    @property
    def out_hw(self) -> tuple[int, int]:
        ho, wo = self.conv_hw
        if self.pool:
            k, s = self.pool
            return (ho - k) // s + 1, (wo - k) // s + 1
        return ho, wo


STAT_KEYS = ("array_passes", "gemm_bursts", "weight_loads", "param_loads", "sfu_windows",
             "sfu_accumulations", "bus_words", "xmem_checks", "sfp_checks", "macs",
             "os_tiles", "os_chunks", "mode_switches", "rq_pool_windows", "host_in_words", "host_out_words")


@dataclass
class Emitter:
    hw: HwConfig
    lines: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=lambda: dict.fromkeys(STAT_KEYS + ("xmem_act_high", "xmem_w_high", "pmem_high"), 0))
    act_signed: int = 0
    sfu_op: int = 0
    mode: int | None = None      # 0 WS, 1 OS; None until the first layer sets it (reset value WS)
    params_for: tuple | None = None
    just_reset: bool = True
    last_read: dict = field(default_factory=dict)    # xmem address -> line of its last input read
    first_write: dict = field(default_factory=dict)  # xmem address -> line of its first output write

    def add(self, *ls: str) -> None:
        self.lines.extend(ls)

    def xact(self, addr: int, n: int = 1) -> None:
        hw = self.hw
        if not (hw.xmem_act_base <= addr and addr + n <= hw.xmem_act_base + hw.xmem_act_words):
            raise AssertionError("activation address 0x%03x+%d outside the region" % (addr, n))
        self.stats["xmem_act_high"] = max(self.stats["xmem_act_high"], addr + n)

    def pm(self, addr: int, n: int = 1) -> None:
        if not (0 <= addr and addr + n <= self.hw.pmem_words):
            raise AssertionError("pmem address %d+%d outside pmem" % (addr, n))
        self.stats["pmem_high"] = max(self.stats["pmem_high"], addr + n)

    def load(self, addr: int, words: list[str]) -> None:
        for i in range(0, len(words), LOAD_PER_LINE):
            self.add("LOAD 0x%03x %s" % (addr + i, " ".join(words[i:i + LOAD_PER_LINE])))
        self.stats["bus_words"] += len(words)

    def fill(self, addr: int, n: int) -> None:
        if n > 0:
            self.xact(addr, n)
            self.wrote(addr, n)
            self.add("FILL 0x%03x %d" % (addr, n))
            self.stats["bus_words"] += n

    def read(self, addr: int, n: int) -> None:
        """An input-map read by the array (liveness of overlapping maps)."""
        t = len(self.lines)
        for a in range(addr, addr + n):
            self.last_read[a] = t

    def wrote(self, addr: int, n: int = 1) -> None:
        """An output-map write (code write-back or border fill)."""
        t = len(self.lines)
        for a in range(addr, addr + n):
            self.first_write.setdefault(a, t)

    def config(self, *, mode: int | None = None, act_signed: int | None = None,
               sfu_op: int | None = None) -> None:
        """mode and act_signed changes share one CONFIG, which waits for quiet (the mode guard,
        interfaces.md 13.4, and the 15.1 rule): only ever emitted at a layer boundary."""
        kv = []
        if mode is not None and mode != self.mode:
            kv.append("mode=%s" % ("WS", "OS")[mode])
            if self.mode is not None:
                self.stats["mode_switches"] += 1
            self.mode = mode
        if act_signed is not None and act_signed != self.act_signed:
            kv.append("act_signed=%d" % act_signed)
            self.act_signed = act_signed
        if kv:
            self.add("CONFIG " + " ".join(kv))
        if sfu_op is not None and sfu_op != self.sfu_op:
            self.add("CONFIG sfu_op=%d nowait" % sfu_op)
            self.sfu_op = sfu_op


# ----------------------------------------------------------------------------- lowering
def lower(graph: Graph) -> list[Layer]:
    layers: list[Layer] = []
    shape = tuple(graph.input.shape)
    signed = bool(graph.input.signed)
    for i, op in enumerate(graph.ops):
        last = i == len(graph.ops) - 1
        if isinstance(op, Conv):
            w = np.asarray(op.w, dtype=np.int64)
            if w.ndim != 4 or w.shape[1] != shape[0]:
                raise ValueError("%s: weights %s do not take the %d input channels" % (op.name, w.shape, shape[0]))
            pool = (op.pool.kernel, op.pool.stride) if op.pool is not None else None
            if op.requant is None and not last:
                raise ValueError("%s: an intermediate conv needs requant constants" % op.name)
            if pool and op.requant is None:
                raise ValueError("%s: max-pool needs requantized codes" % op.name)
            relu = bool(getattr(op, "relu", False)) and op.requant is None
            L = Layer(op.name, op.inp, op.out, w, op.stride, op.padding, op.requant, pool, shape, signed, "conv",
                      relu=relu)
        elif isinstance(op, Linear):
            c, h, ww = shape
            w2 = np.asarray(op.w, dtype=np.int64)
            if w2.ndim != 2 or w2.shape[1] != c * h * ww:
                raise ValueError("%s: weights %s do not take %d inputs" % (op.name, w2.shape, c * h * ww))
            if op.requant is None and not last:
                raise ValueError("%s: an intermediate Linear needs requant constants" % op.name)
            if i == 0:
                # the host packs the graph input: flatten it into channels of one pixel
                # (8 consecutive flattened elements per word, no channel padding per pixel)
                L = Layer(op.name, op.inp, op.out, w2.reshape(w2.shape[0], c * h * ww, 1, 1), 1, 0,
                          op.requant, None, (c * h * ww, 1, 1), signed, "linear", op)
            else:
                L = Layer(op.name, op.inp, op.out, w2.reshape(w2.shape[0], c, h, ww), 1, 0, op.requant,
                          None, shape, signed, "linear", op)
        else:
            raise TypeError("unsupported op %r" % (op,))
        if L.requant is not None:
            rq = L.requant
            if len(rq.M) < L.co or len(rq.B) < L.co or len(rq.S) < math.ceil(L.co / 8):
                raise ValueError("%s: requant constants do not cover %d channels" % (L.name, L.co))
        oh, ow = L.out_hw
        if oh < 1 or ow < 1:
            raise ValueError("%s: empty output" % L.name)
        layers.append(L)
        shape = (L.co, oh, ow)
        signed = False
    return layers


def evaluate(layers: list[Layer], x: np.ndarray, ref: dict | None = None) -> list[dict]:
    """Per layer: input codes, acc, codes before the pool, output (codes or raw sums). Every
    tensor `ref` has is checked against this integer evaluation (a mismatch is a contract error
    between frontend and backend, reported before any program is emitted)."""
    ref = ref or {}
    vals = []
    cur = np.asarray(x, dtype=np.int64).reshape(layers[0].in_shape)
    for L in layers:
        acc = conv_acc(cur, L.w, L.stride, L.pad)
        v = {"in": cur, "acc": acc}
        if L.requant is not None:
            codes = requant_codes(acc, L.requant)
            v["codes"] = codes
            out = maxpool_codes(codes, *L.pool) if L.pool else codes
        else:
            out = np.maximum(acc, 0) if L.relu else acc
        if L.out in ref:
            r = np.asarray(ref[L.out])
            if r.size != out.size:
                raise ValueError("%s: ref[%r] has %d values, the backend computes %d" % (L.name, L.out, r.size, out.size))
            r = r.reshape(out.shape)
            if np.issubdtype(r.dtype, np.floating) and not np.allclose(r, np.round(r)):
                lin = L.linear
                if L.requant is not None or lin is None or lin.scale is None:
                    raise ValueError("%s: ref[%r] is not integer" % (L.name, L.out))
                logits = acc.reshape(-1) * lin.scale + (lin.bias if lin.bias is not None else 0)
                if not np.allclose(logits, r.reshape(-1)):
                    raise ValueError("%s: ref logits disagree with the integer sums" % L.name)
            elif not np.array_equal(np.round(r).astype(np.int64), out):
                bad = int((np.round(r).astype(np.int64) != out).sum())
                raise ValueError("%s: ref[%r] differs from the backend's integer evaluation in %d of %d values"
                                 % (L.name, L.out, bad, out.size))
        v["out"] = out
        vals.append(v)
        cur = out
    return vals


# ----------------------------------------------------------------------------- cost model
PASS_FIXED = 2 + 1 + 9 + 8 + 17       # RESET 1, PRELOAD_W (quiet wait, fill, load, quiet wait)
BURST_FIXED = 1 + 1 + 16              # quiet wait, fill tail, last pixel through the array


# WS gather: each pass streams only the input pixels its outputs use (GEMM_TILE WS pix=, a list
# of xmem addresses) and stores their psums contiguously, rows * Wo words per pass, instead of the
# contiguous run from the first to the last used pixel, which also streams the Kw - 1 border
# pixels between output rows (and the skipped pixels of a stride > 1). On by default: it is never
# slower on the example models and the VGG layers (README "WS gather"); False streams the runs.
WS_GATHER = True


def gathers(L: Layer, rows: int) -> bool:
    """True if bands of `rows` rows stream pixels no output uses (gather removes them)."""
    _, wo = L.conv_hw
    pw = L.in_shape[2] + 2 * L.pad
    return WS_GATHER and (rows - 1) * L.stride * pw + (wo - 1) * L.stride + 1 > rows * wo


def band_plan(L: Layer, rows: int, hw: HwConfig, gather: bool = False):
    """(pixels per pass, passes, passes per batch, batches) for bands of `rows` output rows,
    or None if one pass plus the partial region does not fit pmem. gather: a pass streams and
    stores only the rows * Wo pixels its outputs use."""
    _, wo = L.conv_hw
    pw = L.in_shape[2] + 2 * L.pad
    s = L.stride
    cnt = rows * wo if gather else (rows - 1) * s * pw + (wo - 1) * s + 1
    n_pass = math.ceil(L.ci / hw.rows) * L.kh * L.kw
    if n_pass * cnt <= hw.pmem_words:
        return cnt, n_pass, n_pass, 1
    cap = (hw.pmem_words - rows * wo) // cnt
    if cap < 1:
        return None
    return cnt, n_pass, cap, math.ceil(n_pass / cap)


def band_cost(L: Layer, rows: int, hw: HwConfig, gather: bool = False):
    """Estimated cycles of the layer with bands of `rows` output rows (None if infeasible)."""
    plan = band_plan(L, rows, hw, gather)
    if plan is None:
        return None
    cnt, n_pass, cap, batches = plan
    ho, wo = L.conv_hw
    g_out = math.ceil(L.co / hw.cols)
    per_pass = PASS_FIXED + math.ceil(cnt / hw.fifo_depth) * BURST_FIXED + 4 * cnt
    sfu = sum(rows * wo * (min(cap, n_pass - b * cap) + (1 if b else 0) + 3) for b in range(batches))
    return g_out * math.ceil(ho / rows) * (n_pass * per_pass + sfu)


def row_candidates(L: Layer) -> list[int]:
    ho = L.conv_hw[0]
    if L.pool:
        k, s = L.pool
        if k != s:
            return [ho]                     # overlapping windows: one band, pooled at the end
        return sorted(set(range(s, ho + 1, s)) | {ho})
    return list(range(1, ho + 1))


@dataclass
class Plan:
    """How one layer runs: band height, pmem batching and its xmem placement."""
    rows: int
    cnt: int
    n_pass: int
    cap: int
    batches: int
    lin: Layout                  # the resident input map, or the band buffer when streamed
    stream: bool                 # first layer only: the host loads each band's input rows
    lout: Layout | None
    temp_base: int | None        # pool temp: one band of pre-pool codes of one output group
    overlap: bool                # input and output maps share addresses (checked by liveness)
    cost: int
    gather: bool = False         # passes stream only the pixels their outputs use (WS_GATHER)


def weight_footprint(L: Layer, hw: HwConfig) -> int:
    n_pass = math.ceil(L.ci / hw.rows) * L.kh * L.kw
    g_out = math.ceil(L.co / hw.cols)
    slots = hw.xmem_w_words // 8
    return 8 * (g_out * n_pass if g_out * n_pass <= slots else n_pass if n_pass <= slots else slots)


def plan_candidates(L: Layer, lin_given: Layout | None, at_low: bool, nxt_pad: int, hw: HwConfig) -> list[Plan]:
    """Every feasible plan, best first: plans without map overlap by cost, then overlapping ones."""
    lo, top = hw.xmem_act_base, hw.xmem_act_base + hw.xmem_act_words
    g_in, g_out = math.ceil(L.ci / hw.rows), math.ceil(L.co / hw.cols)
    _, h, w = L.in_shape
    ho, wo = L.conv_hw
    oh, ow = L.out_hw
    pw = w + 2 * L.pad
    foot = weight_footprint(L, hw)
    out_words = Layout(0, g_out, oh, ow, nxt_pad).words if L.requant is not None else 0
    plans = []
    for rows in row_candidates(L):
        gather = gathers(L, rows)
        bp = band_plan(L, rows, hw, gather)
        if bp is None:
            continue
        cost = band_cost(L, rows, hw, gather)
        variants = [(lin_given, False, 0)] if lin_given is not None else []
        if lin_given is None:
            full = Layout(lo, g_in, h, w, L.pad)
            rows_in = (rows - 1) * L.stride + L.kh
            bands = math.ceil(ho / rows)
            variants = [(full, False, full.words),
                        (Layout(lo, g_in, rows_in, pw, 0), True, bands * g_in * rows_in * pw)]
        for lin, stream, load_cost in variants:
            if lin.words > hw.xmem_act_words:
                continue
            lout = Layout(0, g_out, oh, ow, nxt_pad) if L.requant is not None else None
            if at_low:
                in_lo, in_hi = lin.base, lin.base + lin.words
                out_lo = top - out_words
                gap = (in_hi, out_lo)
            else:
                in_lo, in_hi = lin.base, lin.base + lin.words
                out_lo = lo
                gap = (lo + out_words, in_lo)
            if lout is not None:
                lout.base = out_lo
                if out_lo < lo:
                    continue                    # the output map alone is larger than the region
            overlap = gap[1] < gap[0]
            if overlap and stream:
                continue
            t = rows * wo if L.pool else 0
            if t == 0:
                tb = None
            elif not overlap and gap[1] - gap[0] >= t:
                tb = gap[0]
            elif foot + t <= hw.xmem_w_words:
                tb = hw.xmem_w_base + foot         # free tail of the weight region
            else:
                continue
            plans.append(Plan(rows, *bp, lin, stream, lout, tb, overlap, cost + load_cost, gather=gather))
    plans.sort(key=lambda p: (p.overlap, p.cost))
    return plans


# ----------------------------------------------------------------------------- host spill
# A layer whose maps do not fit xmem with any plan above runs tile by tile (docs/vgg16_full.md):
# its input either stays the resident map of the previous layer or comes from host RAM per tile
# (a compact buffer of the tile's real input pixels, every zero-padding pixel reading one shared
# zero word), and its output either goes to a resident map or to a Window whose codes the host
# keeps. compile_graph asks for these plans only when plan_candidates / os_plan_candidates find
# none, so every program that fits is emitted exactly as before. False: the old "does not fit".
HOST_SPILL = True

SPILL_PASS = 26                  # spill_cost: per pass besides its pixels (8 weight reads, reset tail)


@dataclass
class SpillPlan:
    """How one spilled WS layer runs: tiles of rows x cols output pixels (pre-pool)."""
    rows: int
    cols: int
    cnt: int                     # pmem words per pass (rows * cols, gathered)
    n_pass: int
    cap: int
    batches: int
    in_host: bool                # input loaded from host RAM
    lin: Layout | None           # the resident input map (in_host False)
    gb: int                      # in_host: input groups per buffer load (g_in: the tile's whole input,
                                 # loaded once per tile; fewer: one batch's groups, cap = gb * Kh * Kw,
                                 # loaded per output group and batch)
    buf_base: int | None         # in_host: input buffer, gb x buf_rows x buf_cols words (real pixels only)
    buf_rows: int
    buf_cols: int
    zero: int | None             # in_host: the shared zero word (every padding pixel)
    lout: "Layout | Window | None"
    temp_base: int | None
    cost: int
    host_words: int              # activation words loaded from the host
    w_words: int                 # weight words loaded
    prev: Layout | None = None   # in_host with a resident previous map: checked (check='final') before reuse
    overlap: bool = False
    gather: bool = True

    @property
    def stream(self) -> bool:
        return self.in_host


def col_candidates(L: Layer) -> list[int]:
    wo = L.conv_hw[1]
    if L.pool:
        k, s = L.pool
        if k != s:
            return [wo]
        return sorted(set(range(s, wo + 1, s)) | {wo})
    return list(range(1, wo + 1))


def _real(L: Layer, lo: int, n: int, size: int) -> tuple[int, int]:
    """(first real coordinate, count) among padded coordinates lo .. lo + n - 1 of an axis of
    `size` real pixels (the rest is zero padding)."""
    a, b = max(lo, L.pad), min(lo + n, L.pad + size)
    return a, max(0, b - a)


def _tiles(L: Layer, R: int, C: int):
    """(y0, x0, r, c) of every tile of R x C output pixels, row-major."""
    ho, wo = L.conv_hw
    return [(y0, x0, min(R, ho - y0), min(C, wo - x0)) for y0 in range(0, ho, R) for x0 in range(0, wo, C)]


def spill_cost(L: Layer, R: int, C: int, n_pass: int, cap: int, batches: int, first_load: int, later_load: int,
               hw: HwConfig) -> int:
    """Approximate cycles of a layer in tiles of R x C: per tile and output group the passes, the
    SFU windows and the bus words that cannot hide under them (a batch's loads go into the xmem
    port while the previous batch's partial-sum windows run on pmem)."""
    g_out = math.ceil(L.co / hw.cols)
    total = 0
    for _y0, _x0, r, c in _tiles(L, R, C):
        cnt = r * c
        for b in range(batches):
            k = min(cap, n_pass - b * cap)
            work = k * (SPILL_PASS + cnt + 16 * (math.ceil(cnt / hw.fifo_depth) - 1))
            sfu = cnt * (k + (1 if b else 0) + 3)
            total += g_out * (work + sfu)
            if b + 1 < batches:
                total += g_out * max(0, later_load - sfu)
        total += g_out * first_load
    return total


def spill_plan_candidates(L: Layer, lin_given: Layout | None, at_low: bool, nxt_pad: int,
                          hw: HwConfig) -> list[SpillPlan]:
    """Every feasible spilled WS plan, cheapest first (spill_cost)."""
    lo, top = hw.xmem_act_base, hw.xmem_act_base + hw.xmem_act_words
    s = L.stride
    g_in, g_out = math.ceil(L.ci / hw.rows), math.ceil(L.co / hw.cols)
    _, h, w = L.in_shape
    oh, ow = L.out_hw
    kk = L.kh * L.kw
    n_pass = g_in * kk
    wslots = hw.xmem_w_words // 8
    ps = L.pool[1] if L.pool else 1
    plans = []
    for R in row_candidates(L):
        for C in col_candidates(L):
            cnt = R * C
            tiles = _tiles(L, R, C)
            real = []                                   # per tile: (ylo, rows, xlo, cols) real input pixels
            for y0, x0, r, c in tiles:
                ya, yn = _real(L, y0 * s, (r - 1) * s + L.kh, h)
                xa, xn = _real(L, x0 * s, (c - 1) * s + L.kw, w)
                real.append((ya, yn, xa, xn))
            BR, BC = max(t[1] for t in real), max(t[3] for t in real)
            px = sum(t[1] * t[3] for t in real)
            # (gb, cap, batches): the whole input per tile (any batching), or whole groups per batch
            opts = []
            if n_pass * cnt <= hw.pmem_words:
                opts.append((g_in, n_pass, 1))
            else:
                cap = (hw.pmem_words - cnt) // cnt
                if cap >= 1:
                    opts.append((g_in, cap, math.ceil(n_pass / cap)))
                gb = min(cap // kk, g_in - 1) if cap >= kk else 0
                if gb >= 1:
                    opts.append((gb, gb * kk, math.ceil(g_in / gb)))
            win = Window(0, R // ps if L.pool else R, C // ps if L.pool else C) if L.requant is not None else None
            out_res = Layout(0, g_out, oh, ow, nxt_pad) if L.requant is not None else None
            t = R * C if L.pool else 0
            w_words = 8 * g_out * n_pass * (1 if g_out * n_pass <= wslots else len(tiles))
            for gb, cap, batches in opts:
                variants = []
                if lin_given is not None and win is not None and gb == g_in:
                    variants.append((False, "win"))
                variants += [(True, "res"), (True, "win")] if L.requant is not None else [(True, None)]
                for in_host, out in variants:
                    if in_host:
                        buf = gb * BR * BC
                        used_lo = lo + buf + 1                   # buffer, then the zero word
                        gap_hi = top
                        lout = None
                        if out == "res":
                            lout = copy.copy(out_res)
                            lout.base = top - lout.words
                            gap_hi = lout.base
                        elif out == "win":
                            lout = copy.copy(win)
                            lout.base = used_lo
                            used_lo += lout.words
                        if used_lo > gap_hi:
                            continue
                        gap = (used_lo, gap_hi)
                    else:
                        lout = copy.copy(win)
                        gap = (lin_given.base + lin_given.words, top) if at_low else (lo, lin_given.base)
                        lout.base = gap[0]
                        gap = (gap[0] + lout.words, gap[1])
                        if gap[0] > gap[1]:
                            continue
                    if t == 0:
                        tb = None
                    elif gap[1] - gap[0] >= t:
                        tb = gap[0]
                    elif t <= hw.xmem_w_words - 8:
                        tb = hw.xmem_w_base + hw.xmem_w_words - t    # the weights' end; they use the rest
                    else:
                        continue
                    # bus words: host input (per tile, or per output group and batch) and weights
                    per_tile_px = px / len(tiles)
                    if not in_host:
                        hwords, first, later = 0, 0, 0
                    elif gb == g_in:
                        hwords = g_in * px
                        first, later = g_in * per_tile_px / g_out, 0
                    else:
                        hwords = g_out * g_in * px
                        first, later = gb * per_tile_px, gb * per_tile_px
                    cost = spill_cost(L, R, C, n_pass, cap, batches, int(first), int(later), hw)
                    plans.append(SpillPlan(R, C, cnt, n_pass, cap, batches, in_host,
                                           None if in_host else lin_given, gb if in_host else g_in,
                                           lo if in_host else None, BR, BC,
                                           lo + gb * BR * BC if in_host else None,
                                           lout, tb, cost, hwords, w_words, prev=lin_given if in_host else None))
    plans.sort(key=lambda p: (p.cost, -p.rows * p.cols))
    return plans


# ----------------------------------------------------------------------------- emission
def weight_words(L: Layer, o: int, g: int, kh: int, kw: int, hw: HwConfig = HwConfig()) -> list[str]:
    """The 8 PRELOAD_W words of one pass: word t = output channel 8o+t, lane r = input channel 8g+r."""
    words = []
    for t in range(hw.cols):
        oc = o * hw.cols + t
        words.append(vec([int(L.w[oc, g * hw.rows + r, kh, kw]) if oc < L.co and g * hw.rows + r < L.ci else 0
                          for r in range(hw.rows)], hw.bw))
    return words


def fill_border(e: Emitter, lay: Layout) -> None:
    """Zero every border word of a padded layout (contiguous runs as FILL commands)."""
    p = lay.pad
    if p == 0:
        return
    for g in range(lay.groups):
        start, run = None, 0
        for y in range(lay.ph):
            for x in range(lay.pw):
                if y < p or y >= lay.ph - p or x < p or x >= lay.pw - p:
                    if start is None:
                        start, run = lay.addr(g, y, x), 0
                    run += 1
                elif start is not None:
                    e.fill(start, run)
                    start = None
        if start is not None:
            e.fill(start, run)


def _addrs(addrs: list[int]) -> str:
    return ",".join(str(a) for a in addrs)


MODES = ("ws", "os", "auto")


def _fork(e: Emitter) -> Emitter:
    """A trial emitter: same state, its own (empty) line list and liveness maps. On acceptance
    the caller prepends the parent's lines."""
    t = copy.copy(e)
    t.lines, t.stats, t.last_read, t.first_write = [], dict(e.stats), {}, {}
    return t


# Plan search (compile_graph(search=True), tools/compile_model.py --search): every legal band plan
# of a layer is emitted and placed, and the one with the fewest exact cycles is kept, instead of
# the first legal plan in band_cost / os_band_cost order. Off by default: it saves cycles only
# where a layer has several plans of different cost (lenet32) and multiplies the compile time
# (software/compiler/README.md, "Plan search").
PLAN_SEARCH = False


def _est(e: Emitter, trial: Emitter, hw: HwConfig) -> int:
    return cycles.estimate(trial.lines, mode=e.mode or 0, act_signed=e.act_signed, sfu_op=e.sfu_op, rearm=hw.weight_rearm,
                           psum_bw=hw.psum_bw)["cycles"]


def _ws_trial(e: Emitter, L: Layer, v: dict, lin: Layout | None, at_low: bool, nxt_pad: int, hw: HwConfig,
              check: str, last: bool, host_input: bool, input_name: str, search: bool = False):
    """The first WS plan whose emitted layer passes the liveness check, as (trial, plan), or None.
    search: every plan that passes is emitted and the one with the fewest exact cycles is kept
    (ties: the earlier, i.e. band_cost order)."""
    best = None
    for P in plan_candidates(L, lin, at_low, nxt_pad, hw):
        trial = _fork(e)
        _emit_layer(trial, L, v, P, hw, check, last, host_input=host_input, input_name=input_name)
        if not P.overlap or all(trial.first_write[a] > t for a, t in trial.last_read.items()
                                if a in trial.first_write):
            if not search:
                return trial, P
            c = _est(e, trial, hw)
            if best is None or c < best[0]:
                best = (c, trial, P)
    return None if best is None else best[1:]


def _ws_spill_trial(e: Emitter, L: Layer, v: dict, lin: Layout | None, at_low: bool, nxt_pad: int, hw: HwConfig,
                    check: str, last: bool, input_name: str, search: bool = False):
    """The cheapest spilled WS plan (spill_plan_candidates order), as (trial, plan), or None.
    search: the first few plans are emitted and the one with the fewest exact cycles is kept."""
    best = None
    plans = spill_plan_candidates(L, lin, at_low, nxt_pad, hw)
    for P in (plans[:4] if search else plans[:1]):
        trial = _fork(e)
        _emit_layer_spill(trial, L, v, P, hw, check, last, input_name=input_name)
        if not search:
            return trial, P
        c = _est(e, trial, hw)
        if best is None or c < best[0]:
            best = (c, trial, P)
    return None if best is None else best[1:]


def _os_trial(e: Emitter, L: Layer, v: dict, at_low: bool, nxt_pad: int, hw: HwConfig,
              check: str, last: bool, input_name: str, lin: Layout | None = None, search: bool = False,
              spill: bool = False):
    plans = os_plan_candidates(L, at_low, nxt_pad, hw, lin, spill=spill)
    if not plans:
        return None
    best = None
    for P in (plans if search else plans[:1]):
        trial = _fork(e)
        _emit_layer_os(trial, L, v, P, hw, check, last, input_name=input_name)
        if not search:
            return trial, P
        c = _est(e, trial, hw)
        if best is None or c < best[0]:
            best = (c, trial, P)
    return best[1:]


def compile_graph(graph: Graph, x: np.ndarray, ref: dict[str, np.ndarray],
                  hw: HwConfig = HwConfig(), check: str = "layer", mode="auto", search: bool | None = None) -> Program:
    """Emit the program for one input. `ref` is reference.run(graph, x); it supplies the expected
    values of the checks. check: 'layer' = XMEM_CHECK every code word a layer writes plus the
    final outputs, 'final' = only the final outputs.

    mode: 'ws' = every layer weight stationary (the first version's programs, unchanged);
    'os' = output stationary on every layer where it is legal (os_legality: the graph-input layer
    from host-packed im2col words, every other layer through the transposed L0 write), WS
    elsewhere; 'auto' = per layer, both variants are emitted and the one with fewer estimated
    cycles (compiler.cycles.estimate: the static program's exact cycle count, mode switch
    included) is kept. The chosen mode, the OS activation source, the reason OS was not legal and
    both estimates are in stats['layers']. mode may also be a sequence of 'ws' / 'os', one per
    layer (an 'os' where OS is not legal falls back to WS): the selector is bypassed, e.g. to
    enumerate every assignment.

    search: rank each layer's band plans by the exact estimate (cycles.estimate of the emitted
    layer) instead of taking the first legal one in the approximate band_cost order; None = the
    module default PLAN_SEARCH (off)."""
    if check not in ("layer", "final"):
        raise ValueError("check must be 'layer' or 'final'")
    search = PLAN_SEARCH if search is None else bool(search)
    forced = None
    if not isinstance(mode, str):           # one 'ws' / 'os' per layer
        forced, mode = list(mode), "auto"
        if len(forced) != len(graph.ops) or any(m not in ("ws", "os") for m in forced):
            raise ValueError("a per-layer mode list needs one 'ws' or 'os' per op")
    if mode not in MODES:
        raise ValueError("mode must be one of %s" % (MODES,))
    if (hw.rows, hw.cols, hw.bw) != (8, 8, 4):
        raise ValueError("the backend emits for the 8x8, 4-bit core only")
    if not graph.ops:
        raise ValueError("empty graph")
    layers = lower(graph)
    vals = evaluate(layers, x, ref)
    e = Emitter(hw)
    e.add("# %s: generated by software/compiler/backend.py (%s, psum_bw %d, check=%s)"
          % (graph.name, "WS" if mode == "ws" else "mode=%s: WS/OS per layer" % mode, hw.psum_bw, check),
          "NAME %s" % "_".join(graph.name.split()), "RESET")
    head_lines = list(e.lines)
    per_layer = []
    layer_ends = []
    lin, at_low = None, True
    for i, L in enumerate(layers):
        last = i == len(layers) - 1
        nxt_pad = layers[i + 1].pad if not last else 0
        host = lin is None            # the graph input, or the map of a spilled layer: in host RAM
        why_not = legal = os_legality(L, host, hw)
        cands = {}
        want = forced[i] if forced is not None else None
        if mode != "ws" and why_not is None and want != "ws":
            r = _os_trial(e, L, vals[i], at_low, nxt_pad, hw, check, last, graph.input.name,
                          lin=lin, search=search)
            if r is None:
                why_not = "no OS band plan fits xmem / pmem"
            else:
                cands["os"] = r
        if (mode != "os" or "os" not in cands) and not (want == "os" and "os" in cands):
            r = _ws_trial(e, L, vals[i], lin, at_low, nxt_pad, hw, check, last, host, graph.input.name,
                          search=search)
            if r is not None:
                cands["ws"] = r
        spilled = False
        if not cands and HOST_SPILL:
            # nothing fits with resident maps: spill (docs/vgg16_full.md), the same WS / OS choice
            spilled = True
            if mode != "ws" and legal is None and want != "ws":
                r = _os_trial(e, L, vals[i], at_low, nxt_pad, hw, check, last, graph.input.name,
                              lin=lin, search=search, spill=True)
                if r is not None:
                    cands["os"] = r
                    why_not = None
            if (mode != "os" or "os" not in cands) and not (want == "os" and "os" in cands):
                r = _ws_spill_trial(e, L, vals[i], lin, at_low, nxt_pad, hw, check, last, graph.input.name,
                                    search=search)
                if r is not None:
                    cands["ws"] = r
        if not cands:
            g_in, g_out = math.ceil(L.ci / 8), math.ceil(L.co / 8)
            in_w = lin.words if lin is not None else Layout(0, g_in, L.in_shape[1], L.in_shape[2], L.pad).words
            out_w = Layout(0, g_out, *L.out_hw, nxt_pad).words if L.requant is not None else 0
            raise ValueError("%s: does not fit xmem: input map %s = %d words, output map = %d words, "
                             "activation region %d words (no band size, streaming or overlap placement works%s)"
                             % (L.name, L.in_shape, in_w, out_w, hw.xmem_act_words,
                                ", nor host spill" if HOST_SPILL else "; host spill off"))
        est = {m: cycles.estimate(t.lines, mode=e.mode or 0, act_signed=e.act_signed, sfu_op=e.sfu_op,
                                  rearm=hw.weight_rearm,
                                  psum_bw=hw.psum_bw) for m, (t, _) in cands.items()}
        pick = min(cands, key=lambda m: (est[m]["cycles"], m != "ws")) if mode == "auto" else \
            ("os" if "os" in cands else "ws")
        trial, P = cands[pick]
        before = e.stats
        trial.lines = e.lines + trial.lines
        e = trial
        ls = {k: e.stats[k] - before[k] for k in STAT_KEYS}
        ls.update(name=L.name, kind=L.kind, mode=pick, os_legal=why_not is None, os_reason=why_not,
                  est_cycles=est[pick]["cycles"], est_wait=est[pick]["wait"],
                  est_cycles_ws=est["ws"]["cycles"] if "ws" in est else None,
                  est_cycles_os=est["os"]["cycles"] if "os" in est else None,
                  rows_per_band=P.rows, batches=P.batches, out_base=P.lout.base if P.lout is not None else None,
                  out_words=P.lout.words if P.lout is not None else 0, pool_temp=P.temp_base,
                  spill_in=host and i > 0, spill_out=isinstance(P.lout, Window))
        if pick == "ws" and spilled:
            ls.update(pixels_per_pass=P.cnt, gather=True, streamed_input=P.in_host, overlap=False,
                      tile=(P.rows, P.cols), groups_per_load=P.gb, in_base=P.buf_base if P.in_host else P.lin.base,
                      in_words=(P.gb * P.buf_rows * P.buf_cols + 1) if P.in_host else P.lin.words)
            ls["spill_in"] = ls["spill_in"] or (P.in_host and i > 0)
        elif pick == "ws":
            ls.update(pixels_per_pass=P.cnt, gather=P.gather, streamed_input=P.stream, overlap=P.overlap,
                      in_base=P.lin.base, in_words=P.lin.words)
        else:
            ls.update(k=P.k, position_tiles_per_band=P.tiles, weights_resident=P.w_resident,
                      os_source=P.source, streamed_input=P.source == "host", overlap=False,
                      in_base=P.buf_base, in_words=P.buf_words)
        per_layer.append(ls)
        layer_ends.append(len(e.lines))
        if isinstance(P.lout, Window):
            lin, at_low = None, True              # the next layer reads its input from host RAM
        elif P.lout is not None:
            if spilled and pick == "ws" and P.in_host:
                lin, at_low = P.lout, False       # input buffer at the low end, the map at the top
            else:
                lin, at_low = P.lout, not at_low
    e.config(act_signed=0)
    e.add("EXPECT_MODE_ERR 0", "END")
    stats = {k: v for k, v in e.stats.items()}
    stats["layers"] = per_layer
    stats["modes"] = [ls["mode"] for ls in per_layer]
    stats["plan_search"] = search
    stats["command_lines"] = len(e.lines)
    # The exact total: the whole program through the assembler's static placement. Commands of
    # neighbouring layers overlap there, so each layer's cost in place (est_marginal) is the
    # program length after its last command minus that after the previous layer's; with the
    # head (est_head) and the tail they sum exactly to est_cycles.
    whole = cycles.program_estimate(e.lines, marks=[len(head_lines)] + layer_ends, psum_bw=hw.psum_bw,
                                    rearm=hw.weight_rearm)
    prev = whole["marks"][0]
    stats["est_head"] = prev
    for ls, m in zip(per_layer, whole["marks"][1:]):
        ls["est_marginal"] = m - prev
        prev = m
    stats["est_end"] = whole["cycles"] - prev
    stats["est_cycles"] = cycles.TAIL + whole["cycles"]
    return Program(name=graph.name, commands=e.lines, psum_bw=hw.psum_bw,
                   final_output=layers[-1].out, stats=stats)


# ----------------------------------------------------------------------------- output stationary
# OS (interfaces.md 6): array row m = output position, column n = output channel; one tile is
# up to 8 positions x 8 channels and runs the whole reduction in the PE accumulators, fed in
# chunks of <= 64 reduction steps (GEMM_TILE OS), then DRAIN_OS and STORE_PSUM of 8 vectors; the
# SFU then reads one word per output (REQUANT / ACC_RAW / ACC_RELU).
#
# L0 row m must receive A[position m, k] for k in order. Two sources:
#   host   the graph input: the host packs im2col words (lane m = A[m, k], one word per k,
#          K = Ci*Kh*Kw over the real channels) into a band buffer; plain L0 writes.
#   l0_tr  a chained layer, whose input map the SFU wrote on chip as pixel words (lanes = 8
#          channels): the transposed L0 write (rtl/buffers/l0.v `tr`) puts one pixel word into
#          one row as 8 entries, so for each (kh, kw, channel group g) the 8 pixel words of the
#          tile's positions (shifted by kh, kw) give 8 reduction steps to all 8 rows. K =
#          Kh*Kw*8*ceil(Ci/8) steps, k = ((kh*Kw + kw)*G + g)*8 + c. One word costs 9 cycles
#          (L0 busy 8), so a tile needs about 9K cycles to feed against K for host words: the
#          selector usually keeps WS on these layers, but they are legal and RTL-verified.
L0_TRANSPOSED_WRITE = True      # rtl/buffers/l0.v implements `tr`; False restricts OS to the graph input


def os_legality(L: Layer, host_input: bool, hw: HwConfig) -> str | None:
    """None if layer L may run output stationary, else the reason it may not."""
    if not host_input and not L0_TRANSPOSED_WRITE:
        return ("input written on chip as pixel words (lanes = channels); OS needs position-major "
                "L0 rows: transposed L0 write disabled (backend.L0_TRANSPOSED_WRITE)")
    k = os_k(L, "host" if host_input else "l0_tr", hw)
    if k > hw.xmem_w_words:
        return "K = %d weight words per output group exceed the %d-word weight region" % (k, hw.xmem_w_words)
    return None


def os_k(L: Layer, source: str, hw: HwConfig = HwConfig()) -> int:
    """Reduction steps of one OS tile: real channels for host words, channel groups of 8 for l0_tr."""
    if source == "host":
        return L.ci * L.kh * L.kw
    return L.kh * L.kw * math.ceil(L.ci / hw.rows) * hw.rows


@dataclass
class OSPlan:
    """How one OS layer runs: bands of output rows, activation source and output placement."""
    rows: int                    # output rows per band
    k: int                       # reduction steps per tile
    tiles: int                   # position tiles (<= 8 positions) in a full band
    buf_base: int                # host: the band's im2col buffer; l0_tr: the resident input map
    buf_words: int
    w_resident: bool             # all output groups' weights loaded once, else per group
    lout: Layout | None
    temp_base: int | None        # pool temp: one band of pre-pool codes of one output group
    cost: int
    batches: int = 1
    source: str = "host"         # 'host' (im2col words) or 'l0_tr' (transposed L0 writes)
    lin: Layout | None = None    # l0_tr: the input map


# Host im2col words shared between kernel rows (graph-input OS layers). On by default: it is
# never slower (fewer bus words, and the smaller band buffer allows taller bands); False packs one
# K-word block per position tile as before.
OS_IM2COL_SHARE = True


def os_shared(L: Layer, hw: HwConfig = HwConfig()) -> bool:
    """True if the host im2col words of L can be shared across kernel rows: stride 1, Kh > 1, and
    every 8-position tile inside one output row (Wo a multiple of 8) or covering whole rows (Wo
    dividing 8, rpt = 8 / Wo rows per tile). Word (kh, kw, c) of the tile that starts at output
    row y equals word (kh - 1, kw, c) of the tile that starts rpt rows lower, so a band needs
    ((tile row groups - 1) * rpt + Kh) * Kw * Ci words per block of 8 positions instead of
    Kh * Kw * Ci per tile. Laid out as block, input row yy, kw, c, each tile's K words stay
    contiguous (GEMM_TILE OS act= k= unchanged): a tile at row group tg of block b reads from
    b * block_words + tg * rpt * Kw * Ci. Lane m of word (yy, kw, c) is input row yy + m // Wo,
    column m % Wo + kw (Wo dividing 8) or column 8b + m + kw (Wo a multiple of 8)."""
    wo = L.conv_hw[1]
    return OS_IM2COL_SHARE and L.stride == 1 and L.kh > 1 and (wo % hw.rows == 0 or hw.rows % wo == 0)


def os_share_geom(L: Layer, rows: int, hw: HwConfig = HwConfig()):
    """(blocks across the row, output rows per tile, block rows yy per band of `rows` rows)."""
    wo = L.conv_hw[1]
    nblk, rpt = (wo // hw.rows, 1) if wo % hw.rows == 0 else (1, hw.rows // wo)
    nrg = math.ceil(rows / rpt)
    return nblk, rpt, (nrg - 1) * rpt + L.kh


def os_buf_words(L: Layer, rows: int, hw: HwConfig = HwConfig()) -> int:
    """Host im2col words of one band of `rows` output rows."""
    wo = L.conv_hw[1]
    if os_shared(L, hw):
        nblk, _, nyy = os_share_geom(L, rows, hw)
        return nblk * nyy * L.kw * L.ci
    return math.ceil(rows * wo / hw.rows) * os_k(L, "host", hw)


def os_band_cost(L: Layer, rows: int, hw: HwConfig, source: str = "host") -> int:
    """Estimated cycles of the OS layer with bands of `rows` output rows (ranks band sizes)."""
    ho, wo = L.conv_hw
    g_out = math.ceil(L.co / hw.cols)
    k = os_k(L, source, hw)
    ch = math.ceil(k / hw.fifo_depth)
    feed = 3 * k + 3 * ch if source == "host" else 10 * k + ch
    tile = feed + cycles.QUIET * ch + 1 + 8 + 2 * hw.cols + cycles.OS_OFIFO
    sfu = 5 if L.requant is not None else 4
    total = 0
    for y0 in range(0, ho, rows):
        n = min(rows, ho - y0) * wo
        t = math.ceil(n / hw.rows)
        total += (os_buf_words(L, min(rows, ho - y0), hw) if source == "host" else 0) + \
            g_out * (t * tile + n * sfu + (13 if L.requant is not None else 0))
    return total


def os_plan_candidates(L: Layer, at_low: bool, nxt_pad: int, hw: HwConfig, lin: Layout | None = None,
                       spill: bool = False) -> list[OSPlan]:
    """Every feasible OS plan, cheapest first. Host source (lin None): the im2col buffer sits at
    the input end of the activation region; l0_tr (lin = the resident input map): as in WS. The
    next layer's map goes at the other end; no overlap. spill: the output goes to host RAM
    through a Window of one output group of one band (host spill) instead of a resident map."""
    source = "host" if lin is None else "l0_tr"
    lo, top = hw.xmem_act_base, hw.xmem_act_base + hw.xmem_act_words
    g_out = math.ceil(L.co / hw.cols)
    k = os_k(L, source, hw)
    if k > hw.xmem_w_words:
        return []
    _, wo = L.conv_hw
    oh, ow = L.out_hw
    resident = g_out * k <= hw.xmem_w_words
    foot = g_out * k if resident else k
    out_words = Layout(0, g_out, oh, ow, nxt_pad).words if L.requant is not None else 0
    plans = []
    ps = L.pool[1] if L.pool else 1
    for rows in row_candidates(L):
        tiles = math.ceil(rows * wo / hw.rows)
        if tiles * g_out * hw.cols > hw.pmem_words:
            continue
        if spill:
            if L.requant is None:
                return []
            win = Window(0, rows // ps, ow)
            out_words = win.words
        if source == "host":
            buf = os_buf_words(L, rows, hw)
            if at_low:
                buf_base, out_lo = lo, top - out_words
                gap = (lo + buf, out_lo)
            else:
                buf_base, out_lo = top - buf, lo
                gap = (lo + out_words, buf_base)
        else:
            buf_base, buf = lin.base, lin.words
            if at_low:
                out_lo = top - out_words
                gap = (lin.base + lin.words, out_lo)
            else:
                out_lo = lo
                gap = (lo + out_words, lin.base)
        if gap[1] < gap[0]:
            continue
        lout = Layout(out_lo, g_out, oh, ow, nxt_pad) if L.requant is not None else None
        if spill:
            lout = Window(out_lo, win.rows, win.cols)
        t = rows * wo if L.pool else 0
        if t == 0:
            tb = None
        elif gap[1] - gap[0] >= t:
            tb = gap[0]
        elif foot + t <= hw.xmem_w_words:
            tb = hw.xmem_w_base + foot
        else:
            continue
        plans.append(OSPlan(rows, k, tiles, buf_base, buf, resident, lout, tb, os_band_cost(L, rows, hw, source),
                            source=source, lin=lin))
    plans.sort(key=lambda p: (p.cost, -p.rows))
    return plans


def os_weight_words(L: Layer, o: int, hw: HwConfig = HwConfig()) -> list[str]:
    """The K IFIFO words of output group o: word k = (kh*Kw + kw)*Ci + c, lane n = output channel 8o+n."""
    return [vec([int(L.w[o * hw.cols + n, c, kh, kw]) if o * hw.cols + n < L.co else 0 for n in range(hw.cols)], hw.bw)
            for kh in range(L.kh) for kw in range(L.kw) for c in range(L.ci)]


def os_weight_words_tr(L: Layer, o: int, hw: HwConfig = HwConfig()) -> list[str]:
    """The K IFIFO words of output group o for l0_tr: word k = ((kh*Kw + kw)*G + g)*8 + c (input
    channel 8g + c, padded channels 0), lane n = output channel 8o + n."""
    words = []
    for kh in range(L.kh):
        for kw in range(L.kw):
            for g in range(math.ceil(L.ci / hw.rows)):
                for c in range(hw.rows):
                    ic = g * hw.rows + c
                    words.append(vec([int(L.w[o * hw.cols + n, ic, kh, kw]) if o * hw.cols + n < L.co and ic < L.ci
                                      else 0 for n in range(hw.cols)], hw.bw))
    return words


def os_tr_addrs(L: Layer, lin: Layout, positions: list[tuple[int, int]], hw: HwConfig = HwConfig()) -> list[int]:
    """The K pixel-word addresses of one l0_tr tile: per (kh, kw, g), one word per L0 row m =
    the input pixel position m multiplies (unused rows repeat position 0; their sums are dropped)."""
    s = L.stride
    rows = [positions[m] if m < len(positions) else positions[0] for m in range(hw.rows)]
    return [lin.addr(g, y * s + kh, x * s + kw)
            for kh in range(L.kh) for kw in range(L.kw) for g in range(math.ceil(L.ci / hw.rows))
            for (y, x) in rows]


def os_act_words(L: Layer, xpad: np.ndarray, positions: list[tuple[int, int]], hw: HwConfig = HwConfig()) -> list[str]:
    """im2col words of one position tile (<= 8 output positions): word k, lane m = the input code
    position m multiplies with reduction index k (unused lanes 0)."""
    s = L.stride
    words = []
    for kh in range(L.kh):
        for kw in range(L.kw):
            for c in range(L.ci):
                words.append(vec([int(xpad[c, y * s + kh, x * s + kw]) for (y, x) in positions]
                                 + [0] * (hw.rows - len(positions)), hw.bw))
    return words


def _emit_layer_os(e: Emitter, L: Layer, v: dict, P: OSPlan, hw: HwConfig, check: str, last: bool,
                   input_name: str = "input") -> None:
    ho, wo = L.conv_hw
    g_out = math.ceil(L.co / hw.cols)
    k = P.k
    chunks = math.ceil(k / hw.fifo_depth)
    tr = P.source == "l0_tr"
    e.config(mode=1, act_signed=1 if L.signed_in else 0)       # waits for quiet: a layer boundary
    e.add("# ---- %s (%s, OS): in %s -> %d x %dx%d%s; %d output group(s); K = %d (%d chunk(s) of <= %d); "
          "bands of %d row(s), %d position tile(s) per band; %s"
          % (L.name, L.kind, L.in_shape, L.co, ho, wo, ", pool %s" % (L.pool,) if L.pool else "", g_out, k,
             chunks, hw.fifo_depth, P.rows, P.tiles,
             "pixel words of the map at xmem 0x%03x through the transposed L0 write" % P.lin.base if tr
             else "im2col words of %s packed by the host" % input_name))
    xin = v["in"]
    xpad = np.pad(xin, ((0, 0), (L.pad, L.pad), (L.pad, L.pad)))
    wwords = os_weight_words_tr if tr else os_weight_words
    wbase = hw.xmem_w_base
    if P.w_resident:
        e.add("# OS weights: %d output group(s) x K = %d words -> xmem 0x%03x" % (g_out, k, wbase))
        for o in range(g_out):
            e.load(wbase + o * k, wwords(L, o, hw))
        e.stats["xmem_w_high"] = max(e.stats["xmem_w_high"], wbase + g_out * k)
    loaded = [None]

    def waddr(o):
        if P.w_resident:
            return wbase + o * k
        if loaded[0] != o:
            e.add("# OS weights of output group %d (K = %d words) -> xmem 0x%03x" % (o, k, wbase))
            e.load(wbase, wwords(L, o, hw))
            e.stats["xmem_w_high"] = max(e.stats["xmem_w_high"], wbase + k)
            loaded[0] = o
        return wbase

    for y0 in range(0, ho, P.rows):
        r = min(P.rows, ho - y0)
        pos = [(y, x) for y in range(y0, y0 + r) for x in range(wo)]
        nt = math.ceil(len(pos) / hw.rows)
        share = not tr and os_shared(L, hw)
        if share:
            nblk, rpt, nyy = os_share_geom(L, r, hw)
            blk_words = nyy * L.kw * L.ci              # shared layout: words per block of 8 positions
            words = []
            for b in range(nblk):
                lanes = [(0, b * hw.rows + m) if rpt == 1 else divmod(m, wo) for m in range(hw.rows)]
                for yy in range(y0, y0 + nyy):          # padded input row of lane dy = 0 (stride 1)
                    for kw in range(L.kw):
                        for c in range(L.ci):
                            words.append(vec([int(xpad[c, yy + dy, x + kw]) if yy + dy < xpad.shape[1] else 0
                                              for dy, x in lanes], hw.bw))
            e.add("# im2col words of output rows %d..%d shared across kernel rows: %d block(s) x %d words -> xmem 0x%03x"
                  % (y0, y0 + r - 1, nblk, blk_words, P.buf_base))
            e.xact(P.buf_base, len(words))
            e.load(P.buf_base, words)
            e.stats["host_in_words"] += len(words)
        elif not tr:
            words = []
            for t in range(nt):
                words += os_act_words(L, xpad, pos[t * hw.rows:(t + 1) * hw.rows], hw)
            e.add("# im2col words of output rows %d..%d: %d position tile(s) x K = %d -> xmem 0x%03x"
                  % (y0, y0 + r - 1, nt, k, P.buf_base))
            e.xact(P.buf_base, len(words))
            e.load(P.buf_base, words)
            e.stats["host_in_words"] += len(words)
        pbase = lambda o, t: (o * nt + t) * hw.cols
        for o in range(g_out):
            co_valid = min(hw.cols, L.co - o * hw.cols)
            wa = waddr(o)
            for t in range(nt):
                npos = min(hw.rows, len(pos) - t * hw.rows)
                if tr:
                    addrs = os_tr_addrs(L, P.lin, pos[t * hw.rows:(t + 1) * hw.rows], hw)
                    useful = npos * L.ci * L.kh * L.kw * co_valid
                    for a in addrs:
                        e.xact(a)
                        e.read(a, 1)
                    gemm = "GEMM_TILE OS tr=%s w=0x%03x k=%d macs=%d" % (_addrs(addrs), wa, k, useful)
                else:
                    if share:
                        tg, b = divmod(t, nblk)
                        act = P.buf_base + b * blk_words + tg * rpt * L.kw * L.ci
                    else:
                        act = P.buf_base + t * k
                    useful = npos * k * co_valid
                    e.xact(act, k)
                    e.read(act, k)
                    gemm = "GEMM_TILE OS act=0x%03x w=0x%03x k=%d macs=%d" % (act, wa, k, useful)
                e.pm(pbase(o, t), hw.cols)
                e.add("# OS tile o%d, positions %d..%d of rows %d..%d -> pmem %d"
                      % (o, t * hw.rows, t * hw.rows + npos - 1, y0, y0 + r - 1, pbase(o, t)),
                      "CLEAR_OS_ACC",
                      gemm,
                      "DRAIN_OS",
                      "STORE_PSUM 0x%03x %d" % (pbase(o, t), hw.cols))
                e.stats["os_tiles"] += 1
                e.stats["os_chunks"] += chunks
                e.stats["macs"] += useful
        for o in range(g_out):
            for idx, (y, xx) in enumerate(pos):
                t, m = divmod(idx, hw.rows)
                addr = pbase(o, t) + hw.rows - 1 - m        # drain order: OFIFO entry i holds row 7 - i
                e.stats["sfu_windows"] += 1
                e.stats["sfu_accumulations"] += 1
                _emit_pixel_out(e, L, v, P.lout, P.temp_base, o, y, xx, y0, [addr], hw, check, last)
            if L.pool:
                _emit_pool(e, L, v, P.lout, P.temp_base, o, y0, r, hw, check, last)
    if P.lout is not None:
        fill_border(e, P.lout)


# ----------------------------------------------------------------------------- shared SFU output
# Requantize + 2x2 max-pool in one SFU window (REQUANT_POOL, rtl/sfu/sfu.v REQUANT_MAXPOOL): a
# pooled output's four pixels are not requantized into the pool temp one by one and then pooled
# from xmem; one window reads all their pmem words and writes REQUANT(max of the four sums).
# That equals the max of the four codes only if the code is non-decreasing in the sum, i.e.
# M_c >= 0 for every channel of the output group (_pool_fused checks it; other groups keep the
# two-window path). Off by default; tools/compile_model.py --pool-fuse.
SFU_POOL_FUSE = False


def _pool_fused(L: Layer, o: int, hw: HwConfig) -> bool:
    if not (SFU_POOL_FUSE and L.pool == (2, 2) and L.requant is not None):
        return False
    m = np.asarray(L.requant.M)[o * hw.cols:min(L.co, (o + 1) * hw.cols)]
    return bool((m >= 0).all())


def _emit_pixel_out(e: Emitter, L: Layer, v: dict, lout: Layout | None, temp_base: int | None, o: int,
                    y: int, xx: int, y0: int, addrs: list[int], hw: HwConfig, check: str, last: bool,
                    tile: tuple[int, int] | None = None) -> None:
    """The final SFU window of output pixel (y, xx) of output group o over the pmem words `addrs`:
    REQUANT into the next layer's layout (or the pool temp), else the raw sums (ACC_RAW) or their
    ReLU (ACC_RELU) checked on sfp_out. tile = (x0, columns) of a spilled layer's tile: the pool
    temp holds that tile's columns only. A Window output (host spill) is always checked."""
    co_valid = min(hw.cols, L.co - o * hw.cols)
    wo = L.conv_hw[1]
    if L.requant is None:                              # raw outputs, checked on sfp_out
        e.config(sfu_op=0 if L.relu else 1)
        lanes = [int(v["out"][o * 8 + t, y, xx]) if t < co_valid else 0 for t in range(8)]
        e.add("SFU addrs=%s expect=%s" % (_addrs(addrs), vec(lanes, hw.psum_bw)))
        e.stats["sfp_checks"] += 1
        return
    if L.pool and _pool_fused(L, o, hw):
        # REQUANT_POOL of the pooled output emits this pixel's window (or nothing uses it)
        e.stats["sfu_windows"] -= 1
        ph_, pw_ = L.out_hw
        if y < 2 * ph_ and xx < 2 * pw_:
            if not hasattr(e, "fuse_px"):
                e.fuse_px = {}
            e.fuse_px[(o, y, xx)] = list(addrs)
        else:
            e.stats["sfu_accumulations"] -= len(addrs)
        return
    e.config(sfu_op=2)
    if e.params_for != (id(L), o):
        _emit_params(e, L, o)
    host = getattr(lout, "host", False)
    if L.pool:
        dst = temp_base + ((y - y0) * wo + xx if tile is None else (y - y0) * tile[1] + xx - tile[0])
        if dst < hw.xmem_act_base + hw.xmem_act_words:
            e.xact(dst)
        else:
            e.stats["xmem_w_high"] = max(e.stats["xmem_w_high"], dst + 1)
    else:
        dst = lout.at(o, y, xx)
        e.xact(dst)
        e.wrote(dst)
        if host:
            e.stats["host_out_words"] += 1
    want = check == "layer" or (last and not L.pool) or (host and not L.pool)
    codes = v["codes"]
    lanes = [int(codes[o * 8 + t, y, xx]) if t < co_valid else 0 for t in range(8)]
    e.add("REQUANT addrs=%s xwb=0x%03x%s" % (_addrs(addrs), dst, " expect=%s" % vec(lanes, 4) if want else ""))
    e.stats["xmem_checks"] += want


def _emit_pool(e: Emitter, L: Layer, v: dict, lout: Layout, temp_base: int, o: int, y0: int, r: int,
               hw: HwConfig, check: str, last: bool, tile: tuple[int, int] | None = None) -> None:
    """Max-pool the band's pre-pool codes of output group o (temp) into the next layout. tile =
    (x0, columns): a spilled layer's tile, whose temp holds only those columns."""
    k, ps = L.pool
    wo = L.conv_hw[1]
    ph_, pw_ = L.out_hw
    co_valid = min(hw.cols, L.co - o * hw.cols)
    out = v["out"]
    host = getattr(lout, "host", False)
    x0, tw = tile if tile is not None else (0, wo)
    fused = _pool_fused(L, o, hw)
    for py in range(ph_):
        if not (py * ps >= y0 and py * ps + k <= y0 + r):
            continue
        if fused:
            e.config(sfu_op=2)
            if e.params_for != (id(L), o):
                _emit_params(e, L, o)
            for px in range(pw_):
                if tile is not None and not (px * ps >= x0 and px * ps + k <= x0 + tw):
                    continue
                groups = [e.fuse_px.pop((o, py * ps + dy, px * ps + dx)) for dy in range(k) for dx in range(k)]
                dst = lout.at(o, py, px)
                e.xact(dst)
                e.wrote(dst)
                e.stats["sfu_windows"] += 1
                e.stats["rq_pool_windows"] += 1
                if host:
                    e.stats["host_out_words"] += 1
                want = check == "layer" or last or host
                lanes = [int(out[o * 8 + t, py, px]) if t < co_valid else 0 for t in range(8)]
                e.add("REQUANT_POOL addrs=%s xwb=0x%03x%s" % (";".join(_addrs(g) for g in groups), dst,
                                                            " expect=%s" % vec(lanes, 4) if want else ""))
                e.stats["xmem_checks"] += want
            continue
        e.config(sfu_op=3)
        for px in range(pw_):
            if tile is not None and not (px * ps >= x0 and px * ps + k <= x0 + tw):
                continue
            win = [temp_base + (py * ps + dy - y0) * tw + (px * ps + dx - x0) for dy in range(k) for dx in range(k)]
            dst = lout.at(o, py, px)
            e.xact(dst)
            e.wrote(dst)
            e.stats["sfu_windows"] += 1
            e.stats["sfu_accumulations"] += len(win)
            if host:
                e.stats["host_out_words"] += 1
            e.add("POOL addrs=%s xwb=0x%03x" % (",".join("0x%03x" % a for a in win), dst))
            if check == "layer" or last or host:
                lanes = [int(out[o * 8 + t, py, px]) if t < co_valid else 0 for t in range(8)]
                e.add("XMEM_CHECK 0x%03x %s" % (dst, vec(lanes, 4)))
                e.stats["xmem_checks"] += 1


def _input_words(xpad: np.ndarray, g: int, y_lo: int, y_hi: int) -> list[str]:
    """Words of padded rows y_lo..y_hi-1 of channel group g (xpad: [8*groups, PH, PW])."""
    return [vec(xpad[8 * g:8 * g + 8, y, x], 4) for y in range(y_lo, y_hi) for x in range(xpad.shape[2])]


def _emit_layer(e: Emitter, L: Layer, v: dict, P: Plan, hw: HwConfig, check: str, last: bool,
                host_input: bool = False, input_name: str = "input") -> None:
    ho, wo = L.conv_hw
    s = L.stride
    g_in, g_out = math.ceil(L.ci / hw.rows), math.ceil(L.co / hw.cols)
    rows, cnt, n_pass, cap, batches = P.rows, P.cnt, P.n_pass, P.cap, P.batches
    lin, lout = P.lin, P.lout
    passes = [(g, kh, kw) for g in range(g_in) for kh in range(L.kh) for kw in range(L.kw)]
    e.config(mode=0)                                   # waits for quiet: a layer boundary
    e.add("# ---- %s (%s): in %s -> %d x %dx%d%s; %d output group(s) x %d pass(es); bands of %d row(s), "
          "%d batch(es), %d pixels per pass%s%s%s"
          % (L.name, L.kind, L.in_shape, L.co, ho, wo, ", pool %s" % (L.pool,) if L.pool else "",
             g_out, n_pass, rows, batches, cnt, " (gathered)" if P.gather else "",
             ", streamed input" if P.stream else "",
             ", maps overlap (liveness checked)" if P.overlap else ""))

    xpad = None
    if host_input:
        xin = v["in"]
        xpad = np.zeros((8 * g_in, xin.shape[1] + 2 * L.pad, xin.shape[2] + 2 * L.pad), dtype=np.int64)
        xpad[:xin.shape[0], L.pad:L.pad + xin.shape[1], L.pad:L.pad + xin.shape[2]] = xin
        if not P.stream:
            e.add("# input %s %s -> xmem 0x%03x (%d words, pad %d)"
                  % (input_name, tuple(xin.shape), lin.base, lin.words, L.pad))
            e.xact(lin.base, lin.words)
            for g in range(g_in):
                e.load(lin.addr(g, 0, 0), _input_words(xpad, g, 0, lin.ph))
                e.stats["host_in_words"] += lin.ph * lin.pw
    e.config(act_signed=1 if L.signed_in else 0)

    # weights: the whole layer if it fits, else per output group, else per chunk of passes
    wslots = hw.xmem_w_words // 8
    resident: dict = {}

    def ensure_weights(o, seq, k):
        key = (o,) + seq[k]
        if key in resident:
            return resident[key]
        if g_out * n_pass <= wslots:
            todo = [(oo,) + p for oo in range(g_out) for p in passes]
        elif n_pass <= wslots:
            todo = [(o,) + p for p in passes]
        else:
            todo = [(o,) + p for p in seq[k:k + wslots]]
        resident.clear()
        e.add("# weights of %d pass(es) -> xmem 0x%03x" % (len(todo), hw.xmem_w_base))
        for n, kk in enumerate(todo):
            resident[kk] = hw.xmem_w_base + 8 * n
            e.load(resident[kk], weight_words(L, *kk, hw))
        e.stats["xmem_w_high"] = max(e.stats["xmem_w_high"], hw.xmem_w_base + 8 * len(todo))
        return resident[key]

    part_base = hw.pmem_words - rows * wo
    for y0 in range(0, ho, rows):
        r = min(rows, ho - y0)
        rows_in = (r - 1) * s + L.kh
        if P.stream:
            e.add("# input rows %d..%d of the band -> xmem 0x%03x" % (y0 * s, y0 * s + rows_in - 1, lin.base))
            for g in range(g_in):
                e.xact(lin.addr(g, 0, 0), rows_in * lin.pw)
                e.load(lin.addr(g, 0, 0), _input_words(xpad, g, y0 * s, y0 * s + rows_in))
                e.stats["host_in_words"] += rows_in * lin.pw
            src = lambda g, yy, xx, y0=y0: lin.addr(g, yy - y0 * s, xx)
        else:
            src = lin.addr
        n_real = (r - 1) * s * lin.pw + (wo - 1) * s + 1
        needed = {dy * s * lin.pw + dx * s for dy in range(r) for dx in range(wo)}
        for o in range(g_out):
            co_valid = min(8, L.co - o * 8)
            for b in range(batches):
                seq = passes[b * cap:(b + 1) * cap]
                for j, (g, kh, kw) in enumerate(seq):
                    waddr = ensure_weights(o, seq, j)
                    ci_valid = min(8, L.ci - g * 8)
                    base = j * cnt
                    start = src(g, y0 * s + kh, kw)
                    if not e.just_reset:
                        e.add("RESET 1")
                    e.just_reset = False
                    e.add("# pass o%d g%d k(%d,%d) rows %d..%d -> pmem %d" % (o, g, kh, kw, y0, y0 + r - 1, base),
                          "PRELOAD_W 0x%03x 8" % waddr)
                    e.stats["weight_loads"] += 1
                    e.stats["array_passes"] += 1
                    if P.gather:                    # only the used pixels, psums at base + (y - y0) * Wo + x
                        pix = [src(g, (y0 + dy) * s + kh, dx * s + kw) for dy in range(r) for dx in range(wo)]
                        for off in range(0, len(pix), hw.fifo_depth):
                            chunk = pix[off:off + hw.fifo_depth]
                            useful = len(chunk) * ci_valid * co_valid
                            for a in chunk:
                                e.xact(a)
                                e.read(a, 1)
                            e.pm(base + off, len(chunk))
                            e.add("GEMM_TILE WS pix=%s macs=%d" % (_addrs(chunk), useful),
                                  "STORE_PSUM 0x%03x %d" % (base + off, len(chunk)))
                            e.stats["gemm_bursts"] += 1
                            e.stats["macs"] += useful
                        continue
                    for off in range(0, n_real, hw.fifo_depth):
                        n = min(hw.fifo_depth, n_real - off)
                        useful = sum(1 for q in range(off, off + n) if q in needed) * ci_valid * co_valid
                        e.xact(start + off, n)
                        e.pm(base + off, n)
                        e.read(start + off, n)
                        e.add("GEMM_TILE WS act=0x%03x n=%d macs=%d" % (start + off, n, useful),
                              "STORE_PSUM 0x%03x %d" % (base + off, n))
                        e.stats["gemm_bursts"] += 1
                        e.stats["macs"] += useful
                final = b == batches - 1
                for y in range(y0, y0 + r):
                    for xx in range(wo):
                        off = (y - y0) * wo + xx if P.gather else (y - y0) * s * lin.pw + xx * s
                        addrs = [j * cnt + off for j in range(len(seq))]
                        paddr = part_base + (y - y0) * wo + xx
                        if b > 0:
                            addrs.append(paddr)
                        e.stats["sfu_windows"] += 1
                        e.stats["sfu_accumulations"] += len(addrs)
                        if not final:                       # raw partial sum back to pmem
                            e.config(sfu_op=1)
                            e.pm(paddr)
                            e.add("SFU addrs=%s wb=%d" % (_addrs(addrs), paddr))
                        else:
                            _emit_pixel_out(e, L, v, lout, P.temp_base, o, y, xx, y0, addrs, hw, check, last)
            if L.pool:
                _emit_pool(e, L, v, lout, P.temp_base, o, y0, r, hw, check, last)
    if lout is not None:
        fill_border(e, lout)            # the next layer's zero border, after the last input read


def _emit_layer_spill(e: Emitter, L: Layer, v: dict, P: SpillPlan, hw: HwConfig, check: str, last: bool,
                      input_name: str = "input") -> None:
    """A spilled WS layer (SpillPlan): tiles of P.rows x P.cols output pixels; the host loads the
    real input pixels of the tile (in_host: all groups once per tile, or one batch's groups per
    output group and batch, the next batch's words going in before the previous batch's
    partial-sum windows, which use only pmem); per output group the passes (gathered, every
    padding pixel reading the zero word), the SFU windows and the tile's max-pool, with the codes
    written to the resident map or to the host window."""
    ho, wo = L.conv_hw
    s = L.stride
    _, h, w = L.in_shape
    g_in, g_out = math.ceil(L.ci / hw.rows), math.ceil(L.co / hw.cols)
    R, C, cnt, n_pass, cap, batches, gb = P.rows, P.cols, P.cnt, P.n_pass, P.cap, P.batches, P.gb
    lout = P.lout
    passes = [(g, kh, kw) for g in range(g_in) for kh in range(L.kh) for kw in range(L.kw)]
    e.config(mode=0)                                   # waits for quiet: a layer boundary
    e.add("# ---- %s (%s, host spill): in %s -> %d x %dx%d%s; %d output group(s) x %d pass(es); tiles of %dx%d, "
          "%d batch(es) of <= %d pass(es); input %s; output %s"
          % (L.name, L.kind, L.in_shape, L.co, ho, wo, ", pool %s" % (L.pool,) if L.pool else "", g_out, n_pass,
             R, C, batches, cap,
             ("from host RAM, %d group(s) per load (buffer 0x%03x, zero word 0x%03x)" % (gb, P.buf_base, P.zero))
             if P.in_host else "resident at xmem 0x%03x" % P.lin.base,
             "to host RAM through the window 0x%03x (%d words)" % (lout.base, lout.words) if isinstance(lout, Window)
             else ("resident at xmem 0x%03x" % lout.base if lout is not None else "raw sums")))
    xpad = None
    if P.in_host:
        xin = v["in"]
        xpad = np.zeros((8 * g_in, h + 2 * L.pad, w + 2 * L.pad), dtype=np.int64)
        xpad[:xin.shape[0], L.pad:L.pad + h, L.pad:L.pad + w] = xin
        if P.prev is not None and check != "layer":
            # the host re-loads a map the previous layer left resident: check it where it stands
            prev = P.prev
            for g in range(g_in):
                for y in range(h):
                    for x in range(w):
                        e.add("XMEM_CHECK 0x%03x %s" % (prev.at(g, y, x),
                                                        vec(xpad[8 * g:8 * g + 8, y + L.pad, x + L.pad], 4)))
                        e.stats["xmem_checks"] += 1
        e.xact(P.zero)
        e.add("# zero word for every padding pixel -> xmem 0x%03x" % P.zero)
        e.load(P.zero, ["00000000"])
    e.config(act_signed=1 if L.signed_in else 0)

    # Weights: all of the layer's passes resident when they fit (loaded once), else a ring of
    # `slots` pass slots in execution order: pass q reads slot q mod slots, and right after pass q
    # the host loads the weights of pass q + slots into that slot, in the xmem cycles the reset
    # tail leaves idle, so the weight stream hides under the passes.
    tiles = _tiles(L, R, C)
    slots = (hw.xmem_w_words - (R * C if P.temp_base is not None and P.temp_base >= hw.xmem_w_base else 0)) // 8
    ring = g_out * n_pass > slots
    order = [(o,) + p for _t in tiles for o in range(g_out) for p in passes] if ring else None
    q_next = [0]

    def slot_load(q):
        e.load(hw.xmem_w_base + 8 * (q % slots), weight_words(L, *order[q], hw))

    if ring:
        n0 = min(slots, len(order))
        e.add("# weight ring: %d slots at xmem 0x%03x, %d passes streamed in execution order"
              % (slots, hw.xmem_w_base, len(order)))
        for q in range(n0):
            slot_load(q)
        e.stats["xmem_w_high"] = max(e.stats["xmem_w_high"], hw.xmem_w_base + 8 * n0)
    else:
        e.add("# weights of %d pass(es) -> xmem 0x%03x" % (g_out * n_pass, hw.xmem_w_base))
        for n, kk in enumerate((oo,) + p for oo in range(g_out) for p in passes):
            e.load(hw.xmem_w_base + 8 * n, weight_words(L, *kk, hw))
        e.stats["xmem_w_high"] = max(e.stats["xmem_w_high"], hw.xmem_w_base + 8 * g_out * n_pass)
    pindex = {p: i for i, p in enumerate(passes)}

    def ensure_weights(o, seq, k):
        if not ring:
            return hw.xmem_w_base + 8 * (o * n_pass + pindex[seq[k]])
        q = q_next[0]
        if order[q] != (o,) + seq[k]:
            raise AssertionError("weight ring out of order at pass %d" % q)
        return hw.xmem_w_base + 8 * (q % slots)

    def after_pass():
        if ring:
            q = q_next[0]
            q_next[0] = q + 1
            if q + slots < len(order):
                slot_load(q + slots)

    part_base = hw.pmem_words - cnt
    loaded = [None]                                   # (tile, first group) the buffer holds

    def load_groups(tile, g0, g1, ya, yn, xa, xn):
        if loaded[0] == (tile, g0):
            return
        loaded[0] = (tile, g0)
        e.add("# input groups %d..%d, padded rows %d..%d cols %d..%d, from the host -> xmem 0x%03x"
              % (g0, g1 - 1, ya, ya + yn - 1, xa, xa + xn - 1, P.buf_base))
        for g in range(g0, g1):
            for yy in range(ya, ya + yn):
                a = P.buf_base + ((g - g0) * P.buf_rows + yy - ya) * P.buf_cols
                e.xact(a, xn)
                e.load(a, [vec(xpad[8 * g:8 * g + 8, yy, xx], 4) for xx in range(xa, xa + xn)])
                e.stats["host_in_words"] += xn

    for ti, (y0, x0, r, c) in enumerate(tiles):
        ya, yn = _real(L, y0 * s, (r - 1) * s + L.kh, h)
        xa, xn = _real(L, x0 * s, (c - 1) * s + L.kw, w)
        if P.in_host:
            def src(g, yy, xx, ya=ya, xa=xa, yn=yn, xn=xn):
                if ya <= yy < ya + yn and xa <= xx < xa + xn:
                    return P.buf_base + ((g % gb) * P.buf_rows + yy - ya) * P.buf_cols + xx - xa
                return P.zero
            e.add("# tile: output rows %d..%d cols %d..%d" % (y0, y0 + r - 1, x0, x0 + c - 1))
            if gb == g_in:
                load_groups(ti, 0, g_in, ya, yn, xa, xn)
        else:
            src = P.lin.addr
        for o in range(g_out):
            co_valid = min(8, L.co - o * 8)
            for b in range(batches):
                seq = passes[b * cap:(b + 1) * cap]
                if P.in_host and gb < g_in:
                    load_groups(ti, b * gb, min(g_in, (b + 1) * gb), ya, yn, xa, xn)
                for j, (g, kh, kw) in enumerate(seq):
                    waddr = ensure_weights(o, seq, j)
                    ci_valid = min(8, L.ci - g * 8)
                    base = j * cnt
                    if not e.just_reset:
                        e.add("RESET 1")
                    e.just_reset = False
                    e.add("# pass o%d g%d k(%d,%d) tile (%d,%d) -> pmem %d" % (o, g, kh, kw, y0, x0, base),
                          "PRELOAD_W 0x%03x 8" % waddr)
                    e.stats["weight_loads"] += 1
                    e.stats["array_passes"] += 1
                    pix = [src(g, (y0 + dy) * s + kh, (x0 + dx) * s + kw) for dy in range(r) for dx in range(c)]
                    for off in range(0, len(pix), hw.fifo_depth):
                        chunk = pix[off:off + hw.fifo_depth]
                        useful = len(chunk) * ci_valid * co_valid
                        for a in chunk:
                            e.xact(a)
                        e.pm(base + off, len(chunk))
                        e.add("GEMM_TILE WS pix=%s macs=%d" % (_addrs(chunk), useful),
                              "STORE_PSUM 0x%03x %d" % (base + off, len(chunk)))
                        e.stats["gemm_bursts"] += 1
                        e.stats["macs"] += useful
                    after_pass()
                final = b == batches - 1
                if P.in_host and gb < g_in and not final:
                    # the next batch's input under this batch's partial-sum windows (pmem only)
                    load_groups(ti, (b + 1) * gb, min(g_in, (b + 2) * gb), ya, yn, xa, xn)
                for y in range(y0, y0 + r):
                    for xx in range(x0, x0 + c):
                        off = (y - y0) * c + xx - x0
                        addrs = [j * cnt + off for j in range(len(seq))]
                        paddr = part_base + off
                        if b > 0:
                            addrs.append(paddr)
                        e.stats["sfu_windows"] += 1
                        e.stats["sfu_accumulations"] += len(addrs)
                        if not final:
                            e.config(sfu_op=1)
                            e.pm(paddr)
                            e.add("SFU addrs=%s wb=%d" % (_addrs(addrs), paddr))
                        else:
                            _emit_pixel_out(e, L, v, lout, P.temp_base, o, y, xx, y0, addrs, hw, check, last,
                                            tile=(x0, c))
            if L.pool:
                _emit_pool(e, L, v, lout, P.temp_base, o, y0, r, hw, check, last, tile=(x0, c))
    if lout is not None:
        fill_border(e, lout)            # a resident next map's zero border (a Window has none)


def _emit_params(e: Emitter, L: Layer, o: int) -> None:
    rq = L.requant
    ch = range(o * 8, min(L.co, o * 8 + 8))
    e.add("PARAMS m=%s b=%s s=%d" % (",".join(str(int(rq.M[c])) for c in ch),
                                     ",".join(str(int(rq.B[c])) for c in ch), int(rq.S[o])))
    e.stats["bus_words"] += 13
    e.stats["param_loads"] += 1
    e.params_for = (id(L), o)


def program_text(prog: Program) -> str:
    return "\n".join(prog.commands) + "\n"


def write_cmd(prog: Program, path: str) -> None:
    """Write the command file for tools/assemble_prog.py."""
    with open(path, "w", newline="\n") as f:
        f.write(program_text(prog))
