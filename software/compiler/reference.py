"""Bit-exact integer interpreter of an ir.Graph. OWNER: frontend (see README.md).
It defines what the hardware must produce; the backend's checks come from it.

Arithmetic (numpy only, no torch):
  conv / linear  acc = sum w * x over zero-padded input codes. The GEMM runs in float64 on
                 integer values: every product and partial sum is an integer of magnitude
                 < 2^25 << 2^53, so the result is exact whatever the summation order, and
                 is converted to int64.
  requant        code = clamp(round_half_even((M_c*acc + B_c) >> S_tile), 0, 15) in int64,
                 the formula of qvgg.requant.requant_code (tested against it).
  max-pool       2x2 stride 2 on the codes (floor for odd sizes, as torch).
  conv relu      a Conv without requant but with `relu` outputs max(acc, 0) (raw, ACC_RELU).
  linear         flattens [C, H, W] in C, H, W order (torch.flatten), raw int64 sums out
                 unless the op has a requant.
"""
from __future__ import annotations

import numpy as np

from .ir import Conv, Graph, Linear, Requant

TILE = 8
CODE_MAX = 15


def round_half_even_shift(v: np.ndarray, s: np.ndarray) -> np.ndarray:
    """round_half_even(v / 2^s) elementwise; v int64 (any sign), s int64 in 0..63."""
    v = np.asarray(v, dtype=np.int64)
    s = np.asarray(s, dtype=np.int64)
    q = np.right_shift(v, s)                                   # arithmetic: floor(v / 2^s)
    rem = np.bitwise_and(v, np.invert(np.left_shift(np.int64(-1), s)))   # 0 <= rem < 2^s
    half = np.where(s > 0, np.left_shift(np.int64(1), np.maximum(s - 1, 0)), 0)
    up = (s > 0) & ((rem > half) | ((rem == half) & (np.bitwise_and(q, 1) == 1)))
    return q + up.astype(np.int64)


def requant(acc: np.ndarray, rq: Requant, code_max: int = CODE_MAX) -> np.ndarray:
    """acc int64 [N, C, ...] -> codes int64, one S per TILE channels."""
    acc = np.asarray(acc, dtype=np.int64)
    c = acc.shape[1]
    if rq.M.shape != (c,) or rq.B.shape != (c,) or rq.S.shape != (-(-c // TILE),):
        raise ValueError(f"requant constants M{rq.M.shape} B{rq.B.shape} S{rq.S.shape} for {c} channels")
    view = (1, c) + (1,) * (acc.ndim - 2)
    M = rq.M.astype(np.int64).reshape(view)
    B = rq.B.astype(np.int64).reshape(view)
    S = np.repeat(rq.S.astype(np.int64), TILE)[:c].reshape(view)
    v = acc * M + B                       # |acc| < 2^24, |M| < 2^15, |B| < 2^31: fits int64
    return np.clip(round_half_even_shift(v, S), 0, code_max)


def conv_acc(x: np.ndarray, w: np.ndarray, stride: int = 1, padding: int = 0) -> np.ndarray:
    """x int64 [N, Ci, H, W], w int64 [Co, Ci, K, K] -> acc int64 [N, Co, Ho, Wo]."""
    k = w.shape[2]
    xp = np.pad(x.astype(np.float64), ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (k, k), axis=(2, 3))[:, :, ::stride, ::stride]
    acc = np.tensordot(win, w.astype(np.float64), axes=([1, 4, 5], [1, 2, 3]))   # [N, Ho, Wo, Co]
    return np.rint(acc).astype(np.int64).transpose(0, 3, 1, 2)


def linear_acc(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """x int64 [N, C, H, W] (or [N, F]) -> acc int64 [N, N_out, 1, 1]; flatten in C, H, W order."""
    flat = x.reshape(x.shape[0], -1).astype(np.float64)
    acc = flat @ w.astype(np.float64).T
    return np.rint(acc).astype(np.int64)[:, :, None, None]


def maxpool2(x: np.ndarray) -> np.ndarray:
    n, c, h, w = x.shape
    h2, w2 = h // 2, w // 2
    return x[:, :, :2 * h2, :2 * w2].reshape(n, c, h2, 2, w2, 2).max(axis=(3, 5))


def _check_range(name, a, psum_bw):
    if psum_bw is not None and a.size:
        lim = 1 << (psum_bw - 1)
        lo, hi = int(a.min()), int(a.max())
        if lo < -lim or hi > lim - 1:
            raise OverflowError(f"{name}: acc range [{lo}, {hi}] exceeds psum_bw={psum_bw}")


def run(graph: Graph, x: np.ndarray, psum_bw: int | None = None,
        keep_acc: bool = False) -> dict[str, np.ndarray]:
    """x: int64 input codes of graph.input.shape, or a batch [N, *shape]. Returns every tensor
    by name (int64 codes, or raw int64 sums for a Linear without requant), batched like x.

    psum_bw: raise OverflowError if any accumulator leaves the signed psum_bw range.
    keep_acc: also return "<op>:acc" (raw sums before requant) and "<op>:prepool" (codes
    before the max-pool) for each op, for debugging the backend."""
    x = np.asarray(x)
    shape = tuple(graph.input.shape)
    single = x.shape == shape
    if not single and x.shape[1:] != shape:
        raise ValueError(f"input shape {x.shape} != {shape} or [N, *{shape}]")
    if not np.issubdtype(x.dtype, np.integer) and not np.array_equal(x, np.round(x)):
        raise ValueError("input codes must be integers")
    x = x.astype(np.int64)
    lo, hi = (-8, 7) if graph.input.signed else (0, CODE_MAX)
    if x.size and (x.min() < lo or x.max() > hi):
        raise ValueError(f"input codes outside [{lo}, {hi}] (signed={graph.input.signed})")
    xb = x[None] if single else x
    out = {graph.input.name: xb}
    for op in graph.ops:
        steps = run_op(op, out[op.inp], psum_bw)
        if keep_acc:
            out[op.name + ":acc"] = steps["acc"]
            out[op.name + ":prepool"] = steps["prepool"]
        y = steps["out"]
        want = tuple(graph.tensor(op.out).shape)
        if y.shape[1:] != want:
            raise AssertionError(f"{op.name}: output {y.shape[1:]} != graph tensor {want}")
        out[op.out] = y
    return {k: (v[0] if single else v) for k, v in out.items()}


def run_op(op: Conv | Linear, x: np.ndarray, psum_bw: int | None = None) -> dict[str, np.ndarray]:
    """One op on a batch of input codes x [N, C, H, W] (int64). Returns {"acc": raw sums,
    "prepool": codes before the max-pool (= acc without requant), "out": the op's output}."""
    x = np.asarray(x, dtype=np.int64)
    if isinstance(op, Conv):
        acc = conv_acc(x, op.w, op.stride, op.padding)
    elif isinstance(op, Linear):
        acc = linear_acc(x, op.w)
    else:
        raise TypeError(f"unknown op {type(op).__name__}")
    _check_range(op.name, acc, psum_bw)
    pre = acc if op.requant is None else requant(acc, op.requant)
    if op.requant is None and getattr(op, "relu", False):
        pre = np.maximum(acc, 0)                  # raw output with ReLU (Conv.relu, ACC_RELU)
    y = pre
    if isinstance(op, Conv) and op.pool is not None:
        if op.requant is None:
            raise ValueError(f"{op.name}: max-pool needs requantized codes")
        y = maxpool2(pre)
    return {"acc": acc, "prepool": pre, "out": y}


def logits(graph: Graph, outputs: dict[str, np.ndarray]) -> np.ndarray:
    """Host side of the last Linear: acc * scale + bias (float64), shape [N, N_out] or [N_out]."""
    op = graph.ops[-1]
    if not isinstance(op, Linear) or op.scale is None:
        raise ValueError("the graph's last op is not a raw-sum Linear with a host scale")
    acc = outputs[op.out]
    acc = acc.reshape(acc.shape[:-3] + (-1,)).astype(np.float64)
    return acc * op.scale + op.bias
