"""Shared types of the w284 compiler. Every stage imports these; change them only with the
other stages' owners (see software/compiler/README.md).

The numeric contract is the trained model's (software/qvgg/quant.py, hardware/docs/interfaces.md
section 9): weights are signed 4-bit codes -8..7, activations unsigned 4-bit codes 0..15 except
signed -8..7 where `Tensor.signed` is set (a network's first layer), zero points are 0, and
requantization is code = clamp(round_half_even((M*acc + B) >> S), 0, 15) with one S per
8-channel output tile (software/qvgg/requant.py, interfaces.md section 7).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class HwConfig:
    """What one core offers. Defaults are the RTL on main (interfaces.md sections 2, 7, 8)."""
    rows: int = 8                  # array rows = input channels per WS pass
    cols: int = 8                  # array columns = output channels per WS pass
    bw: int = 4                    # operand code width
    psum_bw: int = 24              # build width; 24 covers every layer a compiled model needs
    fifo_depth: int = 64           # L0 / IFIFO / OFIFO entries; a WS burst is at most 64 pixels
    xmem_words: int = 2048         # 32-bit words, one port
    xmem_act_base: int = 0x000     # activations (and SFU code write-back) live in 0x000..0x3FF
    xmem_act_words: int = 1024
    xmem_w_base: int = 0x400       # weights live in 0x400..0x7FF
    xmem_w_words: int = 1024
    pmem_words: int = 2048         # psum SRAM words of cols * psum_bw bits, one port
    mult_bits: int = 16            # SFU constants (sfu_params.v)
    bias_bits: int = 32
    shift_bits: int = 6
    requant_latency: int = 2       # code_out valid in the 2nd cycle after the last acc (PR #13)
    weight_rearm: bool = False     # optional core configuration (rtl/array/mac_tile.v weight_rearm = 1):
                                   # weights reload without a reset; programs assembled with --rearm


@dataclass
class Tensor:
    """A feature map of integer codes, channels-first [C, H, W] (a vector is [C, 1, 1])."""
    name: str
    shape: tuple[int, int, int]
    signed: bool = False           # signed codes -8..7 (act_signed = 1), else unsigned 0..15


@dataclass
class Conv:
    """Conv2d on codes: acc[o, y, x] = sum_{c, kh, kw} w[o, c, kh, kw] * x_pad[c, y*stride+kh, x*stride+kw].
    Followed by `requant` (the next layer's input codes); without requant the output is the raw
    sums (a graph's last op only), or max(acc, 0) when `relu` is set (the M1 squeezed layer:
    the course's ReLU'd sums, SFU ACC_RELU)."""
    name: str
    inp: str
    out: str
    w: np.ndarray                  # int64 [Co, Ci, Kh, Kw], values -8..7
    stride: int = 1
    padding: int = 0
    requant: "Requant | None" = None
    pool: "MaxPool | None" = None  # 2x2 stride-2 max-pool on the requantized codes, if any
    relu: bool = False             # raw output only (requant None): ReLU of the raw sums


@dataclass
class Linear:
    """Fully connected on a flattened [C*H*W] code vector (flatten order = torch's C, H, W).
    Raw integer sums out; the host applies `scale` and `bias` to get float logits."""
    name: str
    inp: str
    out: str
    w: np.ndarray                  # int64 [N_out, N_in], values -8..7
    scale: np.ndarray | None = None    # float64 [N_out]: logits = acc * scale + bias (host side)
    bias: np.ndarray | None = None     # float64 [N_out]
    requant: "Requant | None" = None   # set only if a later layer consumes the codes


@dataclass
class Requant:
    """Per output channel M, B and one S per 8-channel tile (len(S) = ceil(Co / 8))."""
    M: np.ndarray                  # int64 [Co], fits mult_bits signed
    B: np.ndarray                  # int64 [Co], fits bias_bits signed
    S: np.ndarray                  # int64 [ceil(Co/8)], 0 .. 2^shift_bits - 1


@dataclass
class MaxPool:
    kernel: int = 2
    stride: int = 2


Op = Conv | Linear


@dataclass
class Graph:
    """A sequential network: ops run in list order, each consuming the previous output."""
    name: str
    input: Tensor
    ops: list[Op] = field(default_factory=list)
    tensors: dict[str, Tensor] = field(default_factory=dict)   # every tensor by name, input included

    def tensor(self, name: str) -> Tensor:
        return self.tensors[name]


@dataclass
class Program:
    """Backend output: a command file for tools/assemble_prog.py plus what it computes."""
    name: str
    commands: list[str]            # one command-file line each (no trailing newline)
    psum_bw: int
    final_output: str              # tensor name the last checks compare
    stats: dict = field(default_factory=dict)   # passes, weight loads, SFU ops, xmem/pmem high water, ...
