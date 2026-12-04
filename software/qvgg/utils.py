from __future__ import annotations

import contextlib
import copy
import csv
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn as nn


def available_cpu_count() -> int:
    """Return CPUs available to the process on platforms with or without affinity APIs."""
    get_affinity = getattr(os, "sched_getaffinity", None)
    return len(get_affinity(0)) if get_affinity is not None else (os.cpu_count() or 1)


def set_tf32(enabled: bool):
    """Uses only the new fp32_precision API (mixing with legacy allow_tf32 raises)."""
    p = "tf32" if enabled else "ieee"
    torch.backends.cuda.matmul.fp32_precision = p
    torch.backends.cudnn.conv.fp32_precision = p


def get_tf32() -> bool:
    return torch.backends.cudnn.conv.fp32_precision == "tf32"


@contextlib.contextmanager
def strict_fp32():
    """TF32 off for the duration (no autocast should be active inside)."""
    m, c = torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision
    set_tf32(False)
    try:
        yield
    finally:
        torch.backends.cuda.matmul.fp32_precision = m
        torch.backends.cudnn.conv.fp32_precision = c


@contextlib.contextmanager
def exact_fp64():
    """For float64 forwards whose GEMM operands are small integers: disable cuDNN (whose
    FFT/Winograd algorithms are not exact) and oneDNN, so convs run as im2col + FP64 GEMM.
    Products and sums of integers below 2^53 are then exact, independent of order."""
    cudnn, mkldnn = torch.backends.cudnn.enabled, torch.backends.mkldnn.enabled
    torch.backends.cudnn.enabled = False
    torch.backends.mkldnn.enabled = False
    try:
        with strict_fp32():
            yield
    finally:
        torch.backends.cudnn.enabled = cudnn
        torch.backends.mkldnn.enabled = mkldnn


def autocast_ctx(amp: str, device="cuda"):
    if amp == "bf16":
        return torch.autocast(device_type=device, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def atomic_save(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def unwrap(model: nn.Module) -> nn.Module:
    return getattr(model, "_orig_mod", model)


class ModelEMA:
    """EMA of parameters *and* floating-point buffers (BN running stats are averaged
    too, so the EMA model's BN statistics track its own smoothed weights); integer buffers
    (num_batches_tracked, LSQ `initialized`) are copied. Decay warms up as
    min(decay, (1 + n) / (10 + n)) so early updates aren't dominated by the random init."""

    def __init__(self, model: nn.Module, decay: float):
        self.module = copy.deepcopy(unwrap(model)).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0
        self._cache = None  # (id(model), tensor lists); state_dict tensors alias live storage

    def _pairs(self, model):
        m = unwrap(model)
        if self._cache is not None and self._cache[0] == id(m):
            return self._cache[1]
        src = m.state_dict(keep_vars=False)
        dst = self.module.state_dict()
        f_src, f_dst, o_src, o_dst = [], [], [], []
        for k, v in dst.items():
            (f_dst if v.dtype.is_floating_point else o_dst).append(v)
            (f_src if v.dtype.is_floating_point else o_src).append(src[k])
        self._cache = (id(m), (f_src, f_dst, o_src, o_dst))
        return self._cache[1]

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        f_src, f_dst, o_src, o_dst = self._pairs(model)
        torch._foreach_lerp_(f_dst, f_src, 1.0 - d)
        for a, b in zip(o_dst, o_src):
            a.copy_(b)

    @torch.no_grad()
    def copy_from(self, model):
        self.module.load_state_dict(unwrap(model).state_dict())

    def state_dict(self):
        return {"module": self.module.state_dict(), "updates": self.updates, "decay": self.decay}

    def load_state_dict(self, sd):
        self.module.load_state_dict(sd["module"])
        self.updates = sd["updates"]


class CSVLogger:
    def __init__(self, path, fields):
        self.path, self.fields = Path(path), fields
        if not self.path.exists():
            with open(self.path, "w", newline="") as f:
                csv.writer(f).writerow(fields)

    def log(self, row: dict):
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([row.get(k, "") for k in self.fields])


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
