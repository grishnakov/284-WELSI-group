"""Example 4-bit models for the compiler, small enough for RTL simulation. OWNER: frontend.

    from compiler import models
    m = models.load("lenet16")            # trained checkpoint (compiler/checkpoints/), eval mode
    m = models.load("vgg16_sq")           # the course model: checkpoint from $W284_VGG_CKPT
    x = models.prepare(models.spec("lenet16"), x_uint8)   # host preprocessing of CIFAR images
    g = frontend.from_torch(m, models.spec("lenet16").input_shape, "lenet16")

Every model is an nn.Sequential of qvgg.quant layers, so frontend.from_torch lowers it.
`prep` is the host preprocessing from CIFAR uint8 [N, 3, 32, 32] to the model's float input:
  norm       CIFAR mean/std normalisation (as the VGG), 3x32x32, signed first-layer codes
  norm_half  normalisation then 2x2 average pooling to 3x16x16, signed first-layer codes
  unit_half  x / 255 in [0, 1] then 2x2 average pooling to 3x16x16, unsigned first-layer codes
Training: compiler/train_examples.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from qvgg.data import CIFAR_MEAN, CIFAR_STD
from qvgg.quant import QConv2d, QLinear, set_quant_enabled

CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"


def _cbr(ci, co, k=3, p=1, pool=False, first=False, signed=True):
    """QConv2d -> BN -> ReLU [-> MaxPool2d(2, 2)]."""
    layers = [QConv2d(ci, co, k, padding=p, bias=False, a_signed=(first and signed)),
              nn.BatchNorm2d(co), nn.ReLU()]
    return layers + ([nn.MaxPool2d(2, 2)] if pool else [])


def lenet16() -> nn.Sequential:
    """3x16x16 -> conv 16 /2 -> conv 16 /2 -> conv 32 /2 -> FC 128 -> 10."""
    return nn.Sequential(*_cbr(3, 16, pool=True, first=True), *_cbr(16, 16, pool=True),
                         *_cbr(16, 32, pool=True), nn.Flatten(), QLinear(32 * 2 * 2, 10))


def lenet32() -> nn.Sequential:
    """3x32x32 -> conv 16 /2 -> conv 32 /2 -> conv 32 /2 -> FC 512 -> 10."""
    return nn.Sequential(*_cbr(3, 16, pool=True, first=True), *_cbr(16, 32, pool=True),
                         *_cbr(32, 32, pool=True), nn.Flatten(), QLinear(32 * 4 * 4, 10))


def mlp() -> nn.Sequential:
    """3x16x16 flattened -> FC 64 (+bias, no BN) -> FC 32 (BN) -> FC 10."""
    return nn.Sequential(nn.Flatten(),
                         QLinear(768, 64, bias=True, a_signed=True), nn.ReLU(),
                         QLinear(64, 32, bias=False), nn.BatchNorm1d(32), nn.ReLU(),
                         QLinear(32, 10))


def bottleneck() -> nn.Sequential:
    """Unsigned 3x16x16 input; 3x3 / 1x1 bottlenecks and one padding-0 conv:
    conv3 16 /2 -> conv1 8 -> conv3 16 /2 -> conv1 32 -> conv3 p0 32 (4x4 -> 2x2) -> FC 128 -> 10."""
    return nn.Sequential(*_cbr(3, 16, pool=True, first=True, signed=False),
                         *_cbr(16, 8, k=1, p=0), *_cbr(8, 16, pool=True),
                         *_cbr(16, 32, k=1, p=0), *_cbr(32, 32, k=3, p=0),
                         nn.Flatten(), QLinear(32 * 2 * 2, 10))


@dataclass(frozen=True)
class Spec:
    name: str
    make: Callable[[], nn.Module]
    input_shape: tuple[int, int, int]
    prep: str
    description: str


REGISTRY: dict[str, Spec] = {s.name: s for s in [
    Spec("lenet16", lenet16, (3, 16, 16), "norm_half", "3 conv (16,16,32) + max-pool, FC; 16x16 input"),
    Spec("lenet32", lenet32, (3, 32, 32), "norm", "3 conv (16,32,32) + max-pool, FC; full 32x32 input"),
    Spec("mlp", mlp, (3, 16, 16), "norm_half", "3 FC layers (768-64-32-10), bias and BN1d variants"),
    Spec("bottleneck", bottleneck, (3, 16, 16), "unit_half",
         "3x3/1x1 bottleneck convs, a padding-0 conv, unsigned input codes"),
]}


def _vgg16_sq() -> nn.Module:
    from qvgg.models import build_model, make_model_cfg
    return build_model(make_model_cfg("vgg16_sq"), quant=True)


# The course model itself (docs/vgg16_full.md): too large for RTL simulation in Icarus, and its
# checkpoint is not in the repository. Not one of the example models (REGISTRY: training, --all).
VGG16_SQ = Spec("vgg16_sq", _vgg16_sq, (3, 32, 32), "norm",
                "the course's 4-bit VGG16 with the squeezed 8->8 layer (13 conv, FC; host spill)")
LARGE: dict[str, Spec] = {VGG16_SQ.name: VGG16_SQ}
VGG_CKPT_ENV = "W284_VGG_CKPT"
VGG_CKPT_SHA256 = "62c5f52d"          # prefix of software/final/vgg16_sq_4b.pt (README "Verified")


def spec(name: str) -> Spec:
    if name in LARGE:
        return LARGE[name]
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; have {sorted(REGISTRY) + sorted(LARGE)}")
    return REGISTRY[name]


def vgg_checkpoint(path=None) -> Path:
    """The VGG16-sq checkpoint: `path`, else $W284_VGG_CKPT, else software/final/vgg16_sq_4b.pt
    (where software/reproduce.sh writes it). It is not in the repository."""
    import os
    p = Path(path or os.environ.get(VGG_CKPT_ENV) or Path(__file__).resolve().parents[1] / "final" / "vgg16_sq_4b.pt")
    if not p.is_file():
        raise FileNotFoundError(f"VGG16-sq checkpoint not found at {p}: set ${VGG_CKPT_ENV} to vgg16_sq_4b.pt "
                                f"(sha256 {VGG_CKPT_SHA256}..., written by software/reproduce.sh; not in the repository)")
    return p


def build(name: str, quant: bool = True) -> nn.Module:
    """Fresh (untrained, uncalibrated) model; quantization enabled by default."""
    return set_quant_enabled(spec(name).make(), quant)


def ckpt_path(name: str) -> Path:
    if name in LARGE:
        return vgg_checkpoint()
    return CKPT_DIR / f"{name}.pt"


def load(name: str, path=None) -> nn.Module:
    """Trained model from compiler/checkpoints/<name>.pt, quantization enabled, eval mode
    (vgg16_sq: from vgg_checkpoint(path), as qvgg.models.load_model_from_ckpt loads it; a
    checkpoint whose sha256 does not start with VGG_CKPT_SHA256 is refused)."""
    if name in LARGE:
        import hashlib
        from qvgg.models import load_model_from_ckpt
        p = vgg_checkpoint(path)
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if not sha.startswith(VGG_CKPT_SHA256):
            raise ValueError(f"{p}: sha256 {sha[:16]}... is not the VGG16-sq checkpoint ({VGG_CKPT_SHA256}...)")
        return load_model_from_ckpt(str(p))[0].eval()
    ck = torch.load(path or ckpt_path(name), map_location="cpu", weights_only=False)
    m = build(name)
    m.load_state_dict(ck["model"])
    return m.eval()


def checkpoint_info(name: str, path=None) -> dict:
    ck = torch.load(path or ckpt_path(name), map_location="cpu", weights_only=False)
    return {k: v for k, v in ck.items() if k != "model"}


def prepare(sp: Spec | str, x_uint8: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    """CIFAR uint8 [N, 3, 32, 32] -> the model's float input [N, *sp.input_shape]."""
    sp = spec(sp) if isinstance(sp, str) else sp
    x = x_uint8.to(dtype) / 255.0
    if sp.prep.startswith("norm"):
        mean = torch.tensor(CIFAR_MEAN, dtype=dtype, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(CIFAR_STD, dtype=dtype, device=x.device).view(1, 3, 1, 1)
        x = (x - mean) / std
    elif sp.prep != "unit_half":
        raise ValueError(sp.prep)
    if sp.prep.endswith("_half"):
        x = F.avg_pool2d(x, 2)
    return x
