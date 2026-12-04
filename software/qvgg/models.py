"""Models: the quantized VGG16 student (with the squeezed 8x8 layer) and the WRN-28-10 teacher.

Build everything through ``build_model(model_cfg)`` so checkpoints can be re-instantiated
from the ``model_cfg`` dict stored inside them.
"""
from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quant import QConv2d, QLinear, set_quant_enabled

# Default student: features[27] is the squeezed 8->8 conv (no BN), seeing a 4x4 map.
VGG16_SQ_CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M",
                8, "S8", 512, "M", 512, 512, 512, "M"]
VGG16_CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M",
             512, 512, 512, "M", 512, 512, 512, "M"]
VGG_CFGS = {"vgg16_sq": VGG16_SQ_CFG, "vgg16": VGG16_CFG}


def parse_vgg_cfg(spec) -> list:
    """Accept a named config, a list, or a comma string like '64,64,M,...,8,S8,...'."""
    if isinstance(spec, (list, tuple)):
        return list(spec)
    if spec in VGG_CFGS:
        return list(VGG_CFGS[spec])
    out = []
    for tok in str(spec).split(","):
        tok = tok.strip()
        if tok == "M" or tok.startswith("S"):
            out.append(tok)
        else:
            out.append(int(tok))
    return out


class QVGG(nn.Module):
    """Plain VGG for 32x32 inputs.

    cfg entries:  int c  -> QConv2d(in, c, 3, p=1, bias=False), BatchNorm2d(c), ReLU   (3 modules)
                  'M'    -> MaxPool2d(2, 2)                                           (1 module)
                  'Sc'   -> QConv2d(in, c, 3, p=1, bias=False), ReLU  [squeezed, no BN,
                            per-tensor weight step]                                   (2 modules)
    All convs/FC have 4-bit weights and 4-bit inputs; the first conv's input is signed.
    """

    def __init__(self, cfg=VGG16_SQ_CFG, num_classes: int = 10, w_bits: int = 4,
                 a_bits: int = 4, w_per_channel: bool = True, in_size: int = 32):
        super().__init__()
        self.cfg = list(cfg)
        layers: list[nn.Module] = []
        in_c, size, first = 3, in_size, True
        self.squeezed_indices: list[int] = []
        for v in self.cfg:
            if v == "M":
                layers.append(nn.MaxPool2d(2, 2))
                size //= 2
                continue
            squeezed = isinstance(v, str)
            c = int(v[1:]) if squeezed else int(v)
            conv = QConv2d(in_c, c, 3, padding=1, bias=False, w_bits=w_bits, a_bits=a_bits,
                           w_per_channel=(w_per_channel and not squeezed), a_signed=first)
            conv.squeezed = squeezed
            if squeezed:
                self.squeezed_indices.append(len(layers))
                layers += [conv, nn.ReLU(inplace=False)]
            else:
                layers += [conv, nn.BatchNorm2d(c), nn.ReLU(inplace=False)]
            in_c, first = c, False
        self.features = nn.Sequential(*layers)
        self.classifier = QLinear(in_c * size * size, num_classes, bias=True, w_bits=w_bits,
                                  a_bits=a_bits, w_per_channel=w_per_channel)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(torch.flatten(x, 1))


# --------------------------------------------------------------------------------------
# WideResNet-28-10 teacher (standard pre-activation CIFAR WRN, Zagoruyko & Komodakis 2016)
# --------------------------------------------------------------------------------------
class WideBasic(nn.Module):
    def __init__(self, in_c, out_c, stride, dropout=0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_c)
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.dropout = dropout
        self.equal = in_c == out_c and stride == 1
        self.shortcut = None if self.equal else nn.Conv2d(in_c, out_c, 1, stride, 0, bias=False)

    def forward(self, x):
        o = F.relu(self.bn1(x))
        y = self.conv1(o)
        y = F.relu(self.bn2(y))
        if self.dropout > 0:
            y = F.dropout(y, p=self.dropout, training=self.training)
        y = self.conv2(y)
        return y + (x if self.equal else self.shortcut(o))


class WideResNet(nn.Module):
    def __init__(self, depth=28, widen=10, num_classes=10, dropout=0.0):
        super().__init__()
        assert (depth - 4) % 6 == 0
        n = (depth - 4) // 6
        w = [16, 16 * widen, 32 * widen, 64 * widen]
        self.conv1 = nn.Conv2d(3, w[0], 3, 1, 1, bias=False)
        blocks = []
        in_c = w[0]
        for g, stride in zip(range(3), (1, 2, 2)):
            for i in range(n):
                blocks.append(WideBasic(in_c, w[g + 1], stride if i == 0 else 1, dropout))
                in_c = w[g + 1]
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(in_c)
        self.fc = nn.Linear(in_c, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.blocks(self.conv1(x))
        x = F.relu(self.bn(x))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


# --------------------------------------------------------------------------------------
def make_model_cfg(arch: str, vgg_cfg=None, w_per_channel: bool = True,
                   dropout: float = 0.0, num_classes: int = 10) -> dict:
    if arch.startswith("wrn"):
        depth, widen = (int(t) for t in arch[3:].split("_"))  # e.g. wrn28_10
        return {"arch": "wrn", "depth": depth, "widen": widen, "dropout": dropout,
                "num_classes": num_classes}
    cfg = parse_vgg_cfg(vgg_cfg if vgg_cfg is not None else arch)
    return {"arch": "vgg", "cfg": cfg, "w_per_channel": w_per_channel,
            "num_classes": num_classes, "w_bits": 4, "a_bits": 4}


def build_model(model_cfg: dict, quant: bool = False) -> nn.Module:
    if model_cfg["arch"] == "wrn":
        return WideResNet(model_cfg["depth"], model_cfg["widen"], model_cfg["num_classes"],
                          model_cfg.get("dropout", 0.0))
    if model_cfg["arch"] == "vgg":
        m = QVGG(model_cfg["cfg"], model_cfg["num_classes"], model_cfg.get("w_bits", 4),
                 model_cfg.get("a_bits", 4), model_cfg.get("w_per_channel", True))
        return set_quant_enabled(m, quant)
    raise ValueError(model_cfg["arch"])


def pick_state(ckpt: dict, key: str = "model", path: str = "checkpoint") -> tuple[dict, str]:
    """Return (state_dict, key actually used). `key='ema'` falls back to 'ema_state' and then
    to 'model' with a warning (best.pt files hold only 'model'; EMA may be disabled)."""
    if ckpt.get(key) is not None:
        return ckpt[key], key
    if key == "ema" and (ckpt.get("ema_state") or {}).get("module") is not None:
        return ckpt["ema_state"]["module"], "ema"
    if key == "ema" and ckpt.get("model") is not None:
        src = ckpt.get("source", "raw")
        warnings.warn(f"{path} has no EMA state; using 'model' instead (source={src})")
        return ckpt["model"], "model"
    raise KeyError(f"{path} has no '{key}' state (available: "
                   f"{[k for k in ('model', 'ema') if ckpt.get(k) is not None]})")


def load_model_from_ckpt(path: str, key: str = "model", device="cpu",
                         quant: bool | None = None) -> tuple[nn.Module, dict]:
    """Instantiate a model from a checkpoint written by train.py. `key` in {'model','ema'}."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    q = ckpt.get("quant", False) if quant is None else quant
    model = build_model(ckpt["model_cfg"], quant=q)
    sd, _ = pick_state(ckpt, key, str(path))
    model.load_state_dict(sd)
    return model.to(device), ckpt
