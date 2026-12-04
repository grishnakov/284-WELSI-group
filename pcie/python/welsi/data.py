"""CIFAR-10 test images (the python pickle, read directly: no torchvision, never downloads) and
the example models of software/compiler/models.py with their trained checkpoints."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from . import _paths
from ._compiler import modules

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
MODELS = ("lenet16", "lenet32", "mlp", "bottleneck")
LARGE = ("vgg16_sq",)        # the course model; checkpoint from $W284_VGG_CKPT (not bundled)


def cifar_test(data=None) -> tuple[np.ndarray, np.ndarray]:
    """uint8 [10000, 3, 32, 32] and int64 labels from <data>/cifar-10-batches-py/test_batch."""
    root = _paths.cifar_root(data)
    f = root / "cifar-10-batches-py" / "test_batch"
    if not f.is_file():
        raise FileNotFoundError(f"{f} not found: pass --data DIR (the directory holding cifar-10-batches-py) "
                                "or set $W284_CIFAR_ROOT")
    with open(f, "rb") as fh:
        d = pickle.load(fh, encoding="bytes")
    return (np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32),
            np.asarray(d[b"labels"], dtype=np.int64))


def load_model(name: str, checkpoint=None):
    """(trained torch model in eval mode, input shape, preprocessing function uint8 -> float)."""
    m = modules().models
    sp = m.spec(name)
    if name in LARGE:
        return m.load(name, checkpoint), tuple(sp.input_shape), (lambda x_u8: m.prepare(sp, x_u8))
    path = Path(checkpoint) if checkpoint else _paths.checkpoints_dir() / f"{name}.pt"
    model = m.load(name, path)
    return model, tuple(sp.input_shape), (lambda x_u8: m.prepare(sp, x_u8))


def parse_range(text: str, n: int) -> list[int]:
    """'0:8' -> 0..7, '3' -> [3], '0,5,9' -> [0, 5, 9], '10:20:2' -> 10, 12, ..."""
    out = []
    for part in text.split(","):
        if ":" in part:
            out += list(range(*slice(*(int(v) if v else None for v in part.split(":"))).indices(n)))
        else:
            out.append(int(part))
    for i in out:
        if not 0 <= i < n:
            raise IndexError(f"image index {i} outside 0..{n - 1}")
    return out
