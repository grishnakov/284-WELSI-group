"""CIFAR-10 data pipeline.

CPU workers do the per-image geometric/photometric augmentation (random crop + flip,
optional AutoAugment) on PIL images and hand back uint8 CHW tensors (4x less host->device
traffic than float). Normalisation, Cutout, Mixup and CutMix run batched on the GPU.
The test set is small (30 MB uint8), so it lives on the GPU.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def load_cifar10(train: bool, root=DATA_ROOT):
    downloaded = (Path(root) / "cifar-10-batches-py").is_dir()
    ds = torchvision.datasets.CIFAR10(root=str(root), train=train, download=not downloaded)
    return ds.data, np.asarray(ds.targets, dtype=np.int64)  # (N,32,32,3) uint8, (N,)


class _ToUint8CHW:
    def __call__(self, img):
        a = np.asarray(img, dtype=np.uint8)
        return torch.from_numpy(a.copy()).permute(2, 0, 1).contiguous()


def make_train_transform(autoaugment: bool = False, pad_mode: str = "reflect",
                         crop_flip: bool = True):
    t = []
    if crop_flip:
        t += [T.RandomCrop(32, padding=4, padding_mode=pad_mode), T.RandomHorizontalFlip()]
    if autoaugment:
        t.append(T.AutoAugment(T.AutoAugmentPolicy.CIFAR10))
    t.append(_ToUint8CHW())
    return T.Compose(t)


class CIFARTrain(torch.utils.data.Dataset):
    def __init__(self, transform, root=DATA_ROOT):
        self.data, self.targets = load_cifar10(True, root)
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self.data[i])), int(self.targets[i])


def _worker_init(_):
    torch.set_num_threads(1)


def make_train_loader(batch_size=128, workers=8, autoaugment=False, pad_mode="reflect",
                      crop_flip=True, seed=0, drop_last=True, persistent=True):
    ds = CIFARTrain(make_train_transform(autoaugment, pad_mode, crop_flip))
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True,
        drop_last=drop_last, persistent_workers=(persistent and workers > 0),
        prefetch_factor=(6 if workers > 0 else None), worker_init_fn=_worker_init,
        generator=g)


def load_test_to_device(device):
    x, y = load_cifar10(False)
    x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device)
    return x, torch.from_numpy(y).to(device)


# --------------------------------------------------------------------------------------
# GPU-side batch ops
# --------------------------------------------------------------------------------------
class Normalizer:
    def __init__(self, device):
        self.mean = torch.tensor(CIFAR_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(CIFAR_STD, device=device).view(1, 3, 1, 1)

    def __call__(self, x_uint8: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
        if dtype == torch.float32:
            return (x_uint8.float().div_(255.0) - self.mean).div_(self.std)
        mean = torch.tensor(CIFAR_MEAN, dtype=dtype, device=x_uint8.device).view(1, 3, 1, 1)
        std = torch.tensor(CIFAR_STD, dtype=dtype, device=x_uint8.device).view(1, 3, 1, 1)
        return (x_uint8.to(dtype) / 255.0 - mean) / std


def cutout_(x: torch.Tensor, size: int) -> torch.Tensor:
    """Cutout (DeVries & Taylor): zero one size x size square per image (centre uniform over
    the image, clipped at the border). Applied after normalisation, in place."""
    if size <= 0:
        return x
    n, _, h, w = x.shape
    cy = torch.randint(0, h, (n, 1, 1), device=x.device)
    cx = torch.randint(0, w, (n, 1, 1), device=x.device)
    ys = torch.arange(h, device=x.device).view(1, h, 1)
    xs = torch.arange(w, device=x.device).view(1, 1, w)
    half = size // 2
    m = (ys >= cy - half) & (ys < cy - half + size) & (xs >= cx - half) & (xs < cx - half + size)
    x.masked_fill_(m.unsqueeze(1), 0.0)
    return x


def mix_batch(x, y, mixup_alpha=0.0, cutmix_alpha=0.0, prob=1.0):
    """Returns (x_mixed, y_a, y_b, lam). If no mixing happens lam == 1 and y_b = y_a."""
    if (mixup_alpha <= 0 and cutmix_alpha <= 0) or np.random.rand() >= prob:
        return x, y, y, 1.0
    use_cutmix = cutmix_alpha > 0 and (mixup_alpha <= 0 or np.random.rand() < 0.5)
    perm = torch.randperm(x.shape[0], device=x.device)
    if use_cutmix:
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        h, w = x.shape[2], x.shape[3]
        rh, rw = int(h * np.sqrt(1 - lam)), int(w * np.sqrt(1 - lam))
        cy, cx = np.random.randint(h), np.random.randint(w)
        y0, y1 = np.clip(cy - rh // 2, 0, h), np.clip(cy + rh // 2, 0, h)
        x0, x1 = np.clip(cx - rw // 2, 0, w), np.clip(cx + rw // 2, 0, w)
        x = x.clone()
        x[:, :, y0:y1, x0:x1] = x[perm, :, y0:y1, x0:x1]
        lam = 1.0 - (y1 - y0) * (x1 - x0) / (h * w)
    else:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        x = x * lam + x[perm] * (1 - lam)
    return x, y, y[perm], lam
