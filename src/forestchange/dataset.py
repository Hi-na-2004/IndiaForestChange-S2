"""PyTorch dataset over the model-ready export.

The export holds ``{split}_X.npy`` float16 (N, 12, 256, 256) - six bands of the
before composite then six of the after composite, normalised with the training
mean and std - and ``{split}_Y.npy`` uint8 (N, 256, 256) with 0 / 1 / 255.
Arrays are memory-mapped, so the full dataset never has to fit in RAM.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def dihedral(x: np.ndarray, y: np.ndarray, k: int):
    """Apply one of the 8 flips/rotations (k in 0..7) to (C,H,W) and (H,W)."""
    if k >= 4:
        x, y = x[..., ::-1], y[..., ::-1]
    r = k % 4
    if r:
        x, y = np.rot90(x, r, axes=(-2, -1)), np.rot90(y, r, axes=(-2, -1))
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


class ForestChangeDataset(Dataset):
    def __init__(self, root: str | Path, split: str, augment: bool = False, seed: int = 42):
        root = Path(root)
        self.x = np.load(root / f"{split}_X.npy", mmap_mode="r")
        self.y = np.load(root / f"{split}_Y.npy", mmap_mode="r")
        if len(self.x) != len(self.y):
            raise ValueError(f"{split}: {len(self.x)} images but {len(self.y)} masks")
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int):
        x = np.asarray(self.x[i], dtype=np.float32)
        y = np.asarray(self.y[i], dtype=np.uint8)
        if self.augment:
            x, y = dihedral(x, y, int(self.rng.integers(8)))
        return torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))


def positive_weight(y: np.ndarray, cap: float = 10.0) -> float:
    """Negative/positive ratio over labelled pixels, capped (the reported runs use 10)."""
    pos = np.count_nonzero(y == 1)
    neg = np.count_nonzero(y == 0)
    return float(min(cap, neg / max(pos, 1)))
