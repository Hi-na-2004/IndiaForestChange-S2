"""Weighted BCE + Dice, both computed only on labelled pixels."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE = 255


class BCEDiceLoss(nn.Module):
    def __init__(self, pos_weight: float = 10.0, dice_weight: float = 1.0, eps: float = 1.0):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor(float(pos_weight)))
        self.dice_weight = dice_weight
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = logits.squeeze(1) if logits.dim() == 4 else logits
        keep = target != IGNORE
        if not keep.any():
            return logits.sum() * 0.0
        z = logits[keep]
        t = target[keep].float()
        bce = F.binary_cross_entropy_with_logits(z, t, pos_weight=self.pos_weight)
        p = torch.sigmoid(z)
        dice = 1 - (2 * (p * t).sum() + self.eps) / (p.sum() + t.sum() + self.eps)
        return bce + self.dice_weight * dice
