"""Segmentation models for 12-channel before/after Sentinel-2 tiles.

* ``unet``           U-Net, ResNet-34 encoder, early fusion (12 channels in).
* ``deeplabv3plus``  DeepLabV3+, ResNet-50 encoder, early fusion.
* ``convlstm_unet``  Siamese ConvLSTM U-Net: one shared ResNet-34 encoder reads
                     each date (6 channels); at every encoder level a ConvLSTM
                     cell reads the pair (before, after) as a 2-step sequence,
                     and its final state feeds a U-Net decoder. The raw-input
                     level is fused by |after - before|. As in the original
                     notebook, gates are 3x3 on maps with up to 128 channels
                     and 1x1 on the deeper 256/512-channel maps (28.8 M params).

All models return one logit map (N, 1, H, W) for the deforestation class.
"""
from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

BANDS_PER_DATE = 6


class ConvLSTMCell(nn.Module):
    def __init__(self, channels: int, kernel_size: int | None = None):
        super().__init__()
        if kernel_size is None:
            kernel_size = 3 if channels <= 128 else 1
        self.channels = channels
        self.gates = nn.Conv2d(2 * channels, 4 * channels, kernel_size, padding=kernel_size // 2)

    def forward(self, x, state):
        h, c = state
        i, f, o, g = self.gates(torch.cat([x, h], dim=1)).chunk(4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c

    def run(self, sequence):
        h = torch.zeros_like(sequence[0])
        c = torch.zeros_like(sequence[0])
        for x in sequence:
            h, c = self.forward(x, (h, c))
        return h


class SiameseConvLSTMUNet(nn.Module):
    def __init__(self, encoder_name: str = "resnet34", encoder_weights: str | None = "imagenet",
                 lstm_kernel: int | None = None):
        super().__init__()
        base = smp.Unet(encoder_name, encoder_weights=encoder_weights,
                        in_channels=BANDS_PER_DATE, classes=1)
        self.encoder = base.encoder
        self.decoder = base.decoder
        self.segmentation_head = base.segmentation_head
        # level 0 is the raw input; it is fused by absolute difference
        self.temporal = nn.ModuleList(ConvLSTMCell(c, lstm_kernel) for c in self.encoder.out_channels[1:])

    def forward(self, x):
        before, after = x[:, :BANDS_PER_DATE], x[:, BANDS_PER_DATE:]
        fb = self.encoder(before)
        fa = self.encoder(after)
        fused = [torch.abs(fa[0] - fb[0])] + [cell.run([b, a]) for cell, b, a in zip(self.temporal, fb[1:], fa[1:])]
        return self.segmentation_head(self.decoder(fused))


def build_model(name: str, encoder_weights: str | None = "imagenet", lstm_kernel: int | None = None) -> nn.Module:
    name = name.lower()
    if name == "unet":
        return smp.Unet("resnet34", encoder_weights=encoder_weights,
                        in_channels=2 * BANDS_PER_DATE, classes=1)
    if name == "deeplabv3plus":
        return smp.DeepLabV3Plus("resnet50", encoder_weights=encoder_weights,
                                 in_channels=2 * BANDS_PER_DATE, classes=1)
    if name == "convlstm_unet":
        return SiameseConvLSTMUNet("resnet34", encoder_weights=encoder_weights, lstm_kernel=lstm_kernel)
    raise ValueError(f"unknown model {name!r}; use unet, deeplabv3plus or convlstm_unet")


@torch.no_grad()
def predict_proba(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Sigmoid probability averaged over identity, horizontal and vertical flips."""
    model.eval()
    p = torch.sigmoid(model(x))
    p = p + torch.sigmoid(model(x.flip(-1))).flip(-1)
    p = p + torch.sigmoid(model(x.flip(-2))).flip(-2)
    return (p / 3).squeeze(1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
