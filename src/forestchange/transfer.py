"""Move weights from a 4-band Brazilian forest model to the 12-band change model.

The Brazilian images have bands R, G, B, NIR. Our tiles have, per date,
B, G, R, NIR, SWIR1, SWIR2. The first convolution is rebuilt band by band:
each visible/NIR filter goes to the matching band, the two SWIR bands get the
mean of the four filters. In early-fusion models one convolution sees both
dates, so its weights are halved to keep the activation scale. Every other
tensor with a matching name and shape is copied; the output layer is left
fresh because the task changes from "forest" to "deforestation".
"""
from __future__ import annotations

import torch
import torch.nn as nn

BRAZIL_ORDER = {"red": 0, "green": 1, "blue": 2, "nir": 3}
OUR_ORDER = ["blue", "green", "red", "nir", "swir1", "swir2"]


def map_first_conv(w4: torch.Tensor, dates: int) -> torch.Tensor:
    """(out, 4, k, k) R,G,B,NIR -> (out, 6*dates, k, k)."""
    if w4.shape[1] != 4:
        raise ValueError(f"expected 4 input bands, got {w4.shape[1]}")
    mean = w4.mean(dim=1)
    per_date = [w4[:, BRAZIL_ORDER[b]] if b in BRAZIL_ORDER else mean for b in OUR_ORDER]
    one = torch.stack(per_date, dim=1)
    if dates == 1:
        return one
    return torch.cat([one] * dates, dim=1) / dates


def first_conv_name(model: nn.Module) -> str:
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            return name + ".weight"
    raise ValueError("model has no Conv2d")


def transfer_weights(source_state: dict, target: nn.Module, dates: int,
                     skip_prefixes=("segmentation_head",)) -> dict:
    """Copy compatible tensors into ``target``. Returns a small report."""
    tgt = target.state_dict()
    conv = first_conv_name(target)
    src_conv = conv if conv in source_state else next(
        k for k in source_state if k.endswith("conv1.weight"))
    copied, skipped = [], []
    for k, v in tgt.items():
        if k.startswith(skip_prefixes):
            skipped.append(k)
            continue
        if k == conv:
            tgt[k] = map_first_conv(source_state[src_conv], dates)
            copied.append(k)
        elif k in source_state and source_state[k].shape == v.shape:
            tgt[k] = source_state[k].clone()
            copied.append(k)
        else:
            skipped.append(k)
    target.load_state_dict(tgt)
    return {"copied": len(copied), "skipped": len(skipped), "first_conv": conv}
