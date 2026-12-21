"""Two-source reference labels for bi-temporal deforestation.

A pixel is labelled *deforestation* only when two independent sources agree:
a Sentinel-2 vegetation-index drop between the two dates, and Hansen Global
Forest Change loss in the matching years. Evidence from only one source is
kept as *ignore* instead of being forced into either class.

Inputs are numpy arrays for one tile on a common 10 m grid:

* ``before``, ``after``: float reflectance, shape (6, H, W), band order
  B02 (blue), B03 (green), B04 (red), B08 (NIR), B11 (SWIR1), B12 (SWIR2),
  already scaled to 0-1 with the L2A offset removed.
* ``worldcover``: ESA WorldCover 2021 class codes (10 = tree cover).
* ``treecover2000``: Hansen canopy cover in 2000, percent.
* ``lossyear``: Hansen loss year, 0 = no loss, 1-25 = 2001-2025.
* ``valid``: bool, False where either composite is cloud, shadow or no data.

Output: uint8 (H, W) with 0 = no deforestation, 1 = deforestation,
255 = ignore.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

BLUE, GREEN, RED, NIR, SWIR1, SWIR2 = range(6)
IGNORE = 255
WORLDCOVER_TREE = 10


@dataclass(frozen=True)
class LabelRule:
    ndvi_before_min: float = 0.45
    treecover2000_min: float = 30.0
    stable_until: int = 22            # no Hansen loss 2001-2022 for the forest gate
    dnbr_min: float = 0.15            # NBR must drop by at least this
    dndvi_min: float = 0.10           # NDVI must drop by at least this
    min_patch_ha: float = 0.2
    pixel_m: float = 10.0
    confirm_years: tuple[int, ...] = (24, 25)   # Hansen loss 2024-2025
    early_years: tuple[int, ...] = (23,)        # 2023 loss: change may predate the before image
    confirm_buffer_m: float = 30.0
    confirm_fraction: float = 0.30

    @property
    def min_patch_px(self) -> int:
        return int(np.ceil(self.min_patch_ha * 10_000 / self.pixel_m**2))

    @property
    def buffer_px(self) -> int:
        return int(round(self.confirm_buffer_m / self.pixel_m))


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    den = a + b
    out = np.zeros_like(den)
    np.divide(a - b, den, out=out, where=np.abs(den) > 1e-6)
    return out


def ndvi(img: np.ndarray) -> np.ndarray:
    return _ratio(img[NIR], img[RED])


def nbr(img: np.ndarray) -> np.ndarray:
    return _ratio(img[NIR], img[SWIR2])


def forest_before(before, worldcover, treecover2000, lossyear, rule: LabelRule = LabelRule()):
    """Forest at the first date: a land-cover map says trees AND the image is green."""
    hansen_forest = (treecover2000 >= rule.treecover2000_min) & ~(
        (lossyear >= 1) & (lossyear <= rule.stable_until)
    )
    mapped = (worldcover == WORLDCOVER_TREE) | hansen_forest
    return mapped & (ndvi(before) >= rule.ndvi_before_min)


def spectral_change(before, after, forest, rule: LabelRule = LabelRule()):
    """Sentinel-2 evidence: both NBR and NDVI dropped inside forest."""
    d_nbr = nbr(before) - nbr(after)
    d_ndvi = ndvi(before) - ndvi(after)
    return forest & (d_nbr >= rule.dnbr_min) & (d_ndvi >= rule.dndvi_min)


def make_labels(before, after, worldcover, treecover2000, lossyear, valid,
                rule: LabelRule = LabelRule()) -> np.ndarray:
    forest = forest_before(before, worldcover, treecover2000, lossyear, rule)
    change = spectral_change(before, after, forest, rule) & valid

    recent = np.isin(lossyear, rule.confirm_years)
    early = np.isin(lossyear, rule.early_years)
    near_recent = ndimage.binary_dilation(
        recent, structure=np.ones((3, 3), bool), iterations=rule.buffer_px
    ) if rule.buffer_px > 0 else recent

    label = np.zeros(change.shape, np.uint8)
    ignore = np.zeros(change.shape, bool)

    patches, n = ndimage.label(change, structure=np.ones((3, 3), int))
    if n:
        idx = np.arange(1, n + 1)
        size = ndimage.sum(np.ones_like(change, np.int32), patches, idx)
        support = ndimage.sum(near_recent.astype(np.int32), patches, idx) / np.maximum(size, 1)
        confirmed = (size >= rule.min_patch_px) & (support >= rule.confirm_fraction)
        is_conf = np.zeros(n + 1, bool)
        is_conf[1:] = confirmed
        conf_mask = is_conf[patches]
        label[conf_mask] = 1
        # Sentinel-2 change that Hansen does not back up (or too small to judge)
        ignore |= change & ~conf_mask

    # Hansen loss inside forest with no Sentinel-2 drop, and 2023 loss that may
    # already be cleared in the before image: one source only, so ignore.
    hansen_only = (recent & forest) & ~change
    ignore |= hansen_only | (early & forest)
    ignore |= ~valid
    ignore &= label == 0

    label[ignore] = IGNORE
    return label
