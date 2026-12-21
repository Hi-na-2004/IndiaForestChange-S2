"""Pixel metrics for the deforestation class. Pixels labelled 255 are skipped."""
from __future__ import annotations

import numpy as np

IGNORE = 255


def confusion(prob: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Return [TP, FP, FN, TN] as int64, counting only non-ignored pixels."""
    keep = target != IGNORE
    pred = prob[keep] >= threshold
    true = target[keep] == 1
    tp = np.count_nonzero(pred & true)
    fp = np.count_nonzero(pred & ~true)
    fn = np.count_nonzero(~pred & true)
    tn = np.count_nonzero(~pred & ~true)
    return np.array([tp, fp, fn, tn], dtype=np.int64)


def scores(counts) -> dict:
    tp, fp, fn, tn = (float(c) for c in counts)
    n = tp + fp + fn + tn
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    po = (tp + tn) / n if n else 0.0
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n) if n else 0.0
    kappa = (po - pe) / (1 - pe) if pe < 1 else 0.0
    return {
        "f1": f1, "iou": iou, "precision": p, "recall": r,
        "kappa": kappa, "balanced_accuracy": (r + spec) / 2, "overall_accuracy": po,
    }


class Accumulator:
    """Sum confusion counts over tiles for a set of thresholds at once."""

    def __init__(self, thresholds=None):
        self.thresholds = np.asarray(
            thresholds if thresholds is not None else np.round(np.arange(0.05, 0.96, 0.05), 2)
        )
        self.counts = np.zeros((len(self.thresholds), 4), np.int64)

    def update(self, prob: np.ndarray, target: np.ndarray) -> None:
        for i, t in enumerate(self.thresholds):
            self.counts[i] += confusion(prob, target, float(t))

    def best_threshold(self, key: str = "f1") -> tuple[float, dict]:
        """Threshold with the best score. Pick it on validation, reuse it on test."""
        all_scores = [scores(c) for c in self.counts]
        i = int(np.argmax([s[key] for s in all_scores]))
        return float(self.thresholds[i]), all_scores[i]

    def at(self, threshold: float) -> dict:
        i = int(np.argmin(np.abs(self.thresholds - threshold)))
        return scores(self.counts[i])
