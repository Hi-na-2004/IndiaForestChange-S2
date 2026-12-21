import numpy as np
import pytest

from forestchange.metrics import IGNORE, Accumulator, confusion, scores


def test_confusion_skips_ignored_pixels():
    target = np.array([[1, 1, 0, 0, IGNORE]], np.uint8)
    prob = np.array([[0.9, 0.2, 0.8, 0.1, 0.99]])
    assert confusion(prob, target).tolist() == [1, 1, 1, 1]


def test_scores_match_hand_calculation():
    s = scores([8, 2, 2, 88])
    assert s["precision"] == pytest.approx(0.8)
    assert s["recall"] == pytest.approx(0.8)
    assert s["f1"] == pytest.approx(0.8)
    assert s["iou"] == pytest.approx(8 / 12)
    assert s["balanced_accuracy"] == pytest.approx((0.8 + 88 / 90) / 2)
    po, pe = 0.96, (10 * 10 + 90 * 90) / 100**2
    assert s["kappa"] == pytest.approx((po - pe) / (1 - pe))


def test_empty_prediction_does_not_crash():
    s = scores([0, 0, 5, 95])
    assert s["f1"] == 0 and s["precision"] == 0


def test_best_threshold_is_found():
    rng = np.random.default_rng(0)
    target = (rng.random((4, 32, 32)) < 0.1).astype(np.uint8)
    prob = np.where(target == 1, 0.7, 0.3) + rng.normal(0, 0.05, target.shape)
    acc = Accumulator()
    acc.update(prob, target)
    thr, s = acc.best_threshold()
    assert 0.4 <= thr <= 0.6
    assert s["f1"] > 0.99
