import numpy as np

from forestchange.labels import IGNORE, LabelRule, make_labels

H = W = 64


def scene():
    """Green forest everywhere at date 1; reflectance in 0-1."""
    before = np.zeros((6, H, W), np.float32)
    before[:] = np.array([0.03, 0.06, 0.04, 0.35, 0.18, 0.09])[:, None, None]
    after = before.copy()
    worldcover = np.full((H, W), 10, np.uint8)
    tc2000 = np.full((H, W), 80, np.uint8)
    lossyear = np.zeros((H, W), np.uint8)
    valid = np.ones((H, W), bool)
    return before, after, worldcover, tc2000, lossyear, valid


def clear(after, ys, xs):
    """Make a patch look like bare soil in the after image."""
    after[:, ys, xs] = np.array([0.08, 0.11, 0.14, 0.22, 0.30, 0.26])[:, None, None]


def test_two_sources_agree_gives_deforestation():
    b, a, wc, tc, ly, v = scene()
    clear(a, slice(10, 20), slice(10, 20))      # 100 px = 1 ha
    ly[10:20, 10:20] = 25                        # Hansen loss 2025
    lab = make_labels(b, a, wc, tc, ly, v)
    assert (lab[10:20, 10:20] == 1).all()
    assert (lab[30:, 30:] == 0).all()


def test_sentinel_only_change_is_ignored():
    b, a, wc, tc, ly, v = scene()
    clear(a, slice(10, 20), slice(10, 20))
    lab = make_labels(b, a, wc, tc, ly, v)
    assert (lab[10:20, 10:20] == IGNORE).all()
    assert not (lab == 1).any()


def test_hansen_only_loss_is_ignored():
    b, a, wc, tc, ly, v = scene()
    ly[40:50, 40:50] = 24
    lab = make_labels(b, a, wc, tc, ly, v)
    assert (lab[40:50, 40:50] == IGNORE).all()


def test_hansen_2023_is_ignored_and_clouds_are_ignored():
    b, a, wc, tc, ly, v = scene()
    ly[0:5, 0:5] = 23
    v[60:, 60:] = False
    lab = make_labels(b, a, wc, tc, ly, v)
    assert (lab[0:5, 0:5] == IGNORE).all()
    assert (lab[60:, 60:] == IGNORE).all()


def test_small_patch_is_not_called_deforestation():
    b, a, wc, tc, ly, v = scene()
    clear(a, slice(10, 14), slice(10, 14))      # 16 px = 0.16 ha < 0.2 ha
    ly[10:14, 10:14] = 25
    lab = make_labels(b, a, wc, tc, ly, v)
    assert not (lab == 1).any()


def test_hansen_within_buffer_confirms_offset_patch():
    b, a, wc, tc, ly, v = scene()
    clear(a, slice(10, 20), slice(10, 20))
    ly[13:23, 13:23] = 25                        # 30 m Hansen grid shifted by 3 px
    lab = make_labels(b, a, wc, tc, ly, v, LabelRule())
    assert (lab[10:20, 10:20] == 1).all()


def test_hansen_far_away_does_not_confirm():
    b, a, wc, tc, ly, v = scene()
    clear(a, slice(10, 20), slice(10, 20))
    ly[10:20, 40:50] = 25                        # loss 2 km away
    lab = make_labels(b, a, wc, tc, ly, v)
    assert (lab[10:20, 10:20] == IGNORE).all()


def test_non_forest_change_is_background():
    b, a, wc, tc, ly, v = scene()
    wc[:] = 40                                   # cropland
    tc[:] = 0
    clear(a, slice(10, 20), slice(10, 20))       # crop harvest: not deforestation
    ly[10:20, 10:20] = 25
    lab = make_labels(b, a, wc, tc, ly, v)
    assert (lab[10:20, 10:20] == 0).all()
