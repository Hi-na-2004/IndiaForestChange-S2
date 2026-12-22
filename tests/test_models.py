import numpy as np
import pytest
import torch

from forestchange.dataset import ForestChangeDataset, dihedral, positive_weight
from forestchange.losses import BCEDiceLoss
from forestchange.models import build_model, count_parameters, predict_proba
from forestchange.transfer import map_first_conv, transfer_weights

import segmentation_models_pytorch as smp


@pytest.mark.parametrize("name", ["unet", "deeplabv3plus", "convlstm_unet"])
def test_models_give_one_logit_map(name):
    model = build_model(name, encoder_weights=None).eval()
    x = torch.randn(2, 12, 64, 64)
    with torch.no_grad():
        assert model(x).shape == (2, 1, 64, 64)
    p = predict_proba(model, x)
    assert p.shape == (2, 64, 64) and float(p.min()) >= 0 and float(p.max()) <= 1


def test_convlstm_sees_order_of_dates():
    torch.manual_seed(0)
    model = build_model("convlstm_unet", encoder_weights=None).eval()
    x = torch.randn(1, 12, 64, 64)
    swapped = torch.cat([x[:, 6:], x[:, :6]], dim=1)
    with torch.no_grad():
        assert not torch.allclose(model(x), model(swapped))


def test_loss_ignores_255_and_backpropagates():
    logits = torch.zeros(1, 1, 4, 4, requires_grad=True)
    target = torch.full((1, 4, 4), 255)
    target[0, 0, 0] = 1
    target[0, 0, 1] = 0
    loss = BCEDiceLoss()(logits, target)
    loss.backward()
    grad = logits.grad[0, 0]
    assert grad[0, 0] != 0 and grad[0, 1] != 0
    assert (grad[1:] == 0).all()


def test_first_conv_mapping():
    w4 = torch.randn(8, 4, 7, 7)                  # R, G, B, NIR
    w = map_first_conv(w4, dates=2)
    assert w.shape == (8, 12, 7, 7)
    assert torch.allclose(w[:, 0], w4[:, 2] / 2)  # blue
    assert torch.allclose(w[:, 2], w4[:, 0] / 2)  # red
    assert torch.allclose(w[:, 9], w4[:, 3] / 2)  # after-date NIR
    assert torch.allclose(w[:, 4], w4.mean(1) / 2)  # SWIR1 = mean filter
    assert torch.allclose(map_first_conv(w4, dates=1)[:, 3], w4[:, 3])


@pytest.mark.parametrize("name,dates", [("unet", 2), ("convlstm_unet", 1)])
def test_brazil_transfer(name, dates):
    brazil = smp.Unet("resnet34", encoder_weights=None, in_channels=4, classes=1)
    target = build_model(name, encoder_weights=None)
    report = transfer_weights(brazil.state_dict(), target, dates=dates)
    assert report["copied"] > 100
    src = brazil.state_dict()["encoder.layer4.0.conv1.weight"]
    assert torch.equal(target.state_dict()["encoder.layer4.0.conv1.weight"], src)


def test_dataset_roundtrip(tmp_path):
    x = np.random.randn(3, 12, 32, 32).astype(np.float16)
    y = np.zeros((3, 32, 32), np.uint8)
    y[:, :4, :4] = 1
    y[:, -2:, -2:] = 255
    for split in ("train", "val"):
        np.save(tmp_path / f"{split}_X.npy", x)
        np.save(tmp_path / f"{split}_Y.npy", y)
    ds = ForestChangeDataset(tmp_path, "train", augment=True)
    xi, yi = ds[0]
    assert xi.shape == (12, 32, 32) and xi.dtype == torch.float32
    assert int((yi == 1).sum()) == 16 and int((yi == 255).sum()) == 4
    assert positive_weight(y) == 10.0


def test_dihedral_keeps_image_and_mask_aligned():
    x = np.arange(16, dtype=np.float32).reshape(1, 4, 4)
    y = np.arange(16, dtype=np.uint8).reshape(4, 4)
    for k in range(8):
        xa, ya = dihedral(x, y, k)
        assert (xa[0] == ya).all()


def test_parameter_counts_match_reported_models():
    millions = {n: round(count_parameters(build_model(n, encoder_weights=None)) / 1e6, 1)
                for n in ("unet", "deeplabv3plus", "convlstm_unet")}
    assert millions == {"unet": 24.5, "deeplabv3plus": 26.7, "convlstm_unet": 28.8}
