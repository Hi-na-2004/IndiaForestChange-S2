"""End-to-end: train for 2 epochs on a tiny synthetic export, then evaluate."""
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_export(path: Path, n: int = 4, size: int = 64):
    rng = np.random.default_rng(1)
    for split in ("train", "val", "test"):
        x = rng.normal(size=(n, 12, size, size)).astype(np.float16)
        y = np.zeros((n, size, size), np.uint8)
        y[:, 20:40, 20:40] = 1
        x[:, 6:, 20:40, 20:40] += 3            # the "after" bands change where y == 1
        y[:, :3, :] = 255
        np.save(path / f"{split}_X.npy", x)
        np.save(path / f"{split}_Y.npy", y)
    (path / "test_aoi.txt").write_text("\n".join(["Hasdeo", "Hasdeo", "Kodagu", "Kodagu"]))


def test_train_then_evaluate(tmp_path):
    fake_export(tmp_path)
    out = tmp_path / "run"
    summary = load("train").main([
        "--data", str(tmp_path), "--model", "unet", "--out", str(out),
        "--epochs", "2", "--batch-size", "2", "--workers", "0", "--no-imagenet",
    ])
    assert (out / "best.pt").exists()
    assert len(summary["history"]) == 2
    report = load("evaluate").main([
        "--data", str(tmp_path), "--model", "unet", "--weights", str(out / "best.pt"),
        "--test-aoi", str(tmp_path / "test_aoi.txt"), "--out", str(tmp_path / "r.json"),
    ])
    assert set(report["test_by_aoi"]) == {"Hasdeo", "Kodagu"}
    assert json.loads((tmp_path / "r.json").read_text())["test"]["f1"] >= 0
