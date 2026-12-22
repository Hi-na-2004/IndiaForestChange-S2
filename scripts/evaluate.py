"""Evaluate a trained model on the held-out test areas.

The decision threshold is chosen on the validation split and then used
unchanged on the test split, as in the reported runs.

    python scripts/evaluate.py --data model_ready --model unet --weights runs/unet_in/best.pt
    # optional: per-area scores, given one area name per test tile
    python scripts/evaluate.py ... --test-aoi model_ready/test_aoi.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forestchange.dataset import ForestChangeDataset  # noqa: E402
from forestchange.metrics import Accumulator, confusion, scores  # noqa: E402
from forestchange.models import build_model, predict_proba  # noqa: E402


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True, choices=["unet", "deeplabv3plus", "convlstm_unet"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lstm-kernel", type=int, default=None,
                    help="ConvLSTM gate kernel for every level (default: 3x3 up to 128 channels, 1x1 deeper, as in the original runs)")
    ap.add_argument("--test-aoi", help="text file with one area name per test tile")
    ap.add_argument("--out", help="write the JSON report here")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model, encoder_weights=None, lstm_kernel=args.lstm_kernel)
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.to(device)

    val = Accumulator()
    for x, y in DataLoader(ForestChangeDataset(args.data, "val"), args.batch_size):
        val.update(predict_proba(model, x.to(device)).cpu().numpy(), y.numpy())
    threshold, val_scores = val.best_threshold("f1")

    aoi = Path(args.test_aoi).read_text().split() if args.test_aoi else None
    total = np.zeros(4, np.int64)
    per_aoi = defaultdict(lambda: np.zeros(4, np.int64))
    i = 0
    for x, y in DataLoader(ForestChangeDataset(args.data, "test"), args.batch_size):
        prob = predict_proba(model, x.to(device)).cpu().numpy()
        for p, t in zip(prob, y.numpy()):
            c = confusion(p, t, threshold)
            total += c
            if aoi:
                per_aoi[aoi[i]] += c
            i += 1

    report = {"model": args.model, "threshold_from_val": threshold, "val": val_scores,
              "test": scores(total),
              "test_by_aoi": {k: scores(v) for k, v in sorted(per_aoi.items())}}
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    return report


if __name__ == "__main__":
    main()
