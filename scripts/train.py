"""Train one segmentation model on the model-ready export.

    python scripts/train.py --data model_ready --model unet --out runs/unet_in
    python scripts/train.py --data model_ready --model convlstm_unet \
        --brazil-weights runs/brazil_unet.pt --out runs/convlstm_br

Settings match the reported runs: AdamW, one-cycle LR (peak 1e-3), weight decay 1e-4,
flips and 90-degree rotations, up to 40 epochs, early stopping after 8 epochs
without a better validation F1, weighted BCE (pos weight 10) + Dice, seed 42.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forestchange.dataset import ForestChangeDataset  # noqa: E402
from forestchange.losses import BCEDiceLoss  # noqa: E402
from forestchange.metrics import Accumulator  # noqa: E402
from forestchange.models import build_model, count_parameters, predict_proba  # noqa: E402
from forestchange.transfer import transfer_weights  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device) -> tuple[float, dict]:
    acc = Accumulator()
    for x, y in loader:
        prob = predict_proba(model, x.to(device)).cpu().numpy()
        acc.update(prob, y.numpy())
    return acc.best_threshold("f1")


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with {train,val}_X.npy / _Y.npy")
    ap.add_argument("--model", default="unet", choices=["unet", "deeplabv3plus", "convlstm_unet"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lstm-kernel", type=int, default=None,
                    help="ConvLSTM gate kernel for every level (default: 3x3 up to 128 channels, 1x1 deeper, as in the original runs)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--pos-weight", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-imagenet", action="store_true", help="random encoder init")
    ap.add_argument("--brazil-weights", help="state_dict of a U-Net trained on the Brazilian masks")
    args = ap.parse_args(argv)

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    weights = None if (args.no_imagenet or args.brazil_weights) else "imagenet"
    model = build_model(args.model, encoder_weights=weights, lstm_kernel=args.lstm_kernel)
    if args.brazil_weights:
        dates = 1 if args.model == "convlstm_unet" else 2
        state = torch.load(args.brazil_weights, map_location="cpu")
        print("transfer:", transfer_weights(state, model, dates=dates))
    model.to(device)
    print(f"{args.model}: {count_parameters(model) / 1e6:.1f} M parameters on {device}")

    train_ds = ForestChangeDataset(args.data, "train", augment=True, seed=args.seed)
    val_ds = ForestChangeDataset(args.data, "val")
    g = torch.Generator().manual_seed(args.seed)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, generator=g,
                          num_workers=args.workers, drop_last=len(train_ds) > args.batch_size)
    val_dl = DataLoader(val_ds, args.batch_size, num_workers=args.workers)

    loss_fn = BCEDiceLoss(pos_weight=args.pos_weight).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=max(1, len(train_dl)))

    best, best_epoch, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(x)
        thr, val = evaluate(model, val_dl, device)
        row = {"epoch": epoch, "loss": total / len(train_ds), "val_f1": val["f1"],
               "val_iou": val["iou"], "threshold": thr, "seconds": round(time.time() - t0, 1)}
        history.append(row)
        print(json.dumps(row))
        if val["f1"] > best:
            best, best_epoch = val["f1"], epoch
            torch.save(model.state_dict(), out / "best.pt")
        elif epoch - best_epoch >= args.patience:
            print(f"early stop: no better val F1 since epoch {best_epoch}")
            break

    summary = {"model": args.model, "best_val_f1": best, "best_epoch": best_epoch,
               "args": vars(args), "history": history}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
