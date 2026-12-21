"""Draw assets/f1_by_model.png from results/test_results.csv.

    python scripts/plot_results.py
"""
from pathlib import Path
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"IN": "#257de0", "BR": "#f47230"}  # India only, Brazil pre-trained
NAMES = {"IN": "Trained on Indian data only", "BR": "Pre-trained on Brazilian data"}
TEXT, MUTED = "#191919", "#666666"


def main():
    with open(ROOT / "results" / "test_results.csv") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: float(r["f1"]))

    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    labels = [f'{r["model"]}  [{r["init"]}]' for r in rows]
    values = [float(r["f1"]) for r in rows]
    colors = [COLORS[r["init"]] for r in rows]
    y = range(len(rows))
    ax.barh(y, values, height=0.62, color=colors, edgecolor="white", linewidth=2)
    for i, v in zip(y, values):
        ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=9, color=TEXT)

    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=9, color=TEXT)
    ax.set_xlim(0.70, 0.93)
    ax.set_xlabel("F1 on the three held-out test areas (deforestation class)", fontsize=9, color=MUTED)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")

    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in ("IN", "BR")]
    ax.legend(handles, [f"[IN] {NAMES['IN']}", f"[BR] {NAMES['BR']}"], loc="lower right", frameon=False, fontsize=8.5)
    ax.set_title("Test F1 by model (x-axis starts at 0.70)", loc="left", fontsize=11, color=TEXT)

    fig.tight_layout()
    out = ROOT / "assets" / "f1_by_model.png"
    fig.savefig(out, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
