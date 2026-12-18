"""Plot training and validation loss curves for the main models from the Ultralytics logs.

Run from the repository root:
    python scripts/plot_losses.py
Writes results/plots/loss_curves.png and results/plots/val_map_curves.png.
Total loss = box_loss + cls_loss + dfl_loss (the three terms YOLO11 optimises).
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = {"baseline": ["baseline_s0-2", "baseline_s1", "baseline_s2"],
        "strongaug": ["strongaug_s0", "strongaug_s1", "strongaug_s2"]}
COLOR = {"baseline": "#257de0", "strongaug": "#f47230"}


def read(run):
    rows = list(csv.DictReader(open(Path("results/runs") / run / "results.csv")))
    rows = [{k.strip(): float(v) for k, v in r.items()} for r in rows]
    ep = [r["epoch"] for r in rows]
    tr = [r["train/box_loss"] + r["train/cls_loss"] + r["train/dfl_loss"] for r in rows]
    va = [r["val/box_loss"] + r["val/cls_loss"] + r["val/dfl_loss"] for r in rows]
    mp = [r["metrics/mAP50(B)"] for r in rows]
    return ep, tr, va, mp


fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, setup in zip(axes, RUNS):
    for i, run in enumerate(RUNS[setup]):
        ep, tr, va, _ = read(run)
        ax.plot(ep, tr, color=COLOR[setup], lw=1.5, alpha=0.9, label="train" if i == 0 else None)
        ax.plot(ep, va, color=COLOR[setup], lw=1.5, ls="--", alpha=0.9, label="validation" if i == 0 else None)
    ax.set_title(f"{setup} (3 seeds)")
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)
    ax.legend()
axes[0].set_ylabel("total loss (box + cls + dfl)")
fig.suptitle("YOLO11n fine-tuning: training vs validation loss")
fig.tight_layout()
fig.savefig("results/plots/loss_curves.png", dpi=150)

fig, ax = plt.subplots(figsize=(6, 4))
for setup in RUNS:
    for i, run in enumerate(RUNS[setup]):
        ep, _, _, mp = read(run)
        ax.plot(ep, mp, color=COLOR[setup], lw=1.5, label=setup if i == 0 else None)
ax.set_xlabel("epoch"); ax.set_ylabel("validation mAP@0.5"); ax.grid(alpha=0.3); ax.legend()
ax.set_title("Validation mAP@0.5 per epoch (own val photos)")
fig.tight_layout()
fig.savefig("results/plots/val_map_curves.png", dpi=150)
print("saved results/plots/loss_curves.png, results/plots/val_map_curves.png")
