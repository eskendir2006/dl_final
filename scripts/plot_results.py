"""Plot test mAP@0.5 per setup: one dot per seed, a bar at the mean. Reads results/experiment_log.csv.
Run from the repository root:  python scripts/plot_results.py   -> results/plots/test_map.png
"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rows = [r for r in csv.DictReader(open("results/experiment_log.csv")) if r["status"] == "ok"]
SETUPS = [("baseline", "Fine-tuned\ndefault (baseline)", "#257de0"),
          ("strongaug", "Fine-tuned\nstrong augmentation", "#f47230"),
          ("pretrained", "Pretrained COCO\nno fine-tuning", "#00b894")]
fig, ax = plt.subplots(figsize=(7, 4.2))
for x, (key, label, color) in enumerate(SETUPS):
    v = np.array([float(r["test_mAP50"]) for r in rows if r["setup"] == key])
    ax.hlines(v.mean(), x - 0.25, x + 0.25, color=color, lw=2)
    ax.scatter(np.full(len(v), x) + np.linspace(-0.08, 0.08, len(v)) * (len(v) > 1), v, s=60, color=color,
               edgecolor="white", linewidth=2, zorder=3)
    txt = f"{v.mean():.3f} ± {v.std(ddof=1):.3f}\n(3 seeds)" if len(v) > 1 else f"{v.mean():.3f}\n(1 run)"
    ax.text(x + 0.3, v.mean(), txt, va="center", fontsize=9, color="#333333")
ax.set_xticks(range(len(SETUPS)), [s[1] for s in SETUPS], fontsize=9)
ax.set_xlim(-0.5, len(SETUPS) - 0.1)
ax.set_ylim(0.40, 0.65)
ax.set_ylabel("mAP@0.5 on own test set (82 photos)")
ax.grid(axis="y", alpha=0.3)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.set_title("YOLO11n on own night/day street photos (dot = seed, bar = mean)", fontsize=10)
fig.tight_layout()
fig.savefig("results/plots/test_map.png", dpi=150)
print("saved results/plots/test_map.png")
