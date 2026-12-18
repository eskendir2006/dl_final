"""Find and group the detector's errors on the own test set.

Run from the repository root:
    python scripts/error_analysis.py [run]          (default run: strongaug_s0)

Uses the saved predictions at the confidence threshold chosen on validation.
Every error is one of:
    missed     a ground-truth box with no prediction of the same class at IoU >= 0.5
    false_box  a prediction that overlaps no ground-truth box (IoU < 0.5 with every box)
    wrong_class  a prediction that overlaps a ground-truth box of the OTHER class (IoU >= 0.5)
    (a box that hits an already-matched object counts as a duplicate -> false_box)

Each error is tagged with possible causes, then given ONE main cause in this order:
    small      the box is smaller than 32x32 px in the 960x1280 photo (COCO "small")
    occlusion  the ground-truth box is covered >= 30% by another ground-truth box
    crowded    the photo has >= 8 labeled vehicles (metadata column)
    light      night photo (metadata) or photo through a bus window (reflections, glare)
    negative   false box on a photo with no car or bus at all
    other      none of the above; look at the picture
The automatic causes are a starting point: check every error image by eye.

Writes results/errors/<run>_errors.csv, results/errors/<run>_summary.txt,
and results/plots/error_examples.png (crops of example errors grouped by cause).
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

RUN = sys.argv[1] if len(sys.argv) > 1 else "strongaug_s0"
CONF = json.loads(Path("results/thresholds.json").read_text())[RUN]
IMG, GT, PR = Path("data/test/images"), Path("data/test/labels"), Path(f"results/preds/{RUN}/labels")
NAMES = {0: "bus", 1: "car"}
OUT = Path("results/errors"); OUT.mkdir(parents=True, exist_ok=True)
meta = {r["file"]: r for r in csv.DictReader(open("data/test_metadata.csv"))}


def read(p, scored):
    out = []
    if p.exists():
        for l in p.read_text().splitlines():
            v = l.split()
            if not v:
                continue
            s = float(v[5]) if scored else 1.0
            if scored and s < CONF:
                continue
            c, xc, yc, w, h = int(v[0]), *map(float, v[1:5])
            out.append((c, np.array([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2]), s))
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def covered(box, others):
    """Fraction of `box` covered by the union of the other boxes (pixel grid approximation)."""
    if not others:
        return 0.0
    x1, y1, x2, y2 = box
    xs, ys = np.linspace(x1, x2, 20), np.linspace(y1, y2, 20)
    X, Y = np.meshgrid(xs, ys)
    hit = np.zeros_like(X, bool)
    for o in others:
        hit |= (X >= o[0]) & (X <= o[2]) & (Y >= o[1]) & (Y <= o[3])
    return hit.mean()


errors = []
n_tp = 0
for img_path in sorted(IMG.glob("*.jpg")):
    m = meta[img_path.name]
    H, W = cv2.imread(str(img_path)).shape[:2]
    gts, preds = read(GT / f"{img_path.stem}.txt", False), read(PR / f"{img_path.stem}.txt", True)
    preds.sort(key=lambda p: -p[2])
    matched = [False] * len(gts)
    for c, box, s in preds:                               # greedy matching, highest score first
        ious = [iou(box, g[1]) if g[0] == c and not matched[j] else 0 for j, g in enumerate(gts)]
        j = int(np.argmax(ious)) if ious else -1
        if j >= 0 and ious[j] >= 0.5:
            matched[j] = True; n_tp += 1
            continue
        other = [iou(box, g[1]) if g[0] != c else 0 for g in gts]
        k = int(np.argmax(other)) if other else -1
        if k >= 0 and other[k] >= 0.5:
            errors.append(dict(file=img_path.name, type="wrong_class", cls=f"{NAMES[gts[k][0]]}->{NAMES[c]}",
                               box=box, score=s, gt_box=gts[k][1]))
        else:
            same = [iou(box, g[1]) for g in gts if g[0] == c]
            errors.append(dict(file=img_path.name, type="false_box", cls=NAMES[c], box=box, score=s, gt_box=None,
                               best_iou=max(same, default=0.0)))
    for j, (c, box, _) in enumerate(gts):
        if not matched[j]:
            errors.append(dict(file=img_path.name, type="missed", cls=NAMES[c], box=box, score=0.0, gt_box=box))

    for e in [e for e in errors if e["file"] == img_path.name and "tags" not in e]:
        b = e["gt_box"] if e["gt_box"] is not None else e["box"]
        tags = []
        if (b[2] - b[0]) * W * (b[3] - b[1]) * H < 32 * 32:
            tags.append("small")
        if e["gt_box"] is not None and covered(b, [g[1] for g in gts if g[1] is not e["gt_box"]
                                                   and not np.array_equal(g[1], e["gt_box"])]) >= 0.3:
            tags.append("occlusion")
        if m["crowded"] == "yes":
            tags.append("crowded")
        if m["night"] == "yes" or m["through_window"] == "yes":
            tags.append("light")
        if m["negative"] == "yes":
            tags.append("negative")
        e["tags"] = tags
        e["cause"] = next((t for t in ["small", "occlusion", "crowded", "light", "negative"] if t in tags), "other")
        e["area_px"] = int((b[2] - b[0]) * W * (b[3] - b[1]) * H)

with open(OUT / f"{RUN}_errors.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["file", "type", "class", "score", "box_area_px", "best_iou_same_class", "main_cause", "all_causes",
                "night", "through_window", "crowded", "x1", "y1", "x2", "y2"])
    for e in errors:
        m = meta[e["file"]]
        b = e["box"] if e["type"] != "missed" else e["gt_box"]
        w.writerow([e["file"], e["type"], e["cls"], round(e["score"], 3), e["area_px"],
                    round(e.get("best_iou", 0.0), 2) if e["type"] == "false_box" else "", e["cause"],
                    "|".join(e["tags"]), m["night"], m["through_window"], m["crowded"], *np.round(b, 4)])

n_gt = sum(len(read(p, False)) for p in GT.glob("*.txt"))
lines = [f"run {RUN}, conf >= {CONF}: {n_tp} correct boxes of {n_gt} ground-truth boxes, {len(errors)} errors"]
lines.append("by type: " + ", ".join(f"{k}={v}" for k, v in Counter(e["type"] for e in errors).most_common()))
lines.append("by main cause: " + ", ".join(f"{k}={v}" for k, v in Counter(e["cause"] for e in errors).most_common()))
lines.append("type x main cause:")
for t in ["missed", "false_box", "wrong_class"]:
    c = Counter(e["cause"] for e in errors if e["type"] == t)
    lines.append(f"   {t:<12} " + ", ".join(f"{k}={v}" for k, v in c.most_common()))
fb = [e for e in errors if e["type"] == "false_box"]
loc = sum(0.1 <= e["best_iou"] < 0.5 for e in fb)
lines.append(f"false boxes: {loc} overlap a real box of the same class but IoU < 0.5 (poor localization / "
             f"duplicate), {len(fb) - loc} are on background or on an unlabeled object (truck, van, bus interior)")
lines.append("missed boxes per class: " + ", ".join(f"{k}={v}" for k, v in
             Counter(e["cls"] for e in errors if e["type"] == "missed").items()))
lines.append("false boxes per class: " + ", ".join(f"{k}={v}" for k, v in
             Counter(e["cls"] for e in errors if e["type"] == "false_box").items()))
neg = [f for f, r in meta.items() if r["negative"] == "yes"]
fp_neg = Counter(e["file"] for e in errors if e["file"] in neg)
lines.append(f"negative photos with at least one false box: {len(fp_neg)} of {len(neg)} "
             f"({sum(fp_neg.values())} false boxes)")
# recall by condition
for col in ["night", "through_window", "crowded", "small_objects"]:
    for val in ["yes", "no"]:
        files = {f for f, r in meta.items() if r[col] == val}
        g = sum(len(read(GT / f"{Path(f).stem}.txt", False)) for f in files)
        miss = sum(1 for e in errors if e["type"] == "missed" and e["file"] in files)
        if g:
            lines.append(f"recall where {col}={val}: {1 - miss / g:.2f} ({g} boxes, {miss} missed)")
small_gt = [e for e in errors if e["type"] == "missed" and "small" in e["tags"]]
lines.append(f"missed boxes that are small (<32x32 px): {len(small_gt)}")
(OUT / f"{RUN}_summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# figure: up to 3 crops per main cause, largest-confidence / largest-box first
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

order = ["small", "occlusion", "crowded", "light", "negative", "other"]
picked = []
for cause in order:
    es = [e for e in errors if e["cause"] == cause]
    es.sort(key=lambda e: (e["type"] != "false_box", -e["area_px"]) if cause != "small" else -e["area_px"])
    seen = set()
    for e in es:
        if e["file"] in seen:
            continue
        seen.add(e["file"]); picked.append(e)
        if sum(p["cause"] == cause for p in picked) == 3:
            break
cols = 4
rows = int(np.ceil(len(picked) / cols))
fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.2))
for ax in axes.flat:
    ax.axis("off")
for ax, e in zip(axes.flat, picked):
    img = cv2.cvtColor(cv2.imread(str(IMG / e["file"])), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    b = e["gt_box"] if e["type"] == "missed" else e["box"]
    x1, y1, x2, y2 = (b * [W, H, W, H]).astype(int)
    pad = max(60, int(1.0 * max(x2 - x1, y2 - y1)))
    X1, Y1, X2, Y2 = max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)
    crop = img[Y1:Y2, X1:X2].copy()
    color = (0, 200, 0) if e["type"] == "missed" else (230, 0, 0)
    cv2.rectangle(crop, (x1 - X1, y1 - Y1), (x2 - X1, y2 - Y1), color, 3)
    ax.imshow(crop)
    ax.set_title(f"{e['cause']}: {e['type']} ({e['cls']})\n{e['file'][:8]}", fontsize=9)
fig.suptitle(f"Example errors of {RUN} on own test set (green = missed GT box, red = wrong prediction)",
             fontsize=11)
fig.tight_layout()
Path("results/plots").mkdir(parents=True, exist_ok=True)
fig.savefig("results/plots/error_examples.png", dpi=130)
print("saved results/plots/error_examples.png")
