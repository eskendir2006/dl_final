"""Optional experiment: COCO-pretrained YOLO11n WITHOUT fine-tuning on the own test set.

YOLO11n already knows car (COCO id 2) and bus (COCO id 5). We keep only those two classes
and rename them to this project's ids (bus=0, car=1), so the saved files have the same format
as the fine-tuned runs. The confidence threshold is chosen on the validation photos
(max mean F1 over the two classes), exactly like for the fine-tuned runs.

Run from the repository root (needs ultralytics; CPU is enough, about 1 minute):
    python scripts/pretrained_eval.py
Writes results/preds/pretrained_val/labels, results/preds/pretrained/labels and adds
"pretrained" to results/thresholds.json. Then run scripts/summarize_runs.py.
"""
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from eval_map import evaluate, iou, load

COCO_TO_OURS = {5: 0, 2: 1}          # COCO bus -> 0, COCO car -> 1
model = YOLO("yolo11n.pt")           # official COCO weights, downloaded by Ultralytics


def predict(split, name):
    out = Path("results/preds") / name / "labels"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.txt"):
        f.unlink()
    for r in model.predict(source=f"data/{split}/images", conf=0.001, imgsz=640,
                           classes=list(COCO_TO_OURS), stream=True, verbose=False):
        lines = [f"{COCO_TO_OURS[int(c)]} {x:.6f} {y:.6f} {w:.6f} {h:.6f} {s:.6f}"
                 for c, (x, y, w, h), s in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist(), r.boxes.conf.tolist())]
        (out / (Path(r.path).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
    return out


def mean_f1(gt_dir, pred_dir, conf, n_classes=2):
    stems = [p.stem for p in Path(gt_dir).glob("*.txt")]
    f1s = []
    for c in range(n_classes):
        tp = fp = n_gt = 0
        for s in stems:
            g = [b[1] for b in load(Path(gt_dir) / f"{s}.txt", False) if b[0] == c]
            p = sorted([b for b in load(Path(pred_dir) / f"{s}.txt", True) if b[0] == c and b[2] >= conf],
                       key=lambda b: -b[2])
            used = [False] * len(g); n_gt += len(g)
            for _, box, _ in p:
                ious = [iou(box, x) if not used[j] else 0 for j, x in enumerate(g)]
                j = int(np.argmax(ious)) if ious else -1
                if j >= 0 and ious[j] >= 0.5:
                    used[j] = True; tp += 1
                else:
                    fp += 1
        prec, rec = tp / max(tp + fp, 1), tp / max(n_gt, 1)
        f1s.append(2 * prec * rec / max(prec + rec, 1e-9))
    return float(np.mean(f1s))


val_dir = predict("val", "pretrained_val")
grid = np.round(np.arange(0.05, 0.91, 0.01), 2)
scores = [mean_f1("data/val/labels", val_dir, t) for t in grid]
best = float(grid[int(np.argmax(scores))])
print(f"validation: best mean F1 = {max(scores):.3f} at conf = {best}")
print("validation:", end=" "); evaluate("data/val/labels", val_dir, 2, best)

test_dir = predict("test", "pretrained")
print("test:"); evaluate("data/test/labels", test_dir, 2, best)

thr_file = Path("results/thresholds.json")
thr = json.loads(thr_file.read_text())
thr["pretrained"] = best
thr_file.write_text(json.dumps(thr, indent=2) + "\n")
