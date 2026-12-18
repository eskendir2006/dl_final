"""Recompute every test-set number from the saved prediction files and write the experiment log.

Run from the repository root:
    python scripts/summarize_runs.py

Needs only numpy (no model, no GPU). Reads:
    data/test/labels/                   hand-drawn ground truth
    results/preds/<run>/labels/         saved predictions (class xc yc w h score)
    results/thresholds.json             confidence thresholds chosen on validation
    results/runs/<run>/results.csv      per-epoch training log from Ultralytics
Writes:
    results/experiment_log.csv
"""
import contextlib
import csv
import io
import json
from pathlib import Path

import numpy as np

from eval_map import evaluate

GT = "data/test/labels"
THR = json.loads(Path("results/thresholds.json").read_text())
RUN_FOLDER = {"baseline_s0": "baseline_s0-2"}   # Ultralytics renamed the 3rd attempt of baseline_s0

CHANGE = {
    "baseline": "default Ultralytics settings",
    "strongaug": "hsv_v=0.7 scale=0.8 degrees=5 mixup=0.2",
    "pretrained": "COCO-pretrained yolo11n, no fine-tuning",
}


def test_metrics(run):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):               # eval_map prints per-class AP
        m, p, r = evaluate(GT, f"results/preds/{run}/labels", 2, THR[run])
    ap = [float(l.split("=")[1].split()[0]) for l in buf.getvalue().splitlines() if l.startswith("class")]
    return m, p, r, ap


def last_epoch(run):
    f = Path("results/runs") / RUN_FOLDER.get(run, run) / "results.csv"
    if not f.exists():
        return {}
    rows = list(csv.DictReader(f.open()))
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    return rows[-1]


log = []
# failed attempts, found in the notebook: Ultralytics only names a run "baseline_s0-2"
# when "baseline_s0" and a second attempt already exist; neither has weights.
for name in ["baseline_s0 (attempt 1)", "baseline_s0 (attempt 2)"]:
    log.append({"run": name, "setup": "baseline", "seed": 0, "epochs": 20, "imgsz": 640,
                "change": CHANGE["baseline"], "status": "failed",
                "notes": "stopped before finishing, no best.pt saved; re-run as baseline_s0-2"})

summary = {}
for setup, seeds in [("baseline", [0, 1, 2]), ("strongaug", [0, 1, 2]), ("pretrained", [None])]:
    for s in seeds:
        run = setup if s is None else f"{setup}_s{s}"
        if not Path(f"results/preds/{run}/labels").exists():
            continue
        m, p, r, ap = test_metrics(run)
        e = last_epoch(run)
        summary.setdefault(setup, []).append(m)
        log.append({
            "run": run, "setup": setup, "seed": "" if s is None else s,
            "epochs": 0 if s is None else 20, "imgsz": 640, "change": CHANGE[setup], "status": "ok",
            "val_mAP50_last_epoch": e.get("metrics/mAP50(B)", ""),
            "conf_threshold": THR[run],
            "test_mAP50": round(m, 4), "test_AP50_bus": ap[0], "test_AP50_car": ap[1],
            "test_precision": round(p, 3), "test_recall": round(r, 3),
            "notes": "",
        })

fields = ["run", "setup", "seed", "epochs", "imgsz", "change", "status", "val_mAP50_last_epoch",
          "conf_threshold", "test_mAP50", "test_AP50_bus", "test_AP50_car", "test_precision",
          "test_recall", "notes"]
with open("results/experiment_log.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(log)

for row in log:
    if row["status"] == "ok":
        print(f"{row['run']:<14} mAP50={row['test_mAP50']:.3f}  bus={row['test_AP50_bus']:.3f}  "
              f"car={row['test_AP50_car']:.3f}  P={row['test_precision']:.3f}  R={row['test_recall']:.3f}  "
              f"@conf {row['conf_threshold']}")
for setup, ms in summary.items():
    if len(ms) > 1:
        print(f"{setup}: test mAP@0.5 = {np.mean(ms):.3f} +/- {np.std(ms, ddof=1):.3f} "
              f"(sample std, n={len(ms)}; population std = {np.std(ms):.3f})")
