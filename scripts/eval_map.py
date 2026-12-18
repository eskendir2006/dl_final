import argparse
from pathlib import Path
import numpy as np

def load(path, has_score):
    """Read a YOLO txt file -> list of (cls, box_xyxy, score)."""
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        v = line.split()
        if not v:
            continue
        c, xc, yc, w, h = int(v[0]), *map(float, v[1:5])
        s = float(v[5]) if has_score else 1.0
        out.append((c, np.array([xc - w/2, yc - h/2, xc + w/2, yc + h/2]), s))
    return out

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.0

def evaluate(gt_dir, pred_dir, n_classes, conf, iou_thr=0.5):
    stems = [p.stem for p in Path(gt_dir).glob("*.txt")]
    gts = {s: load(Path(gt_dir) / f"{s}.txt", False) for s in stems}
    preds = {s: load(Path(pred_dir) / f"{s}.txt", True) for s in stems}

    aps, tp_at, fp_at, n_gt_total = [], 0, 0, 0
    for c in range(n_classes):
        gt_c = {s: [g[1] for g in gts[s] if g[0] == c] for s in stems}
        used = {s: [False] * len(gt_c[s]) for s in stems}
        n_gt = sum(len(v) for v in gt_c.values())
        n_gt_total += n_gt
        dets = sorted([(p[2], s, p[1]) for s in stems for p in preds[s] if p[0] == c],
                      key=lambda d: -d[0])           # highest score first

        tp = np.zeros(len(dets)); fp = np.zeros(len(dets))
        for i, (score, s, box) in enumerate(dets):
            ious = [iou(box, g) for g in gt_c[s]]
            j = int(np.argmax(ious)) if ious else -1
            if j >= 0 and ious[j] >= iou_thr and not used[s][j]:
                used[s][j] = True; tp[i] = 1     # matches an unmatched GT box
            else:
                fp[i] = 1                        # no match, or GT already taken
            if score >= conf:
                tp_at += tp[i]; fp_at += fp[i]

        if n_gt == 0:
            continue
        rec = np.cumsum(tp) / n_gt
        prec = np.cumsum(tp) / np.maximum(np.cumsum(tp) + np.cumsum(fp), 1e-9)
        # all-point interpolated AP: area under the precision envelope
        r = np.concatenate([[0], rec, [1]]); p = np.concatenate([[1], prec, [0]])
        p = np.maximum.accumulate(p[::-1])[::-1]
        idx = np.where(r[1:] != r[:-1])[0]
        aps.append(float(np.sum((r[idx + 1] - r[idx]) * p[idx + 1])))
        print(f"class {c}: AP50 = {aps[-1]:.3f}  ({n_gt} GT boxes)")

    precision = tp_at / max(tp_at + fp_at, 1)
    recall = tp_at / max(n_gt_total, 1)
    print(f"mAP@0.5 = {np.mean(aps):.3f}")
    print(f"precision = {precision:.3f}, recall = {recall:.3f} at conf >= {conf:.3f}")
    return float(np.mean(aps)), precision, recall

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--conf", type=float, required=True)
    ap.add_argument("--classes", type=int, default=2)
    a = ap.parse_args()
    evaluate(a.gt, a.pred, a.classes, a.conf)
