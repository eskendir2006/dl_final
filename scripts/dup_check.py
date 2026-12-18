"""Near-duplicate check between splits with a difference hash (dHash, 64 bits).

Run from the repository root:
    python scripts/dup_check.py
Compares every own test photo against every validation photo and every COCO training
image (data/train_coco, downloaded with scripts/downloadtrain.py, if present).
Pairs with Hamming distance <= MAX_DIST are reported as possible duplicates.
Writes results/duplicate_check.txt.
"""
from pathlib import Path

import numpy as np
from PIL import Image

MAX_DIST = 10   # out of 64 bits; 0 = identical, < ~10 = visually near-identical


def dhash(path, size=8):
    img = Image.open(path).convert("L").resize((size + 1, size), Image.LANCZOS)
    a = np.asarray(img, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def hashes(folder):
    files = sorted(Path(folder).glob("*.jpg"))
    return [f.name for f in files], np.array([dhash(f) for f in files])


splits = {"test": "data/test/images", "val": "data/val/images", "train": "data/train_coco/images/train"}
H = {k: hashes(v) for k, v in splits.items() if Path(v).exists()}

lines = [f"dHash 64-bit, flag if Hamming distance <= {MAX_DIST}"]
for a, b in [("test", "val"), ("test", "train"), ("val", "train")]:
    if a not in H or b not in H:
        lines.append(f"{a} vs {b}: skipped ({b} not found)")
        continue
    (na, ha), (nb, hb) = H[a], H[b]
    d = (ha[:, None, :] != hb[None, :, :]).sum(-1)          # all pairwise distances
    hits = np.argwhere(d <= MAX_DIST)
    lines.append(f"{a} ({len(na)}) vs {b} ({len(nb)}): min distance {d.min()}, "
                 f"{len(hits)} pairs <= {MAX_DIST}")
    for i, j in hits:
        lines.append(f"   {na[i]}  ~  {nb[j]}  (distance {d[i, j]})")

# within the test set: near-identical shots of the same scene (allowed, same split)
nt, ht = H["test"]
d = (ht[:, None, :] != ht[None, :, :]).sum(-1)
iu = np.triu_indices(len(nt), 1)
close = [(nt[i], nt[j], d[i, j]) for i, j in zip(*iu) if d[i, j] <= MAX_DIST]
lines.append(f"within test: {len(close)} near-identical pairs (same split, so no leakage)")
lines += [f"   {x} ~ {y} (distance {z})" for x, y, z in close]

Path("results/duplicate_check.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
