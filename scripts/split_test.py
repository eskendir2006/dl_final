"""Move the validation sessions out of data/test into data/val and split the metadata.
Run ONCE from the repository root:  python scripts/split_test.py
"""
import csv
import shutil
from pathlib import Path

VAL_SESSIONS = {"3"}          # sessions that become validation, e.g. the bus stop

src_img, src_lbl = Path("data/test/images"), Path("data/test/labels")
val_img, val_lbl = Path("data/val/images"), Path("data/val/labels")
val_img.mkdir(parents=True, exist_ok=True)
val_lbl.mkdir(parents=True, exist_ok=True)

with open("data/test_metadata.csv", newline="") as f:
    rows = list(csv.DictReader(f))
fields = list(rows[0].keys())

if not any(r["session_id"] in VAL_SESSIONS for r in rows):
    # already split: running again would overwrite val_metadata.csv with an empty table
    raise SystemExit("no validation sessions left in test_metadata.csv - split was already done")

for r in rows:
    if r["session_id"] == "":
        raise SystemExit(f"session_id missing for {r['file']}")
    if r["session_id"] in VAL_SESSIONS:
        stem = Path(r["file"]).stem
        shutil.move(src_img / r["file"], val_img / r["file"])
        shutil.move(src_lbl / f"{stem}.txt", val_lbl / f"{stem}.txt")
        r["split"] = "val"

for split in ["test", "val"]:
    part = [r for r in rows if r["split"] == split]
    with open(f"data/{split}_metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(part)
    print(f"{split}: {len(part)} photos, "
          f"{sum(r['negative'] == 'yes' for r in part)} negatives, "
          f"{sum(int(r['n_bus']) > 0 for r in part)} with a bus")

n_test = sum(r["split"] == "test" for r in rows)
if n_test < 80:
    print(f"WARNING: only {n_test} test photos, choose a smaller validation session")