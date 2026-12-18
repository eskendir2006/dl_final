import csv
from pathlib import Path
from PIL import Image

split = "test"
img_dir = Path(f"data/{split}/images")
lbl_dir = Path(f"data/{split}/labels")
classes = Path("data/test/classes.txt").read_text().split()   # from the Label Studio export
BUS = classes.index("bus")

with open(f"data/{split}_metadata.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["file", "split", "session_id", "n_boxes", "n_bus", "negative",
                "small_objects", "crowded", "night", "snow", "through_window", "motion_blur"])
    for img in sorted(img_dir.glob("*.jpg")):
        W, H = Image.open(img).size
        rows = [l.split() for l in (lbl_dir / (img.stem + ".txt")).read_text().splitlines() if l.strip()]
        n_bus = sum(int(r[0]) == BUS for r in rows)
        # COCO definition of "small": box area under 32x32 pixels
        small = any(float(r[3]) * W * float(r[4]) * H < 32 * 32 for r in rows)
        w.writerow([img.name, split, "", len(rows), n_bus, "yes" if not rows else "no",
                    "yes" if small else "no", "yes" if len(rows) >= 8 else "no",
                    "", "", "", ""])