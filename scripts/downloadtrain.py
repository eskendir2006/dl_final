"""Download the COCO 2017 training subset and export it in YOLO format.
Run from the repository root:  python scripts/downloadtrain.py   (pip install fiftyone)
Note: with classes=["car", "bus"] the 2000 selected images all contain BOTH a car and a bus.
"""
import fiftyone as fo
import fiftyone.zoo as foz
from fiftyone import ViewField as F

CLASSES = open("data/test/classes.txt").read().split()   # same order as your Label Studio export

ds = foz.load_zoo_dataset(
    "coco-2017",
    split="train",
    label_types=["detections"],
    classes=["car", "bus"],
    max_samples=2000,
    seed=0,
    shuffle=True,
)

# keep only car and bus boxes; other objects (people, trucks...) become background
ds = ds.filter_labels("ground_truth", F("label").is_in(["car", "bus"]))

ds.export(
    export_dir="data/train_coco",
    dataset_type=fo.types.YOLOv5Dataset,
    label_field="ground_truth",
    classes=CLASSES,
    split="train",
)