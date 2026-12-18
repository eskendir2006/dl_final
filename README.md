# Car and Bus Detection on Own Night-Time Street Photos (CSCI1409 Final, Option B)

**Question:** Does one change to the training setup — 2x input size — make a fine-tuned YOLO detector better on my own photos of cars and buses, compared with the framework's default settings at the same training budget?

**Main metric:** mAP@0.5 on my own hand-labeled test set, mean ± std over 3 seeds.

---

## Repository structure

```
data/
  test/images/          own photos, hand-labeled (frozen, tag: test-set-v1)
  test/labels/          YOLO labels (empty .txt = photo with no target object)
  val/images/           own photos from different sessions than test
  val/labels/
  test_metadata.csv     per-photo session and conditions
  val_metadata.csv
  dataset.yaml          training config for Ultralytics
scripts/
  strip.py, split_test.py, csvwrite.py
results/
  experiment_log.csv    every run, including failed ones
  predictions/          saved test-set predictions for every reported number
```

Training images (COCO subset) are **not** stored in the repository; they are re-downloaded with `scripts/[TODO]`.

---

## Data

### Classes
| ID | Class |
|----|-------|
| 0 | bus |
| 1 | car |

### Own data (test and validation)
- Taken by me with a phone camera, Almaty, December 2026, evening/night street scenes, partly through a bus window.
- Original photos with full metadata are kept locally and are not in the repository (they contain GPS location and unblurred plates/faces).
- Repository copies were processed as follows:
  1. downscaled to 960×1280 by Telegram;
  2. EXIF orientation applied to the pixels (`PIL.ImageOps.exif_transpose`) and all EXIF metadata removed, including GPS;
  3. readable license plates and recognizable faces blurred.
- Includes photos with **no car or bus** (negatives), so false boxes can be analysed.

| Split | Photos | Negatives | Photos with a bus | Source |
|-------|--------|-----------|-------------------|--------|
| Test  | 82 | 10    | 16            | own photos |
| Val   | 23 | 4    | 4            | own photos |
| Train | [TODO] | [TODO]    | [TODO]        | COCO 2017 subset |

### Split and leakage prevention
- Photos were assigned to splits **by shooting session/location, never randomly**. No location, background or parked car appears in both test and validation.
- Sessions:
  - `1` — Night session → test
  - `2` — Day session → test
  - `3` — Day session, different route → validation
- The test set was committed and tagged (`test-set-v1`) **before any training run** and has not been changed since.
- Duplicate check: [TODO: e.g. perceptual hash comparison between splits, result].
- The training data (COCO) contains no photos from my sessions.
- All model and threshold choices are made on validation; the test set is evaluated once at the end.

### Training data
- COCO 2017 train, images containing `car` or `bus`, random subset of [TODO: 2000] images (`seed=0`), downloaded and exported to YOLO format with FiftyOne.
- Only `car` and `bus` boxes are kept; all other objects are background.
- License: COCO annotations CC BY 4.0; images under their original Flickr licenses. Source: https://cocodataset.org

### Metadata columns
| Column | Meaning |
|--------|---------|
| `session_id` | shooting session (see above) |
| `n_boxes`, `n_bus` | number of labeled vehicles / buses |
| `negative` | `yes` if the photo has no car or bus |
| `small_objects` | `yes` if any box is smaller than 32×32 px (COCO definition of "small") |
| `crowded` | `yes` if the photo has 8 or more vehicle boxes (my threshold) |
| `night`, `snow`, `through_window`, `motion_blur` | set by hand by looking at the photo |

---

## Labeling rules

Labeled by hand in Label Studio, exported in YOLO format.

1. **Car:** passenger cars, including SUVs and minivans.
2. **Bus:** city buses.
3. **Not labeled:** trucks, pickups, delivery vans.
4. **Occlusion:** a vehicle is labeled if roughly 25–30% or more of it is visible and it can be recognized. The box covers the **visible part only**. Overlapping boxes are allowed; one box per vehicle.
5. **Slivers:** not labeled if only a small piece is visible (a mirror, part of a bumper, a wheel) and the vehicle cannot be recognized with confidence.
6. **Truncation at the image edge:** same rule as occlusion.
7. **Blur / photos through a window:** a vehicle is labeled if it can still be identified; photos too blurred to label confidently were removed.
8. **Reflections, posters, toy cars:**  not labeled.
9. **Minimum size:** no minimum size.
10. **Negative photos:** submitted with no boxes → empty label file.

### Unclear cases
[TODO: 2–4 examples with image file names and the decision taken, e.g. `test_017.jpg` — minibus partly hidden behind a car, labeled as bus because ...]

---

## Experiments

| Setup | Change | Seeds | Epochs | imgsz | mAP@0.5 (test) |
|-------|--------|-------|--------|-------|----------------|
| Baseline | default Ultralytics settings | 3 | [TODO] | 640 | [TODO mean ± std] |
| Changed | [TODO] | 3 | [TODO] | [TODO] | [TODO mean ± std] |
| Optional | pretrained, no fine-tuning | 1 | – | 640 | [TODO] |

- Model: [TODO: e.g. YOLO11n pretrained on COCO], Ultralytics [TODO version].
- Confidence threshold for precision/recall: [TODO], chosen on validation.
- Full log of all runs, including failed ones: `results/experiment_log.csv`.

### Recompute mAP@0.5 from saved files (no model needed)
```
[TODO: exact command, e.g. python scripts/eval_map.py --gt data/test/labels --pred results/predictions/<run>/]
```

---

## Reproducibility
- Hardware: [TODO: GPU model, Colab/Kaggle]
- Python [TODO], libraries pinned in `requirements.txt`
- Seeds: [TODO]
- Commands:
  ```
  [TODO: train baseline]
  [TODO: train changed setup]
  [TODO: evaluate on test]
  ```
- Trained weights: [TODO: link]
- Inference demo: [TODO: notebook name, one cell]

---

## Privacy
No names, phone numbers, addresses or recognizable faces. Readable license plates and faces are blurred, and GPS metadata is removed from all photos in this repository.

## AI use
[TODO: same statement as in the report — which tools, for what, and that you checked the output. E.g. Claude (chat) was used to explain concepts, suggest code snippets and draft this README template; all content was checked and completed by me.]
