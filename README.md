# Car and Bus Detection on Own Night-Time Street Photos (CSCI1409 Final, Option B)

**Question:** Does one change to the training setup — **stronger data augmentation** — make a fine-tuned YOLO detector better on my own photos of cars and buses, compared with the framework's default settings at the same training budget (20 epochs)?

**Main metric:** mAP@0.5 on my own hand-labeled test set, mean ± std over 3 seeds.

**Answer in one line:** yes, strong augmentation beats the default fine-tuning (0.553 ± 0.037 vs 0.482 ± 0.035 mAP@0.5) — but the COCO-pretrained model *without any fine-tuning* is better than both (0.599). See [Results](#results) and [Negative result](#negative-result-fine-tuning-on-coco-made-the-model-worse).

---

## Repository structure

```
data/
  test/images/            own photos, hand-labeled (frozen since commit 498cf15, tag: test-set-v1)
  test/labels/            YOLO labels (empty .txt = photo with no target object)
  test/classes.txt        class order of the Label Studio export (0 bus, 1 car)
  val/images/, val/labels/  own photos from a different session than test
  test_metadata.csv, val_metadata.csv   per-photo session and conditions
  dataset.yaml            training config for Ultralytics (paths as used on Kaggle)
scripts/
  strip.py                apply EXIF rotation, remove EXIF/GPS
  csvwrite.py             write <split>_metadata.csv from the labels
  split_test.py           move validation sessions out of data/test (run once)
  downloadtrain.py        re-download the COCO training subset (FiftyOne)
  eval_map.py             recompute mAP@0.5 / precision / recall from saved files
  summarize_runs.py       recompute every reported number -> results/experiment_log.csv
  plot_losses.py, plot_results.py   figures in results/plots/
  error_analysis.py       find and group errors on the test set
  dup_check.py            near-duplicate check between splits
  pretrained_eval.py      optional run: pretrained YOLO11n without fine-tuning
results/
  experiment_log.csv      every run, including failed ones
  thresholds.json         confidence thresholds chosen on validation
  preds/<run>/labels/     saved test-set predictions (class xc yc w h score) for every reported number
  runs/<run>/results.csv  per-epoch training log from Ultralytics
  runs/strongaug_s0/weights/best.pt   trained weights of the final model
  errors/                 error lists and summaries
  plots/                  loss curves, results, error examples
  duplicate_check.txt
notebooke97cf4ac7b.ipynb  Kaggle notebook: training, thresholds, test predictions
demo.ipynb                one-cell inference demo
```

Training images (COCO subset) are **not** stored in the repository; they are re-downloaded with `scripts/downloadtrain.py`.
All scripts are run from the repository root.

---

## Data

### Classes
| ID | Class |
|----|-------|
| 0 | bus |
| 1 | car |

### Own data (test and validation)
- Taken by me with a phone camera, Almaty, December 2026, evening/night and day street scenes, partly through a bus window.
- Original photos with full metadata are kept locally and are not in the repository (they contain GPS location and unblurred plates/faces).
- Repository copies were processed as follows:
  1. downscaled to 960×1280 by Telegram;
  2. EXIF orientation applied to the pixels (`PIL.ImageOps.exif_transpose`) and all EXIF metadata removed, including GPS (checked: none of the 105 committed photos has any EXIF tag);
  3. readable license plates and recognizable faces blurred.
- Includes photos with **no car or bus** (negatives), so false boxes can be analysed.

| Split | Photos | Negatives | Photos with a bus | Boxes (bus / car) | Source |
|-------|--------|-----------|-------------------|-------------------|--------|
| Test  | 82   | 10 | 16   | 379 (22 / 357)     | own photos, sessions 1–2 |
| Val   | 23   | 4  | 4    | 92 (4 / 88)        | own photos, session 3 |
| Train | 2000 | 0  | 2000 | 10 869 (2979 / 7890) | COCO 2017 subset |

Test conditions (from `test_metadata.csv`): 34 night photos, 11 through a bus window, 13 crowded (≥ 8 vehicles), 10 with small objects, all with snow. The validation photos are all daytime, none through a window.

### Split and leakage prevention
- Photos were assigned to splits **by shooting session/location, never randomly**. No location, background or parked car appears in both test and validation.
- Sessions:
  - `1` — Night session → test (34 photos)
  - `2` — Day session → test (48 photos)
  - `3` — Day session, different route → validation (23 photos)
- The test set was committed and pushed in the first commit (`498cf15`, 2026-12-18 19:30 +05:00) **before any training run**, and has not been changed since. Tag `test-set-v1` points at that commit.
- Duplicate check (`python scripts/dup_check.py`, 64-bit difference hash): no near-duplicates between splits. Smallest Hamming distance test↔val = 17, test↔COCO train = 12, val↔COCO train = 14 (flag threshold ≤ 10). Result in `results/duplicate_check.txt`.
- The training data (COCO) contains no photos from my sessions.
- All model and threshold choices are made on validation; the test set is evaluated once at the end.

### Training data
- COCO 2017 train, images with the classes `car` and `bus`, random subset of 2000 images (`seed=0`), downloaded and exported to YOLO format with FiftyOne (`scripts/downloadtrain.py`).
- With `classes=["car", "bus"]` FiftyOne selected only images that contain **both** a car and a bus, so every training image has a bus and there are no negatives. This is a bias of the training set (see error analysis).
- Only `car` and `bus` boxes are kept; all other objects (people, trucks, ...) are background.
- License: COCO annotations CC BY 4.0; images under their original Flickr licenses. Source: https://cocodataset.org

### Metadata columns
| Column | Meaning |
|--------|---------|
| `session_id` | shooting session (see above) |
| `n_boxes`, `n_bus` | number of labeled vehicles / buses |
| `negative` | `yes` if the photo has no car or bus |
| `small_objects` | `yes` if any box is smaller than 32×32 px (COCO definition of "small") |
| `crowded` | `yes` if the photo has 8 or more vehicle boxes (my threshold) |
| `night`, `snow`, `through_window` | set by hand by looking at the photo |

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
8. **Reflections, posters, toy cars:** not labeled.
9. **Minimum size:** no minimum size.
10. **Negative photos:** submitted with no boxes → empty label file.

### Unclear cases
| Photo | Case | Decision |
|-------|------|----------|
| `4c956419-5271693175112280467.jpg` | white box-body delivery truck parked next to cars | **not labeled** (rule 3: delivery trucks are not cars or buses). The model calls it a *bus* (score 0.49). |
| `f46f641b-5271693175112280491.jpg` | small blue truck cab seen from the front, looks like a minivan | **not labeled** (rule 3: it is a light truck, not a minivan). The model calls it a *car* (0.73). |
| `f4db6ba1-5271693175112280533.jpg` | photo taken from inside a bus, the bus's own windows and handrails fill the frame | the bus I am sitting in is **not labeled**; only vehicles outside the window are. The model draws a *bus* box over the whole photo (0.58). |
| `8afafa95-5271693175112280466.jpg` | parked car completely under a snow-covered cover | **not labeled** (rule 5: the shape alone does not let me recognize it as a car with confidence). The model calls it a *car* (0.64). |

---

## Experiments

| Setup | Change | Seeds | Epochs | imgsz | mAP@0.5 (test) | Precision / Recall (test) |
|-------|--------|-------|--------|-------|----------------|---------------------------|
| Baseline | default Ultralytics settings | 3 | 20 | 640 | **0.482 ± 0.035** | 0.843 / 0.465 |
| Changed | stronger augmentation: `hsv_v=0.7` (default 0.4), `scale=0.8` (0.5), `degrees=5` (0), `mixup=0.2` (0) | 3 | 20 | 640 | **0.553 ± 0.037** | 0.868 / 0.515 |
| Optional | COCO-pretrained YOLO11n, no fine-tuning | 1 | – | 640 | **0.599** | 0.773 / 0.628 |

± is the sample standard deviation over the 3 seeds (`ddof=1`). Precision and recall are means over seeds, at each run's own confidence threshold chosen on validation.

Per class (mean over seeds): AP50 bus 0.277 → 0.368 → 0.465, car 0.687 → 0.739 → 0.733 (baseline → strong augmentation → pretrained).

Every run (`results/experiment_log.csv`):

| Run | Conf threshold (val) | Test mAP@0.5 | AP bus | AP car | P | R |
|-----|-----|-----|-----|-----|-----|-----|
| baseline_s0 (attempts 1 and 2) | – | failed: stopped before finishing, no weights | | | | |
| baseline_s0 | 0.321 | 0.442 | 0.228 | 0.656 | 0.845 | 0.462 |
| baseline_s1 | 0.651 | 0.498 | 0.287 | 0.708 | 0.932 | 0.325 |
| baseline_s2 | 0.318 | 0.506 | 0.315 | 0.696 | 0.752 | 0.607 |
| strongaug_s0 | 0.393 | 0.584 | 0.420 | 0.749 | 0.836 | 0.578 |
| strongaug_s1 | 0.459 | 0.563 | 0.393 | 0.734 | 0.889 | 0.488 |
| strongaug_s2 | 0.469 | 0.513 | 0.291 | 0.734 | 0.879 | 0.480 |
| pretrained | 0.26 | 0.599 | 0.465 | 0.733 | 0.773 | 0.628 |

- Model: YOLO11n (2.6 M parameters, 6.4 GFLOPs), pretrained on COCO, Ultralytics 8.4.247. Optimizer chosen automatically by Ultralytics: AdamW, lr 0.001667, batch 16. The COCO bus/car head weights are kept (`cls_remap=True`, "Transferred 499/499 items").
- Loss: YOLO11 detection loss = 7.5 · box loss (CIoU) + 0.5 · classification loss (BCE) + 1.5 · distribution focal loss.
- Confidence threshold for precision/recall: the threshold with the highest mean F1 over the two classes on the validation set, per run (`results/thresholds.json`).
- Final model: `strongaug_s0` (seed 0 of the changed setup; only its weights were downloaded from Kaggle, so it is the model used for the demo and the error analysis).
- Note: the saved thresholds are rounded to 3 decimals, so recomputed precision/recall can differ in the 3rd decimal from the notebook (strongaug_s2 recall 0.480 vs 0.478).

![test mAP](results/plots/test_map.png)

### Loss curves
![loss curves](results/plots/loss_curves.png)

Training and validation loss (box + cls + dfl) for all 3 seeds of each setup. Both are still going down at epoch 20, so both setups are under-trained at this budget. The bump at epochs 2–5 is the learning-rate warm-up; the drop after epoch 10 is Ultralytics switching mosaic augmentation off for the last 10 epochs (`close_mosaic=10`). With strong augmentation the gap between training and validation loss is smaller. Per-epoch validation mAP: `results/plots/val_map_curves.png`.

### Recompute mAP@0.5 from saved files (no model needed)
```
python scripts/eval_map.py --gt data/test/labels --pred results/preds/strongaug_s0/labels --conf 0.393
python scripts/summarize_runs.py          # all runs at once -> results/experiment_log.csv
```

---

## Error analysis

`python scripts/error_analysis.py strongaug_s0` matches the saved predictions (at the validation threshold 0.393) with the ground truth at IoU 0.5 and writes every error to `results/errors/strongaug_s0_errors.csv`. Each error gets one main cause in this order: small (< 32×32 px), occlusion (≥ 30% covered by another labeled box), crowded photo, light (night or through the bus window), negative photo, other. These are automatic tags; I checked the example images by eye.

Final model, strongaug_s0: 219 of 379 boxes found, **203 errors = 160 missed objects + 43 false boxes + 0 wrong class**.

| Main cause | Missed | False boxes |
|---|---|---|
| crowded scene | 43 | 8 |
| light (night / through window) | 31 | 17 |
| occlusion | 31 | – |
| small object | 21 | – |
| negative photo | – | 1 |
| other | 34 | 17 |

Recall by condition: night 0.49 vs day 0.64; through a window 0.40 vs 0.61; crowded 0.39 vs 0.67; photos with small objects 0.43 vs 0.62. Only 1 of the 10 negative photos gets a false box (a roof edge detected as a bus).

Looking at the 43 false boxes: 20 are on a real labeled vehicle but with IoU < 0.5 (box too large, covering two cars, or a second box on the same car); 23 are on background or on objects that the labeling rules exclude — delivery trucks and a light truck detected as bus/car, the inside of the bus I was sitting in and a bus-stop shelter detected as bus. Training on images that *all* contain a bus (see Training data) plausibly pushes the model to see buses in large boxy shapes.

Compared with the baseline (baseline_s0: 204 missed, 31 false boxes, 1 wrong class), strong augmentation mainly finds more objects (44 fewer misses) at the cost of 12 more false boxes.

![error examples](results/plots/error_examples.png)

---

## Negative result: fine-tuning on COCO made the model worse

The COCO-pretrained YOLO11n **without any fine-tuning** reaches 0.599 mAP@0.5 on my test set, higher than every fine-tuned run (best 0.584). The difference is mostly the bus class (AP 0.465 vs 0.277 for default fine-tuning).

Why: the pretrained model was already trained on all of COCO, including these 2000 images. Fine-tuning for 20 epochs on a small, biased slice of the same data (every image has a bus) adds nothing about my domain (night, snow, through a bus window) and makes the model forget part of what it knew. Validation did not warn me: on the 23 validation photos the fine-tuned model is better (strongaug_s0 0.882 vs pretrained 0.756 with the same `eval_map.py`), but the whole gap there comes from only 4 bus boxes (bus AP 1.00 vs 0.75, car AP 0.76 vs 0.76), and the validation photos are all daytime while 41% of the test photos are at night. Lessons: the validation set must look like the test set, and fine-tuning helps only if the training data adds something the pretrained model has not seen — e.g. my own labeled night photos.

---

## Reproducibility
- Hardware: Kaggle notebook, NVIDIA Tesla T4 (15 GB); about 6 min per 20-epoch run. Inference demo and evaluation also run on CPU.
- Python 3.13.16, torch 2.11.0+cu130, Ultralytics 8.4.247; pinned in `requirements.txt` (full Kaggle `pip freeze` in `requirements-kaggle-freeze.txt`).
- Seeds: 0, 1, 2 (`seed=s, deterministic=True`); COCO subset `seed=0`.
- Commands (as in `notebooke97cf4ac7b.ipynb`; on Kaggle the data folder is `/kaggle/input/datasets/eskendirusibaliev/data-final/data`, set `path:` in `data/dataset.yaml` to your copy):
  ```
  # data
  python scripts/downloadtrain.py
  # train baseline (s = 0, 1, 2)
  yolo detect train model=yolo11n.pt data=data/dataset.yaml epochs=20 imgsz=640 seed=s deterministic=True name=baseline_s{s}
  # train changed setup (s = 0, 1, 2)
  yolo detect train model=yolo11n.pt data=data/dataset.yaml epochs=20 imgsz=640 seed=s deterministic=True name=strongaug_s{s} hsv_v=0.7 scale=0.8 degrees=5.0 mixup=0.2
  # threshold on validation: max mean F1 (notebook cell "thresholds"), saved in results/thresholds.json
  # predictions on the test set (once, at the end)
  yolo detect predict model=runs/detect/strongaug_s0/weights/best.pt source=data/test/images conf=0.001 save_txt=True save_conf=True
  # evaluate on test
  python scripts/eval_map.py --gt data/test/labels --pred results/preds/strongaug_s0/labels --conf 0.393
  python scripts/summarize_runs.py
  # optional run without fine-tuning, error analysis, figures
  python scripts/pretrained_eval.py
  python scripts/error_analysis.py strongaug_s0
  python scripts/plot_losses.py; python scripts/plot_results.py; python scripts/dup_check.py
  ```
- Trained weights: [`results/runs/strongaug_s0/weights/best.pt`](https://github.com/eskendir2006/dl_final/blob/main/results/runs/strongaug_s0/weights/best.pt) (5.5 MB). Only the weights of the final model were kept; the other runs are documented by their predictions and logs.
- Inference demo: `demo.ipynb` (one cell: loads the weights and detects cars and buses on a new photo at the validation threshold 0.393).

---

## Privacy
No names, phone numbers, addresses or recognizable faces. Readable license plates and faces are blurred, and GPS metadata is removed from all photos in this repository.

## AI use
Claude (Anthropic) was used to explain concepts and suggest code snippets during the project, to draft the README template, and (Claude Code) to write the helper scripts for the experiment log, figures, error analysis, duplicate check and the pretrained-model evaluation, to fill in this README, and to draft the report and slides. I ran and checked all scripts and numbers myself and can explain every part.
