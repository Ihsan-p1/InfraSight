# Training the two models

Both models learn only from photos with a clear licence. The weights before 2026-12-23 did not: two
Roboflow sets labelled CC BY 4.0 turned out to hold iStock, Adobe Stock, Getty and Fotolia photos.
Those weights were never published, and `tests/test_weights_hub.py` keeps them out of the config.

| Data | Licence | Used for |
|---|---|---|
| [PothRGBD](https://www.kaggle.com/datasets/mahyeks/pothrgbd-rgb-and-depth-images-of-potholes) by Yurdakul and Taşdemir ([paper](https://arxiv.org/abs/2505.04207)), 1000 photos | MIT | Pothole outlines; roads to paste cards on |
| Three Roboflow projects by saras-project ([pothole_dataset-t60ki](https://universe.roboflow.com/saras-project/pothole_dataset-t60ki), [pothole_annotations-qgrp7](https://universe.roboflow.com/saras-project/pothole_annotations-qgrp7), [pothole_dataset_annotations](https://universe.roboflow.com/saras-project/pothole_dataset_annotations)), 235 phone photos, 128 of them distinct | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Pothole outlines and A4 sheets |
| [lambdaWalker/creditCardDetectionDS](https://huggingface.co/datasets/lambdaWalker/creditCardDetectionDS), rendered cards | Apache-2.0 | The card class, which the app does not use |
| Ultralytics `yolov8m-seg.pt` and `yolov8n-seg.pt` (COCO) | AGPL-3.0 | Starting weights |

Training wants an NVIDIA GPU with at least 6 GB of VRAM; on an RTX 3050 each of the two models takes about
50 minutes.

Unpack PothRGBD's `images.zip` and `labels.zip` into `data/raw/pothrgbd/images/` and `labels/`, and put the cards'
`images/train/` (with its `train.jsonl`) and `yolo8Config.yaml` in `data/raw/cards_synth/`. Unzip each A4 project, in
YOLOv8 segmentation format, into `data/raw/pothole_a4/<project name>/`:
version 4 of `pothole_dataset-t60ki` and version 2 of the other two. The list of bare-road crops names
the photos as those versions do, and the script stops if it cannot find one.

1. **Pothole outlines (`pothole_outline_v2.pt`, YOLOv8m-seg).** 902 road photos and 84 crops of
   bare road (12 more for validation), picked by eye and listed in `scripts/bare_road_crops.csv`. A first run without the bare
   road marked 77% of an empty road as one hole.

```bash
python scripts/make_pothole_seg_dataset.py
python scripts/train_card_detector.py --data data/processed/pothole_outline/data.yaml --base yolov8m-seg.pt --batch 8 --workers 2 --run pothole/pothole_outline --out models/weights/pothole_seg/pothole_outline_v2.pt
```

2. **A4 sheet (`reference_seg_v7.pt`, YOLOv8n-seg).** 119 A4 photos and 3000 road photos, most with a
   card pasted on; half of those roads show the sheet too.

```bash
python scripts/add_a4_photos.py
python scripts/make_card_dataset.py
python scripts/train_card_detector.py --data data/processed/reference_seg/data.yaml --run card/reference_clean --out models/weights/reference/reference_seg_v7.pt
```

Photos are split by place: PothRGBD by the time each photo was taken, the A4 photos by groups of near-identical images. A feature
match between held-out and training photos found one pair that shows the same place, A4 test photo
`Pothole_30`. About a fifth of the source A4 outlines sit beside the sheet, not on it, so
`add_a4_photos.py` leaves out 43 of the 235 photos.

The sheet model has one known mistake: on 900 dashcam photos ([RDD2022](https://github.com/sekilab/RoadDamageDetector), used for this check only) it
took the sky for a sheet 33 times. In 32 of them the "sheet" touched the photo's edge, where the app
refuses it; in one it did not, and holes in that photo would be measured wrongly.

Earlier experiments are in `scripts/archive/`.

## Cards and coins were tried and taken out

Bank cards and coins were tried and taken out on 2026-12-23. The photos the coins were learned from
were mostly stock photos. The card detector knew cards from synthetic renders only, and on
photos with no reference in them it took trouser legs, windows and signs for cards.
