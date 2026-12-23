---
title: InfraSight
emoji: 🕳️
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.17.3
python_version: 3.12.12
app_file: app.py
pinned: false
license: agpl-3.0
---

# InfraSight

InfraSight measures potholes from one phone photo with a sheet of A4 paper beside it, and gives a
rough patching cost. For the 24 it measured in test photos, the area is
off by a median 13% against outlines drawn by hand.

![The app: a pothole outlined in yellow, the A4 sheet in blue, and the area and cost beside them](docs/screenshot.jpg)

It misses many holes. In its own test photos it missed 22 of 48, and on another person's phone photos it
missed about 6 holes in 10. No result has been checked against a tape measure yet.

Both segmentation models were trained for this project. It is built with PyTorch, Ultralytics YOLOv8,
Transformers, OpenCV and Gradio.

## One photo gives the area, the patch and a cost

```mermaid
flowchart LR
    P[Photo with an A4 sheet] --> S[YOLOv8-Seg<br/>pothole outline]
    P --> R[YOLOv8-Seg<br/>A4 sheet]
    R --> G[Scale and road plane<br/>from the sheet's corners]
    P --> D[Depth Anything V2<br/>checks the plane]
    D --> G
    S --> M[Area and patch]
    G --> M
    M --> K[Patching cost]
    M --> C[Damage class<br/>and volume]
    U[Depth from a ruler] --> C
```

- On asphalt, the cost is the patch rectangle times a published rate per m². It starts at the 2025 rate of
  Gresik, a regency in East Java, and you can type your own. It helps choose which holes to inspect first; it is not a
  budget (RAB).
- Type in the depth from a ruler to get the volume and, on asphalt, the damage class (Pd 01-2016-B) and the
  repair method (1992 patching guide) of Bina Marga, Indonesia's highway authority. The app does not guess depth, because
  [what it read from a photo was mostly camera tilt](docs/ACCURACY.md#why-the-photo-gives-no-depth).
- Holes within 1.5 m of the camera usually get a 3D view, with an estimated floor. The result can be saved as a
  PDF or CSV.
- Without an A4 sheet, or with one cut off by the photo's edge, there are no measurements. From more than 1.5 m
  away there is at most a rough area.
- Keep the whole sheet uncovered. The app does not notice a covered part, and then reads the hole too large.

The interface is in Indonesian and made for desktop screens.

## Run it

Python 3.10 to 3.12, tested on 3.11. A GPU is optional: a photo takes about 1 s on a laptop CPU. A minimal Linux
also needs the two libraries in `packages.txt`.

```bash
python -m venv venv              # python3 on some Linux systems
venv\Scripts\activate            # Windows
source venv/bin/activate         # Linux, macOS

# With an NVIDIA GPU. For CPU only, end the address in /cpu instead of /cu124.
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-local.txt

python app.py                    # http://localhost:7860
```

The model weights are not published yet, so a fresh clone shows the five sample photos but cannot
measure a new one. The 29 test scripts in `tests/` need no weights; `python tests/test_pipeline.py`, for example, runs the
whole pipeline with stub models.

## More detail

- [docs/ACCURACY.md](docs/ACCURACY.md): every measured figure, which ones you can recompute, and how the area, volume and cost are calculated
- [docs/TRAINING.md](docs/TRAINING.md): the training data with its licences, and the commands
- [docs/DEPLOY.md](docs/DEPLOY.md): putting the app on a free Hugging Face Space (not done yet)

## Licence and credits

Copyright (C) 2026 Ihsan-p1. [AGPL-3.0](LICENSE), like the
[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) library and weights it builds on. Versions published before 2026-12-20 were under MIT.

The models learned from PothRGBD (MIT), three photo sets by saras-project (CC BY 4.0) and rendered
cards by lambdaWalker (Apache-2.0); links are in [docs/TRAINING.md](docs/TRAINING.md). The road plane is
checked with [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) (Apache-2.0).

The photo in the screenshot and the sample photos are not under the AGPL. They are by saras-project,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), resized and with outlines drawn on; each source is in
[CREDITS.md](gradio_app/samples/CREDITS.md).
