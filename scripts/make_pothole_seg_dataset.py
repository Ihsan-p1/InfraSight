"""Build a pothole segmentation set from the real photos that carry pothole outlines.

Two sets with hand-drawn pothole polygons go in: data/raw/pothrgbd (PothRGBD, MIT on Kaggle,
taken with one depth camera) and data/raw/pothole_a4 (CC BY 4.0 phone photos). This keeps only
their pothole polygons, as class 0, in data/processed/pothole_outline. A photo set found online
is looked at by eye before it is added: a CC BY label is the uploader's claim, and an earlier
source of this script turned out to be two thirds stock photos.

- PothRGBD: photos of one spot were taken within three minutes of each other, so a longer gap
  starts a new spot, and spots go to train, val and test about 75 : 10 : 15. The four
  photos without an outline are left out: they show potholes.
- A4 set: scenes are split exactly as scripts/add_a4_photos.py splits them, so a road
  held out from the reference detector is held out here too. Photos are shrunk to
  1280 px on the long side.
- Bare road: scripts/bare_road_crops.csv lists crops of those train and val photos that show no
  hole, each one looked at. Every photo above holds a hole, and a model trained on them alone
  marked 77 % of an empty road as one (2026-12-23).

Run from the repo root:
    python scripts/make_pothole_seg_dataset.py
"""
import argparse
import csv
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_a4_photos import LONG_SIDE, ahash, split_of  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SAME_SCENE_BITS = 20  # of 256, as in add_a4_photos.py
CROPS = ROOT / "scripts/bare_road_crops.csv"
NEW_SPOT = timedelta(minutes=3)
VAL_SPOTS, TEST_SPOTS = (5, 13), (2, 9, 16)  # of every 20 spots, in the order they were taken


def rgbd_splits(stems: list) -> dict:
    """Split per PothRGBD photo, from the capture time its name starts with."""
    splits, spot, last = {}, -1, None
    for stem in sorted(stems):
        taken = datetime.strptime(stem[:15], "%Y%m%d_%H%M%S")
        if last is None or taken - last > NEW_SPOT:
            spot += 1
        last = taken
        splits[stem] = "val" if spot % 20 in VAL_SPOTS else "test" if spot % 20 in TEST_SPOTS else "train"
    return splits


def read_crops(path: Path) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return [{**row, **{k: int(row[k]) for k in ("x", "y", "size")}} for row in csv.DictReader(f)]


def write_bare(out: Path, crops: list):
    """Cut the hole-free crops from the photos already written, with empty labels."""
    for i, c in enumerate(crops):
        image = cv2.imread(str(out / "images" / c["split"] / f"{c['photo']}.jpg"))
        if image is None:
            sys.exit(f"{c['photo']} is not in the {c['split']} split; docs/TRAINING.md names the data set versions the crop list fits")
        holes = np.zeros(image.shape[:2], np.uint8)
        for line in (out / "labels" / c["split"] / f"{c['photo']}.txt").read_text().splitlines():
            points = np.array(line.split()[1:], float).reshape(-1, 2) * image.shape[1::-1]
            cv2.fillPoly(holes, [points.astype(np.int32)], 1)
        window = np.s_[c["y"]:c["y"] + c["size"], c["x"]:c["x"] + c["size"]]
        if holes[window].any():
            sys.exit(f"The crop of {c['photo']} touches a labelled hole")
        write(out, c["split"], f"bare_{i:03d}", image[window], [])


def pothole_lines(label: Path, pothole: int) -> list:
    """The label's pothole polygons, relabelled 0. Box lines (4 numbers) are dropped."""
    lines = label.read_text().splitlines() if label.exists() else []
    return ["0 " + " ".join(v[1:]) for v in map(str.split, lines)
            if len(v) >= 7 and int(v[0]) == pothole]


def write(out: Path, split: str, name: str, image: np.ndarray, lines: list):
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), image,
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out / "labels" / split / f"{name}.txt").write_text(
        "\n".join(lines) + "\n" if lines else "")


def build(rgbd: Path, a4: Path, out: Path, crops: Path = CROPS) -> dict:
    """Write the set to out and return the number of photos per split."""
    if out.exists():
        data = out / "data.yaml"
        if not data.exists() or yaml.safe_load(data.read_text()).get("names") != {0: "pothole"}:
            sys.exit(f"{out} exists and is not a pothole set; refusing to replace it")
        shutil.rmtree(out)
    counts = {}

    photos = {p.stem: p for p in (rgbd / "images").glob("*.jpg")}
    for stem, split in rgbd_splits(list(photos)).items():
        lines = pothole_lines(rgbd / "labels" / f"{stem}.txt", 0)
        if lines:
            write(out, split, f"rgbd_{stem}", cv2.imread(str(photos[stem])), lines)
            counts[split] = counts.get(split, 0) + 1

    # Same order and same scene rule as add_a4_photos.py, so scene numbers match.
    scenes = []
    for path in sorted(a4.glob("*/*/images/*.jpg")):
        project = path.parents[2]
        a4_names = yaml.safe_load((project / "data.yaml").read_text())["names"]
        image = cv2.imread(str(path))
        h = ahash(image)
        match = next((i for i, s in enumerate(scenes)
                      if np.abs(s - h).sum() <= SAME_SCENE_BITS), None)
        if match is None:
            scenes.append(h)
            match = len(scenes) - 1
        split = split_of(match)
        scale = LONG_SIDE / max(image.shape[:2])
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        label = path.parents[1] / "labels" / f"{path.stem}.txt"
        write(out, split, f"a4_{project.name}_{path.stem}"[:120], image,
              pothole_lines(label, a4_names.index("Pothole")))
        counts[split] = counts.get(split, 0) + 1

    bare = read_crops(crops)
    write_bare(out, bare)
    for c in bare:
        counts[c["split"]] += 1

    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out.resolve()), "train": "images/train", "val": "images/val",
        "test": "images/test", "names": {0: "pothole"}}))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rgbd", type=Path, default=ROOT / "data/raw/pothrgbd")
    parser.add_argument("--a4", type=Path, default=ROOT / "data/raw/pothole_a4")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/pothole_outline")
    args = parser.parse_args()
    counts = build(args.rgbd, args.a4, args.out)
    for split in ("train", "val", "test"):
        labels = list((args.out / "labels" / split).glob("*.txt"))
        holes = sum(len(p.read_text().splitlines()) for p in labels)
        print(f"{split}: {counts.get(split, 0)} photos, {holes} potholes")
    print(f"Wrote {args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
