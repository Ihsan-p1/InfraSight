"""Build a pothole segmentation set from the real photos that carry pothole outlines.

The pothole model in use is detection-only, so its masks are boxes, 1.4x the hole's
area at the median on these photos. Two CC BY 4.0 sets have hand-drawn pothole
polygons: data/raw/pothole_coin and data/raw/pothole_a4. This keeps only their pothole
polygons, as class 0, in data/processed/pothole_seg.

- Coin set: its train, valid and test splits are kept; test photos that repeat a
  train scene are left out. Photos with a sinkhole are left out whole: unlabelled, they
  would teach that a hole is not a pothole, and labelled as one they would blur what a
  pothole is. Coins and water stay as unlabelled background.
- A4 set: scenes are split exactly as scripts/add_a4_photos.py splits them, so a road
  held out from the reference detector is held out here too. Photos are shrunk to
  1280 px on the long side.

Run from the repo root:
    python scripts/make_pothole_seg_dataset.py
"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_a4_photos import LONG_SIDE, ahash, split_of  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SAME_SCENE_BITS = 20  # of 256, as in add_a4_photos.py and add_coin_photos.py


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


def build(coin: Path, a4: Path, out: Path) -> dict:
    """Write the set to out and return the number of photos per split."""
    if out.exists():
        data = out / "data.yaml"
        if not data.exists() or yaml.safe_load(data.read_text()).get("names") != {0: "pothole"}:
            sys.exit(f"{out} exists and is not a pothole set; refusing to replace it")
        shutil.rmtree(out)
    counts = {}

    names = yaml.safe_load((coin / "data.yaml").read_text())["names"]
    pothole, sinkhole = names.index("pothole"), names.index("sinkhole")
    train_hashes = np.array([ahash(cv2.imread(str(p)))
                             for p in sorted((coin / "train/images").glob("*.jpg"))])
    for source, split in (("train", "train"), ("valid", "val"), ("test", "test")):
        for path in sorted((coin / source / "images").glob("*.jpg")):
            label = coin / source / "labels" / f"{path.stem}.txt"
            raw = label.read_text().split("\n") if label.exists() else []
            if any(l.split() and int(l.split()[0]) == sinkhole for l in raw):
                continue
            image = cv2.imread(str(path))
            if split == "test" and (np.abs(train_hashes - ahash(image)).sum(1)
                                    <= SAME_SCENE_BITS).any():
                continue
            write(out, split, f"coin_{path.stem}", image, pothole_lines(label, pothole))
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

    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out.resolve()), "train": "images/train", "val": "images/val",
        "test": "images/test", "names": {0: "pothole"}}))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coin", type=Path, default=ROOT / "data/raw/pothole_coin")
    parser.add_argument("--a4", type=Path, default=ROOT / "data/raw/pothole_a4")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/pothole_seg")
    args = parser.parse_args()
    counts = build(args.coin, args.a4, args.out)
    for split in ("train", "val", "test"):
        labels = list((args.out / "labels" / split).glob("*.txt"))
        holes = sum(len(p.read_text().splitlines()) for p in labels)
        print(f"{split}: {counts.get(split, 0)} photos, {holes} potholes")
    print(f"Wrote {args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
