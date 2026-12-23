"""Start the reference detector's data set with the real A4-sheet photos.

data/raw/pothole_a4 holds three CC BY 4.0 Roboflow projects by saras-project, phone
photos of potholes with an A4 sheet beside them. The projects overlap: 235 photos, 128
distinct scenes. Each scene goes to one split only, so the same road never sits in
train and test. Photos are shrunk to 1280 px on the long side; the detector trains at
640 and the originals are 5712 px.

Run from the repo root, before make_card_dataset.py:
    python scripts/add_a4_photos.py
"""
import argparse
import shutil
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
NAMES = {0: "card", 1: "a4"}
A4 = 1
LONG_SIDE = 1280


def ahash(image: np.ndarray) -> np.ndarray:
    gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (16, 16),
                      interpolation=cv2.INTER_AREA)
    return (gray > gray.mean()).flatten().astype(np.int16)


def on_white_sheet(image: np.ndarray, label_line: str, margin: int = 25) -> bool:
    """Whether a label's outline sits on something brighter than the road around it.

    About a fifth of the source outlines sit beside the sheet, not on it: seen by eye on
    3 of the 6 distinct test photos the first A4 model missed. A white sheet on asphalt
    reads well above its surroundings; a shaded sheet can fail this and be dropped too,
    which costs a photo, while a misplaced outline costs a wrong lesson.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    points = (np.array(label_line.split()[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
    inside = np.zeros((h, w), np.uint8)
    cv2.fillPoly(inside, [points], 1)
    ring = cv2.dilate(inside, np.ones((41, 41), np.uint8)) - inside
    if inside.sum() == 0 or ring.sum() == 0:
        return False
    return gray[inside == 1].mean() >= gray[ring == 1].mean() + margin


def split_of(scene: int) -> str:
    bucket = zlib.crc32(str(scene).encode()) % 10
    return "test" if bucket < 2 else "val" if bucket < 3 else "train"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw/pothole_a4")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/reference_seg")
    args = parser.parse_args()
    if args.out.exists():
        data = args.out / "data.yaml"
        if not data.exists() or yaml.safe_load(data.read_text()).get("names") != NAMES:
            sys.exit(f"{args.out} exists and is not a reference set; refusing to replace it")
        shutil.rmtree(args.out)

    scenes, counts, dropped = [], {}, 0
    for image_path in sorted(args.source.glob("*/*/images/*.jpg")):
        project = image_path.parents[2]
        names = yaml.safe_load((project / "data.yaml").read_text())["names"]
        a4_class = names.index("A4 paper")
        label = image_path.parents[1] / "labels" / f"{image_path.stem}.txt"
        lines = label.read_text().splitlines() if label.exists() else []
        kept = [f"{A4} " + " ".join(l.split()[1:]) for l in lines
                if l.split() and int(l.split()[0]) == a4_class]

        image = cv2.imread(str(image_path))
        h = ahash(image)
        # 20 of 256 bits: the same scene from another project or another frame
        match = next((i for i, s in enumerate(scenes) if np.abs(s - h).sum() <= 20), None)
        if match is None:
            scenes.append(h)
            match = len(scenes) - 1
        split = split_of(match)

        scale = LONG_SIDE / max(image.shape[:2])
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        # Scene first, then this check: dropping a photo must not shift which split
        # the remaining scenes land in.
        if not all(on_white_sheet(image, line) for line in kept):
            dropped += 1
            continue
        name = f"a4_{project.name}_{image_path.stem}"[:120]
        images = args.out / "images" / split
        labels = args.out / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(images / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (labels / f"{name}.txt").write_text("\n".join(kept) + "\n" if kept else "")
        counts[split] = counts.get(split, 0) + 1

    print(f"{len(scenes)} scenes; photos per split {counts}; "
          f"{dropped} left out with an A4 outline off the sheet")
    (args.out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(args.out.resolve()), "train": "images/train", "val": "images/val",
        "test": "images/test", "names": NAMES}))
    print(f"Wrote {args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
