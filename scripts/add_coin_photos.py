"""Add the real coin photos to the reference detector's data set as a second class.

Takes data/raw/pothole_coin (fetched by scripts/fetch_coin_dataset.py), keeps only its
coin outlines, relabels them as class 1, and copies its train, valid and test splits
into data/processed/card_seg. Its potholes, water and sinkholes stay as unlabeled
background, which teaches the detector that a hole is not a coin.

Its test split becomes the only test set with real photos of a reference object, so
test images with a near-duplicate in its train split are left out.

Run after make_card_dataset.py and mine_card_negatives.py, from the repo root:
    python scripts/add_coin_photos.py
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
SOURCE_COIN = 0  # 'coin' in the source data.yaml: ['coin', 'pothole', 'sinkhole', 'water']
COIN = 1


def ahash(path: Path) -> np.ndarray:
    gray = cv2.resize(cv2.imread(str(path), 0), (16, 16), interpolation=cv2.INTER_AREA)
    return (gray > gray.mean()).flatten().astype(np.int16)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw/pothole_coin")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/card_seg")
    args = parser.parse_args()

    names = yaml.safe_load((args.source / "data.yaml").read_text())["names"]
    assert names[SOURCE_COIN] == "coin", f"class 0 is {names[SOURCE_COIN]}, not coin"

    train_hashes = np.array([ahash(p) for p in (args.source / "train/images").glob("*.jpg")])
    for split, target in (("train", "train"), ("valid", "val"), ("test", "test")):
        images, labels = args.out / "images" / target, args.out / "labels" / target
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        copied = coins = dropped = 0
        for image in sorted((args.source / split / "images").glob("*.jpg")):
            if split == "test" and (np.abs(train_hashes - ahash(image)).sum(1) <= 20).any():
                dropped += 1  # 20 of 256 bits: the same scene shot again
                continue
            label = args.source / split / "labels" / f"{image.stem}.txt"
            lines = label.read_text().splitlines() if label.exists() else []
            kept = [f"{COIN} " + " ".join(l.split()[1:]) for l in lines
                    if l.split() and int(l.split()[0]) == SOURCE_COIN]
            shutil.copy(image, images / f"coin_{image.name}")
            (labels / f"coin_{image.stem}.txt").write_text("\n".join(kept) + "\n" if kept else "")
            copied += 1
            coins += len(kept)
        print(f"{split}: {copied} photos, {coins} coins"
              + (f", {dropped} near-duplicates of train left out" if dropped else ""))

    data = yaml.safe_load((args.out / "data.yaml").read_text())
    data.update({"test": "images/test", "names": {0: "card", 1: "coin"}})
    (args.out / "data.yaml").write_text(yaml.safe_dump(data))
    print(f"Updated {args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
