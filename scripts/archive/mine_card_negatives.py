"""Add road photos that fool the card detector to its training set, as negatives.

The first card segmenter, trained on pasted cards only, took tail lights, sign boards
and stone blocks for cards: 61 false cards in 371 card-free test photos. This runs it
over the card-free road photos of the train split, and copies every photo where it
finds a card into data/processed/card_seg as an image with an empty label.

Only train-split photos are mined (scripts/make_card_dataset.is_val), so the test sets
used to judge it stay unseen. Run from the repo root, then fine-tune:
    python scripts/mine_card_negatives.py
    python scripts/train_card_detector.py --base models/weights/reference/card_seg.pt
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from make_card_dataset import BACKGROUNDS, is_val  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", default=str(ROOT / "models/weights/reference/card_seg.pt"))
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/card_seg")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    photos = [p for pattern in BACKGROUNDS for p in sorted(ROOT.glob(pattern)) if not is_val(p)]
    images, labels = args.out / "images" / "train", args.out / "labels" / "train"
    added = 0
    for i in range(0, len(photos), 32):
        batch = photos[i:i + 32]
        for path, result in zip(batch, model.predict([str(p) for p in batch], conf=args.conf,
                                                    verbose=False)):
            if len(result.boxes):
                name = f"neg_{path.parent.parent.name}_{path.stem}"
                shutil.copy(path, images / f"{name}.jpg")
                (labels / f"{name}.txt").write_text("")
                added += 1
    print(f"{added} of {len(photos)} card-free train photos fooled the detector; "
          f"added as negatives to {images}")


if __name__ == "__main__":
    main()
