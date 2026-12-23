"""Add real cards to the reference detector's training set, from MIDV-500 photos.

The card class was trained on synthetic renders only. On real cards it found about a
third at road-photo sizes (34% at 40 px, against 96% for synthetic cards) and almost
none filling the frame. data/raw/midv500 holds phone photos of a real (mock) ID card
with its outline as a mask (Hugging Face Noaman/midv500, one card design).

Each training photo's card is straightened through its four corners and laid on road
photos by make_card_dataset.py's own compose(), so it gets the same placement, slant,
light and blur as the synthetic cards. The close-up photos go in as they are too, so a
card filling the frame is not new to the model. The validation photos stay out of
training: they are the held-out test.

Run after add_a4_photos.py, from the repo root:
    python scripts/add_real_cards.py
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import make_card_dataset as synth  # noqa: E402
from src.core.road_plane import reference_corners  # noqa: E402

CARD = 0
LONG_SIDE = 1280


def straighten(image: np.ndarray, mask: np.ndarray):
    """The card warped flat to synth.CARD_W x CARD_H, long side across, or None."""
    corners = reference_corners(mask)
    if corners is None:
        return None, None
    if np.linalg.norm(corners[1] - corners[0]) < np.linalg.norm(corners[2] - corners[1]):
        corners = np.roll(corners, -1, axis=0)
    flat = np.float32([[0, 0], [synth.CARD_W, 0], [synth.CARD_W, synth.CARD_H],
                       [0, synth.CARD_H]])
    m = cv2.getPerspectiveTransform(corners.astype(np.float32), flat)
    return cv2.warpPerspective(image, m, (synth.CARD_W, synth.CARD_H)), corners


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw/midv500")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/card_seg")
    parser.add_argument("--composites", type=int, default=800)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    images, labels = args.out / "images" / "train", args.out / "labels" / "train"
    for old in list(images.glob("real_*.jpg")) + list(labels.glob("real_*.txt")):
        old.unlink()  # a rerun replaces, never stacks

    crops, closeups = [], 0
    for path in sorted((args.source / "images").glob("train*.jpg")):
        image = cv2.imread(str(path))
        mask = (cv2.imread(str(path).replace("images", "masks").replace(".jpg", ".png"),
                           cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        crop, corners = straighten(image, mask)
        if crop is None:
            continue
        crops.append(crop)
        # The close-up itself, shrunk; its label is the outline, not a box.
        h, w = image.shape[:2]
        s = min(1.0, LONG_SIDE / max(h, w))
        small = cv2.resize(image, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(images / f"real_close_{closeups:04d}.jpg"), small)
        (labels / f"real_close_{closeups:04d}.txt").write_text(
            f"{CARD} " + " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in corners) + "\n")
        closeups += 1

    groups = [[p for p in sorted(ROOT.glob(pattern)) if not synth.is_val(p)]
              for pattern in synth.BACKGROUNDS]
    alpha = synth.rounded_alpha()
    made = 0
    while made < args.composites:
        group = groups[int(rng.integers(len(groups)))]
        bg = cv2.imread(str(group[int(rng.integers(len(group)))]))
        if bg is None:
            continue
        bg, quad = synth.compose(bg, crops[int(rng.integers(len(crops)))], alpha, rng)
        if quad is None:
            continue
        h, w = bg.shape[:2]
        cv2.imwrite(str(images / f"real_{made:05d}.jpg"), synth.finish(bg, rng))
        (labels / f"real_{made:05d}.txt").write_text(
            f"{CARD} " + " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in quad) + "\n")
        made += 1
    print(f"{len(crops)} real cards straightened; added {closeups} close-ups and "
          f"{made} road composites to {images}")


if __name__ == "__main__":
    main()
