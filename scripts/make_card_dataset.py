"""Build the reference detector's training set by pasting cards onto road photos.

No photo on disk shows a real card on a road, and none of the pothole weights learned
one. This takes card crops from a synthetic credit-card dataset and lays them on road
photos the way a card lying flat on the asphalt looks from a phone: any rotation, the
far edge shortened by camera tilt, a little perspective, blur, light and shade.

Labels are YOLO segmentation polygons, the card's four corners. A box would not do: the
pipeline reads the card's pixel area from its mask, and the box of a rotated card is up
to twice the card.

The roads are PothRGBD (MIT, close-ups) and the real A4 photos that scripts/add_a4_photos.py
has already put in the set (CC BY 4.0; whole streets, with cars and houses in view). The sheet
in those keeps its own label. Both split by spot, so no held-out road is used.

Run from the repo root after downloading images/train/ and yolo8Config.yaml of
lambdaWalker/creditCardDetectionDS (Apache-2.0) to data/raw/cards_synth:
    python scripts/add_a4_photos.py
    python scripts/make_card_dataset.py
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_pothole_seg_dataset import rgbd_splits  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CARD_ASPECT = 85.6 / 54.0  # ISO/IEC 7810 ID-1: bank cards and KTP alike
CORNER_RADIUS = 3.18 / 85.6  # ID-1 corner radius as a share of the width
CARD_W, CARD_H = 428, 270
TRAIN_SIZE = 640  # what the detector trains at; larger files only made each epoch three times as long


def backgrounds(rgbd: Path, out: Path, split: str) -> list:
    """Road photos of one split, one list per source."""
    photos = {p.stem: p for p in (rgbd / "images").glob("*.jpg")}
    return [[photos[s] for s, where in rgbd_splits(list(photos)).items() if where == split],
            sorted((out / "images" / split).glob("a4_*.jpg"))]


def card_crops(card_root: Path, val: bool):
    """Card bodies from the synthetic set, flattened to CARD_W x CARD_H.

    Only its train split is used: it has 3000 images with every label in one
    train.jsonl, where fetching the val split costs a request per file. Cards are
    divided between our train and val by file name.
    """
    names = yaml.safe_load((card_root / "yolo8Config.yaml").read_text())["names"]
    bodies = {i for i, n in names.items() if "front" in n.lower() or "back" in n.lower()}

    crops = []
    folder = card_root / "images" / "train"
    for line in (folder / "train.jsonl").read_text().splitlines():
        record = json.loads(line)
        if is_val(Path(record["file_name"])) != val:
            continue
        path = folder / record["file_name"]
        image = cv2.imread(str(path)) if path.exists() else None  # some failed to fetch
        if image is None:
            continue
        objects = record["objects"]
        for (x, y, bw, bh), category in zip(objects["bbox"], objects["category"]):
            if category not in bodies:
                continue
            aspect = max(bw, bh) / min(bw, bh)
            # Only cards lying close to square with the frame: the crop of a tilted
            # card would carry background into its corners.
            if abs(aspect - CARD_ASPECT) > 0.08:
                continue
            dx, dy = int(bw * 0.02), int(bh * 0.02)
            crop = image[max(0, y + dy):y + bh - dy, max(0, x + dx):x + bw - dx]
            if crop.size == 0:
                continue
            if bh > bw:
                crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
            crops.append(cv2.resize(crop, (CARD_W, CARD_H), interpolation=cv2.INTER_AREA))
    return crops


def rounded_alpha():
    alpha = np.zeros((CARD_H, CARD_W), np.uint8)
    r = int(CORNER_RADIUS * CARD_W)
    cv2.rectangle(alpha, (r, 0), (CARD_W - r, CARD_H), 255, -1)
    cv2.rectangle(alpha, (0, r), (CARD_W, CARD_H - r), 255, -1)
    for cx, cy in ((r, r), (CARD_W - r, r), (r, CARD_H - r), (CARD_W - r, CARD_H - r)):
        cv2.circle(alpha, (cx, cy), r, 255, -1)
    return alpha


def restyle(card, rng):
    """Light, tint, glare and shade, so the card is not the cleanest thing in the photo."""
    card = card.astype(np.float32)
    card = card * rng.uniform(0.5, 1.2) + rng.uniform(-25, 25)
    card *= rng.uniform(0.9, 1.1, size=3)
    if rng.random() < 0.3:  # glare from a sunny sky
        glare = np.zeros((CARD_H, CARD_W), np.float32)
        center = (int(rng.uniform(0, CARD_W)), int(rng.uniform(0, CARD_H)))
        axes = (int(rng.uniform(40, 200)), int(rng.uniform(20, 120)))
        cv2.ellipse(glare, center, axes, rng.uniform(0, 180), 0, 360, 1.0, -1)
        glare = cv2.GaussianBlur(glare, (0, 0), 25) * rng.uniform(0.2, 0.6)
        card = card * (1 - glare[..., None]) + 255 * glare[..., None]
    if rng.random() < 0.25:  # a shadow edge across the card
        shade = np.ones((CARD_H, CARD_W), np.float32)
        cut = int(rng.uniform(0.2, 0.8) * CARD_W)
        shade[:, :cut] = rng.uniform(0.35, 0.7)
        shade = cv2.GaussianBlur(shade, (0, 0), 8)
        card *= shade[..., None]
    return np.clip(card, 0, 255).astype(np.uint8)


def place(bg_shape, rng):
    """Corners of a card lying flat on the road, in image pixels, or None if it falls off."""
    h, w = bg_shape[:2]
    width = w * float(np.exp(rng.uniform(np.log(0.035), np.log(0.16))))
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32)
    corners *= [width / 2, width / CARD_ASPECT / 2]
    theta = rng.uniform(0, 2 * np.pi)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    corners = corners @ rot.T
    corners[:, 1] *= rng.uniform(0.45, 1.0)  # ground seen at a slant
    corners += rng.normal(0, width * 0.02, corners.shape)  # lens and slope
    span = corners.max(0) - corners.min(0)
    if span[0] >= w * 0.95 or span[1] >= h * 0.95:
        return None
    # Keep it on the lower 60% of the frame, where the road is in a dashcam shot;
    # a card floating in the sky teaches nothing.
    top = max(-corners[:, 1].min(), 0.4 * h)
    bottom = h - corners[:, 1].max()
    if bottom <= top:
        return None
    offset = [rng.uniform(-corners[:, 0].min(), w - corners[:, 0].max()),
              rng.uniform(top, bottom)]
    return (corners + offset).astype(np.float32)


def compose(bg, card, alpha, rng, taken):
    """Paste the card; None for its corners when it falls off or lies on the sheet (`taken`)."""
    quad = place(bg.shape, rng)
    if quad is None:
        return bg, None
    spot = np.zeros(bg.shape[:2], np.uint8)
    cv2.fillPoly(spot, [np.round(quad).astype(np.int32)], 1)
    if np.logical_and(spot, taken).any():
        return bg, None
    src = np.float32([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]])
    m = cv2.getPerspectiveTransform(src, quad)
    h, w = bg.shape[:2]
    warped = cv2.warpPerspective(restyle(card, rng), m, (w, h))
    a = cv2.warpPerspective(alpha, m, (w, h)).astype(np.float32) / 255
    blur = rng.uniform(0, 1.2)
    if blur > 0.3:
        warped = cv2.GaussianBlur(warped, (0, 0), blur)
        a = cv2.GaussianBlur(a, (0, 0), blur)
    out = bg.astype(np.float32) * (1 - a[..., None]) + warped.astype(np.float32) * a[..., None]
    return out.astype(np.uint8), quad


def finish(image, rng):
    """Sensor noise and JPEG loss over the whole frame, card and road alike."""
    if rng.random() < 0.5:
        noise = rng.normal(0, rng.uniform(2, 8), image.shape)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(45, 90))])
        image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return image


def shrink(image):
    scale = TRAIN_SIZE / max(image.shape[:2])
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR) if scale < 1 else image


def is_val(path: Path) -> bool:
    # Fixed by file name, so a card never lands in both splits across reruns.
    return zlib.crc32(path.name.encode()) % 10 == 0


def build(split, n, cards, groups, out, rng, negatives=0.15):
    """`groups` holds one list of road photos per source, drawn evenly, so the PothRGBD
    close-ups do not drown the fewer phone shots the app is used on."""
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    alpha = rounded_alpha()
    made = 0
    while made < n:
        group = groups[int(rng.integers(len(groups)))]
        bg_path = group[int(rng.integers(len(group)))]
        bg = cv2.imread(str(bg_path))
        if bg is None:
            continue
        own = bg_path.parents[2] / "labels" / split / f"{bg_path.stem}.txt"  # the sheet's, on A4 photos
        label = own.read_text() if bg_path.stem.startswith("a4_") else ""
        if rng.random() >= negatives:  # the rest stay empty: roads with no card
            taken = np.zeros(bg.shape[:2], np.uint8)
            for line in label.splitlines():
                points = np.array(line.split()[1:], float).reshape(-1, 2) * bg.shape[1::-1]
                cv2.fillPoly(taken, [points.astype(np.int32)], 1)
            bg, quad = compose(bg, cards[int(rng.integers(len(cards)))], alpha, rng, taken)
            if quad is None:
                continue
            h, w = bg.shape[:2]
            label += "0 " + " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in quad) + "\n"
        name = f"{split}_{made:05d}"
        cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), shrink(finish(bg, rng)))
        (out / "labels" / split / f"{name}.txt").write_text(label)
        made += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cards", type=Path, default=ROOT / "data/raw/cards_synth")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/reference_seg")
    parser.add_argument("--rgbd", type=Path, default=ROOT / "data/raw/pothrgbd")
    parser.add_argument("--train", type=int, default=3000)
    parser.add_argument("--val", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    for split, n in (("train", args.train), ("val", args.val)):
        cards = card_crops(args.cards, val=(split == "val"))
        groups = backgrounds(args.rgbd, args.out, split)
        if not all(groups):
            sys.exit("No road photos; run scripts/add_a4_photos.py first")
        print(f"{split}: {len(cards)} card crops, road photos per source "
              f"{[len(g) for g in groups]}")
        build(split, n, cards, groups, args.out, rng)

    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
