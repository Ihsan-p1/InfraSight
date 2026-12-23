"""Verification test: the reference detector's training set is built from clean photos only.

Until 2026-12-23 the cards were pasted onto roads that included stock photos, and the coin
photos were two thirds stock too. scripts/make_card_dataset.py now pastes them onto PothRGBD
and the A4 set only. Built here from tiny fakes in a temporary folder.

Run: python tests/test_card_dataset.py
"""
import re
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import make_card_dataset as maker  # noqa: E402
from add_a4_photos import NAMES  # noqa: E402
from make_pothole_seg_dataset import rgbd_splits  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))


names = [f"20250227_{h:02d}{m:02d}00_x" for h in range(8, 18) for m in range(0, 60, 4)]
splits = rgbd_splits(names)
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    rgbd, out = tmp / "rgbd", tmp / "out"
    (rgbd / "images").mkdir(parents=True)
    for n in names:
        cv2.imwrite(str(rgbd / "images" / f"{n}.jpg"), np.full((48, 64, 3), 90, np.uint8))
    for split in ("train", "val", "test"):
        for part in ("images", "labels"):
            (out / part / split).mkdir(parents=True)
        cv2.imwrite(str(out / "images" / split / "a4_one.jpg"), np.full((960, 1280, 3), 90, np.uint8))
        (out / "labels" / split / "a4_one.txt").write_text("1 0.3 0.5 0.6 0.5 0.6 0.9 0.3 0.9\n")

    groups = maker.backgrounds(rgbd, out, "train")
    check("two sources: PothRGBD and the A4 photos", len(groups) == 2 and all(groups))
    check("only PothRGBD spots of the split are used",
          {p.stem for p in groups[0]} == {n for n in names if splits[n] == "train"})
    check("only A4 photos of the split are used", groups[1] == [out / "images/train/a4_one.jpg"])

    maker.build("val", 12, [np.full((maker.CARD_H, maker.CARD_W, 3), 200, np.uint8)], [groups[0]], out, np.random.default_rng(0))
    labels = [p.read_text() for p in (out / "labels/val").glob("val_*.txt")]
    check("a PothRGBD road gets a card and no sheet", len(labels) == 12 and any(labels) and not any("\n1 " in "\n" + t for t in labels))

    card = np.full((maker.CARD_H, maker.CARD_W, 3), 200, np.uint8)
    maker.build("train", 40, [card], [groups[1]], out, np.random.default_rng(0))
    made = sorted((out / "labels/train").glob("train_*.txt"))
    texts = [p.read_text().splitlines() for p in made]
    check("photos are written at the training size",
          all(max(cv2.imread(str(p)).shape[:2]) == 640 for p in (out / "images/train").glob("train_*.jpg")))
    check("a pasted photo keeps the sheet's own label", len(made) == 40 and all(any(l.startswith("1 ") for l in t) for t in texts))
    check("most photos get a card and some stay without", 25 <= sum(any(l.startswith("0 ") for l in t) for t in texts) < 40)

    def area(line):
        mask = np.zeros((480, 640), np.uint8)
        cv2.fillPoly(mask, [(np.array(line.split()[1:], float).reshape(-1, 2) * [640, 480]).astype(np.int32)], 1)
        return mask

    clash = [t for t in texts if len(t) == 2 and np.logical_and(area(t[0]), area(t[1])).any()]
    check("a card never lies on the sheet", not clash, str(clash[:1]))

for script in ("make_card_dataset.py", "add_a4_photos.py", "make_pothole_seg_dataset.py"):
    source = (ROOT / "scripts" / script).read_text(encoding="utf-8")
    bad = re.findall(r"multiple_pothole|pothole_coin|RDD2022|midv500", source, re.I)
    check(f"{script} reads none of the sets that were dropped", not bad, str(bad))
check("the classes are card and a4", NAMES == {0: "card", 1: "a4"})

print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
