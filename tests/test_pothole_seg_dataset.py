"""Verification test: scripts/make_pothole_seg_dataset.py builds a clean pothole set.

Builds the set from tiny fake copies of data/raw/pothole_coin and data/raw/pothole_a4
in a temporary folder, so no real data is needed.

Run: python tests/test_pothole_seg_dataset.py
"""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from add_a4_photos import split_of  # noqa: E402
from make_pothole_seg_dataset import build  # noqa: E402

POLY = "0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4"
results = []


def check(name, ok):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")


def photo(seed, size=(64, 64)):
    """Noise photo: different seeds give scenes far apart by average hash."""
    return np.random.default_rng(seed).integers(0, 255, (*size, 3), dtype=np.uint8)


def put(folder, stem, image, lines):
    (folder / "images").mkdir(parents=True, exist_ok=True)
    (folder / "labels").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / "images" / f"{stem}.jpg"), image)
    (folder / "labels" / f"{stem}.txt").write_text("\n".join(lines))


def labels_of(out, split, stem):
    return (out / "labels" / split / f"{stem}.txt").read_text().splitlines()


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    coin, a4, out = tmp / "coin", tmp / "a4", tmp / "out"
    coin.mkdir()
    (coin / "data.yaml").write_text(yaml.safe_dump(
        {"names": ["coin", "pothole", "sinkhole", "water"]}))
    put(coin / "train", "mixed", photo(1), [f"0 {POLY}", f"1 {POLY}", f"3 {POLY}",
                                            "1 0.5 0.5 0.2 0.2"])
    put(coin / "train", "sink", photo(2), [f"1 {POLY}", f"2 {POLY}"])
    put(coin / "valid", "plain", photo(3), [f"1 {POLY}"])
    put(coin / "test", "dup", photo(1), [f"1 {POLY}"])
    put(coin / "test", "fresh", photo(4), [f"1 {POLY}"])

    for project, scene_seed in (("p1", 10), ("p2", 10), ("p3", 11)):
        (a4 / project).mkdir(parents=True)
        (a4 / project / "data.yaml").write_text(yaml.safe_dump(
            {"names": ["A4 paper", "Pothole"]}))
        put(a4 / project / "test", "shot", photo(scene_seed, (3000, 2000)),
            [f"0 {POLY}", f"1 {POLY}"])

    counts = build(coin, a4, out)

    check("coin pothole kept as class 0; coin, water and box lines dropped",
          labels_of(out, "train", "coin_mixed") == [f"0 {POLY}"])
    check("a photo with a sinkhole is left out",
          not (out / "images" / "train" / "coin_sink.jpg").exists())
    check("coin valid goes to val", (out / "images" / "val" / "coin_plain.jpg").exists())
    check("coin test near-duplicate of train is left out",
          not (out / "images" / "test" / "coin_dup.jpg").exists()
          and (out / "images" / "test" / "coin_fresh.jpg").exists())

    a4_files = sorted(out.glob("images/*/a4_*.jpg"))
    split = {p.stem: p.parent.name for p in a4_files}
    check("same A4 scene from two projects lands in one split",
          len(a4_files) == 3 and split["a4_p1_shot"] == split["a4_p2_shot"])
    check("A4 scenes use the reference set's split rule",
          split["a4_p1_shot"] == split_of(0) and split["a4_p3_shot"] == split_of(1))
    any_a4 = a4_files[0]
    check("A4 sheet dropped, its pothole relabelled 0",
          labels_of(out, any_a4.parent.name, any_a4.stem) == [f"0 {POLY}"])
    check("A4 photos shrunk to 1280 px on the long side",
          max(cv2.imread(str(any_a4)).shape[:2]) == 1280)

    data = yaml.safe_load((out / "data.yaml").read_text())
    check("data.yaml names one class, pothole, with train, val and test",
          data["names"] == {0: "pothole"}
          and (data["train"], data["val"], data["test"]) == ("images/train", "images/val",
                                                             "images/test"))
    check("counts reported per split", sum(counts.values()) == 3 + 3)

    other = tmp / "other"
    other.mkdir()
    (other / "data.yaml").write_text(yaml.safe_dump({"names": {0: "card"}}))
    try:
        build(coin, a4, other)
        refused = False
    except SystemExit:
        refused = True
    check("refuses to overwrite a folder that is not a pothole set",
          refused and (other / "data.yaml").exists())

print()
print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
