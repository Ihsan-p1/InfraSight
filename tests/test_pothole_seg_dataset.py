"""Verification test: scripts/make_pothole_seg_dataset.py builds a clean pothole set.

Builds the set from tiny fake copies of data/raw/pothrgbd and data/raw/pothole_a4 in a
temporary folder, so no real data is needed. The coin set must not come back: about two
thirds of it are stock photos its uploader could not license (found 2026-12-23).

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
import make_pothole_seg_dataset as maker  # noqa: E402
from make_pothole_seg_dataset import build, rgbd_splits  # noqa: E402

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
    rgbd, a4, out = tmp / "rgbd", tmp / "a4", tmp / "out"
    put(rgbd, "20250227_100000_a", photo(1), [f"0 {POLY}", "0 0.5 0.5 0.2 0.2"])
    put(rgbd, "20250227_100240_b", photo(2), [f"0 {POLY}"])
    put(rgbd, "20250227_100700_c", photo(3), [f"0 {POLY}"])
    put(rgbd, "20250227_101000_d", photo(4), [])

    for project, scene_seed in (("p1", 10), ("p2", 10), ("p3", 11)):
        (a4 / project).mkdir(parents=True)
        (a4 / project / "data.yaml").write_text(yaml.safe_dump(
            {"names": ["A4 paper", "Pothole"]}))
        put(a4 / project / "test", "shot", photo(scene_seed, (3000, 2000)),
            [f"0 {POLY}", f"1 {POLY}"])

    crops = tmp / "crops.csv"
    split_a = rgbd_splits(["20250227_100000_a"])["20250227_100000_a"]
    crops.write_text(f"split,photo,x,y,size\n{split_a},rgbd_20250227_100000_a,30,30,20\n")
    counts = build(rgbd, a4, out, crops)

    where = {p.stem: p.parent.name for p in out.glob("images/*/rgbd_*.jpg")}
    check("a PothRGBD pothole outline is kept and a box line dropped",
          labels_of(out, where["rgbd_20250227_100000_a"], "rgbd_20250227_100000_a") == [f"0 {POLY}"])
    check("a PothRGBD photo without an outline is left out", "rgbd_20250227_101000_d" not in where)
    check("photos taken within three minutes of each other share a split",
          where["rgbd_20250227_100000_a"] == where["rgbd_20250227_100240_b"])
    names = [f"202502{d:02d}_{h:02d}{m:02d}00_x" for d in (27, 28) for h in (9, 10, 11) for m in range(0, 60, 4)]
    share = [list(rgbd_splits(names).values()).count(s) / len(names) for s in ("train", "val", "test")]
    check("about 75 % train, 10 % val and 15 % test by spot", np.allclose(share, (0.75, 0.10, 0.15), atol=0.03))
    bare = out / "images" / split_a / "bare_000.jpg"
    check("a bare-road crop is written with an empty label",
          bare.is_file() and cv2.imread(str(bare)).shape[:2] == (20, 20) and labels_of(out, split_a, "bare_000") == [])
    crops.write_text(f"split,photo,x,y,size\n{split_a},rgbd_20250227_100000_a,20,20,20\n")
    try:
        build(rgbd, a4, tmp / "out2", crops)
        touched = False
    except SystemExit:
        touched = True
    check("a crop that touches a labelled hole is refused", touched)
    listed = maker.read_crops(maker.CROPS)
    check("the committed crops are for training and validation only, about a tenth of the set",
          {c["split"] for c in listed} == {"train", "val"} and 80 <= len(listed) <= 110)
    walk = [f"20250227_{h:02d}{m:02d}00_x" for h in (9, 10) for m in range(0, 60, 2)]
    check("an unbroken walk stays in one split", len(set(rgbd_splits(walk).values())) == 1)
    check("the coin set is not a source", "pothole_coin" not in Path(maker.__file__).read_text(encoding="utf-8"))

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
    check("counts reported per split", sum(counts.values()) == 3 + 3 + 1)

    other = tmp / "other"
    other.mkdir()
    (other / "data.yaml").write_text(yaml.safe_dump({"names": {0: "card"}}))
    try:
        build(rgbd, a4, other, crops)
        refused = False
    except SystemExit:
        refused = True
    check("refuses to overwrite a folder that is not a pothole set",
          refused and (other / "data.yaml").exists())

print()
print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
