"""Build the app's sample photos and their page data: gradio_app/samples/.

Five samples run through the real pipeline, so a sample click shows stored data and spends no
GPU call. All come from the test splits, photos no weight was trained on. Every photo is a CC BY 4.0
Roboflow photo; CREDITS.md is written from the same list, and tests/test_samples_guard.py
checks it. Sources are the 1280 px copies in data/processed (shrunk from the originals by
scripts/make_pothole_seg_dataset.py).

Run from the repo root (GPU, about a minute):
    python scripts/build_samples.py
"""
import datetime
import glob
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gradio_app import models, solid  # noqa: E402
from gradio_app.measure import SAMPLE_DIR, lined  # noqa: E402
from gradio_app.photo import Photo, load_photo  # noqa: E402
from gradio_app.result_view import to_view  # noqa: E402

A4_TEST = "data/processed/pothole_outline/images/test/"
SETS = {name: f"https://universe.roboflow.com/{name}"
        for name in ("saras-project/pothole_dataset-t60ki", "saras-project/pothole_annotations-qgrp7")}
NO_POTHOLE_CROP = (680, 280, 1280, 880)  # bare road to the right of the hole in Pothole_99
# id, name on the page, source file pattern, Roboflow set, original file name, crop
SAMPLES = [
    ("a4-near", "Satu lubang", A4_TEST + "a4_pothole_dataset-t60ki_Pothole_99_*.jpg",
     "saras-project/pothole_dataset-t60ki", "Pothole_99.JPG", None),
    # Its second mark is spilt gravel: the visitor unticks it and sees the cost fall.
    ("a4-stray", "Ada tanda keliru", A4_TEST + "a4_pothole_dataset-t60ki_Pothole_83_*.jpg",
     "saras-project/pothole_dataset-t60ki", "Pothole_83.jpg", None),
    # Taken from 2.5 m, past the limit: rough area only. The third mark is a stain.
    ("a4-far", "Dari jarak 2,5\u00a0m", A4_TEST + "a4_pothole_annotations-qgrp7_Pothole_35_*.jpg",
     "saras-project/pothole_annotations-qgrp7", "Pothole_35.JPG", None),
    ("none", "Tidak ada lubang", A4_TEST + "a4_pothole_dataset-t60ki_Pothole_99_*.jpg",
     "saras-project/pothole_dataset-t60ki", "Pothole_99.JPG", NO_POTHOLE_CROP),
    ("too-far", "Terlalu jauh", A4_TEST + "a4_pothole_dataset-t60ki_Pothole_16_*.jpg",
     "saras-project/pothole_dataset-t60ki", "Pothole_16.JPG", None),
]


def main():
    SAMPLE_DIR.mkdir(exist_ok=True)
    today = datetime.date.today().isoformat()
    index, credits = [], []
    for sid, name, pattern, dataset, original, crop in SAMPLES:
        photo = load_photo(glob.glob(pattern)[0])
        changes = "resized to 1280 px"
        if crop:
            x1, y1, x2, y2 = crop
            photo = Photo(photo.rgb[y1:y2, x1:x2].copy(), photo.focal_35mm, photo.name)
            changes = f"resized to 1280 px, cropped to x {x1}-{x2}, y {y1}-{y2}"
        result = models.analyze(photo, "asphalt")
        view = to_view(result, photo, name, max_distance_m=models.max_distance_m())
        owner, project = dataset.split("/")
        files = dict(img=f"{sid}.jpg", thumb=f"{sid}_thumb.jpg", drawn=f"{sid}_garis.jpg" if result else None)
        Image.fromarray(photo.rgb).save(SAMPLE_DIR / files["img"], quality=85)
        thumb = Image.fromarray(photo.rgb)
        thumb.thumbnail((480, 480))
        thumb.save(SAMPLE_DIR / files["thumb"], quality=80)
        if result:
            Image.fromarray(lined(photo.rgb, view)).save(SAMPLE_DIR / files["drawn"], quality=85)
            changes += "; outlines drawn on the _garis copy"
        view.update(files, id=sid, measured=today,
                    source=dict(file=original, owner=owner, project=project, url=SETS[dataset],
                                **({"cropped": True} if crop else {})))
        solids = solid.attach(view, photo, result, SAMPLE_DIR, sid, lambda path: path.name) if result else []
        if solids:
            changes += "; holes laid flat on the road for the _3d copies"
        index.append(view)
        names = ", ".join(f"`{f}`" for f in [*files.values(), *solids] if f)
        credits.append(f"| {names} | {original} | [{dataset}]({SETS[dataset]}) | CC BY 4.0 | {changes} |")
        print(sid, view["state"], "rated" if view["rated"] else "not rated",
              [(h["n"], round(h["area"])) for h in view["holes"]])
    (SAMPLE_DIR / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    (SAMPLE_DIR / "CREDITS.md").write_text(
        "# Sample photos\n\nEvery sample is a photo from a Roboflow Universe data set published under\n"
        "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Written by scripts/build_samples.py.\n\n"
        "| Files | Original | Data set | Licence | Changes |\n|---|---|---|---|---|\n" + "\n".join(credits) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
