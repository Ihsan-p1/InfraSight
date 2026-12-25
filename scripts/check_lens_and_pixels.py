"""Two checks on the potholes measured in the A4 test photos.

1. Does the road plane beat counting pixels on real photos, as it does on simulated ones?
2. How much do the areas change when the assumed 26 mm lens is wrong?

Selection, matching and the hand-drawn areas are those of `evaluate_area.py`. Nothing is written.
The hand-drawn outline goes through the same road plane as the app's, so this cannot say which
method is closer to the real size. Only a tape measure can.

Run from the repo root (GPU, about a minute; needs the weights and the test photos):
    python scripts/check_lens_and_pixels.py
"""
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_area as ev  # noqa: E402
from gradio_app import models  # noqa: E402
from gradio_app.photo import load_photo  # noqa: E402
from src.core import road_plane as rp  # noqa: E402

LENSES_MM = (20, 35, 50)
ASSUMED_MM = 26


def by_pixels(hole: np.ndarray, sheet: np.ndarray) -> float:
    return float(hole.sum()) / float(sheet.sum()) * ev.A4_AREA_CM2


def by_plane(hole: np.ndarray, sheet: np.ndarray, focal_mm: float) -> float:
    plane = rp.plane_from_reference(sheet, "a4_paper", hole.shape, focal_mm)
    return rp.area_cm2(plane, hole, sheet, ev.A4_AREA_CM2)


def summary(name: str, errors: list[float]) -> str:
    e = np.array(errors) * 100
    return f"{name}: median {np.median(e):.1f}%, 9 in 10 under {np.percentile(e, 90):.0f}%, over {len(e)} potholes"


def main() -> None:
    logging.disable(logging.CRITICAL)
    holes_dir, sheet_dir = ROOT / "data/processed/pothole_outline", ROOT / "data/processed/reference_seg"
    files = sorted((holes_dir / "images/test").glob("a4_*.jpg"))
    if not files:
        sys.exit(f"No held-out A4 photos found under {holes_dir / 'images/test'}")

    app, pixels, lens = [], [], {mm: [] for mm in LENSES_MM}
    for path in (group[0] for group in ev.cluster_photos(files)):
        photo = load_photo(str(path))
        h, w = photo.rgb.shape[:2]
        result = models.analyze(photo, "asphalt")
        sheets = ev.polygon_masks(sheet_dir / "labels/test" / f"{path.stem}.txt", ev.SHEET_CLASS, h, w)
        if result is None or not result.scaled or not sheets:
            continue
        labels = ev.polygon_masks(holes_dir / "labels/test" / f"{path.stem}.txt", 0, h, w)
        marks = [m.astype(np.uint8) for m in result.pothole_masks]
        for i, j in ev.match_greedy(labels, marks).items():
            hand = by_plane(labels[i], sheets[0], ASSUMED_MM)
            app.append(abs(result.potholes[j].area_cm2 / hand - 1))
            pixels.append(abs(by_pixels(marks[j], result.reference_mask) / hand - 1))
            for mm in LENSES_MM:
                lens[mm].append(abs(by_plane(labels[i], sheets[0], mm) / hand - 1))

    print(summary("The app's area against the hand-drawn outline", app))
    print(summary("The same marks, counting pixels", pixels))
    for mm in LENSES_MM:
        print(summary(f"The hand-drawn outline, {mm} mm instead of {ASSUMED_MM} mm", lens[mm]))


if __name__ == "__main__":
    main()
