"""Guard: no depth, class or volume ever comes from the photo. A person measures the depth.

Until 2026-12-20 the app read a depth from the depth model against the road around the hole,
with the road's slope still in it. A flat road seen at 20 to 45 degrees read 4.6 to 6.9 cm deep,
and on real A4 photos the reading was almost all slope. With the slope taken out the model was
still further off (median 1.6 cm) than a guess from the hole's width (0.9 cm), so the figure went
and a ruler took its place. These checks keep it from coming back unnoticed:

- a flat road and a 5 cm hole under the same outline, at three tilts, give the same page;
- nothing the pipeline or the page data holds is a depth, a volume, a class or a repair method;
- the page shows a class and a volume only once someone has typed a depth, and works them out
  from that number.

Run: python tests/test_no_photo_depth.py
"""
import dataclasses
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from gradio_app.page import START, apply_action, page, page_data  # noqa: E402
from gradio_app.photo import Photo  # noqa: E402
from gradio_app.result_view import to_view  # noqa: E402
from src.core.calibration import Calibrator  # noqa: E402
from src.pipeline import Pipeline  # noqa: E402

failures = []
DATA = page_data()
W, H, FOCAL, UP = 1280, 960, 26.0, 0.8  # UP: camera above the road, metres
F = FOCAL / Calibrator.FULL_FRAME_DIAGONAL_MM * np.hypot(W, H)


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def photo_of(tilt_deg, deep_cm):
    """The app's page data for a road 0.8 m below a camera tilted `tilt_deg`, with a 40 x 25 cm
    outline on it that is `deep_cm` deep, beside an A4 sheet."""
    t = np.radians(tilt_deg)
    R = np.array([[1, 0, 0], [0, np.cos(t), np.sin(t)], [0, -np.sin(t), np.cos(t)]])

    def patch(cx, cy, w, d):
        corners = [(cx - w / 2, cy - d / 2), (cx + w / 2, cy - d / 2), (cx + w / 2, cy + d / 2), (cx - w / 2, cy + d / 2)]
        p = np.array([R @ [x, y - UP * np.tan(t), UP] for x, y in corners])
        mask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mask, [(p[:, :2] / p[:, 2:] * F + [W / 2, H / 2]).round().astype(np.int32)], 1)
        ys, xs = np.nonzero(mask)
        return mask, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    hole, box = patch(-0.2, 0.0, 0.40, 0.25)
    sheet, sheet_box = patch(0.2, 0.0, 0.21, 0.297)
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    down = (np.stack([(u - W / 2) / F, (v - H / 2) / F, np.ones_like(u)], -1) @ R)[..., 2]
    raw = (3.5 * down / np.where(hole == 1, UP + deep_cm / 100, UP) + 0.8).astype(np.float32)
    rgb = np.full((H, W, 3), 120, np.uint8)
    segmenter = NS(detect=lambda image, visualize=True: dict(detections=[NS(class_id=0, mask=hole, bbox=box)], annotated_image=image))
    depth = NS(predict_raw=lambda image: raw)
    sheets = NS(detect=lambda image: NS(class_id=1, class_name="a4", mask=sheet, bbox=sheet_box))
    result = Pipeline(segmenter, depth, {"volumetric": {}, "repair": {}}, reference_detector=sheets).analyze(
        rgb, focal_length_35mm=FOCAL, surface_type="asphalt")
    return result, dict(to_view(result, Photo(rgb, FOCAL, "road.jpg"), "road.jpg"), id="s", img="x.jpg")


def shown(view, *actions):
    state = apply_action(dict(START), {"type": "sample", "id": "s"}, {"s": view})
    for action in actions:
        state = apply_action(state, action, {"s": view})
    return page(state, {"s": view}, DATA, lambda rel: rel)


CLASS = re.compile(r'class="sev (Rendah|Sedang|Tinggi)"')
for tilt in (20, 35, 45):
    (result, flat), (_, sunk) = photo_of(tilt, 0.0), photo_of(tilt, 5.0)
    check(f"{tilt} degrees: the road plane is used, so this is the app's best case", flat["corners"] and flat["rated"])
    check(f"{tilt} degrees: the outline is measured", abs(flat["holes"][0]["area"] / 1000 - 1) < 0.05, str(flat["holes"][0]["area"]))
    check(f"{tilt} degrees: a flat road and a 5 cm hole give the same page", shown(flat) == shown(sunk))
    html = shown(flat)
    check(f"{tilt} degrees: a flat road gets no class and no volume", not CLASS.search(html) and "liter</dd>" not in html)

words = re.compile(r"depth|volume|severity|method|avg|max_")
held = [f.name for f in dataclasses.fields(result.potholes[0]) if words.search(f.name)]
check("a measured hole holds nothing read from the depth map", not held, str(held))
held = sorted(set(flat["holes"][0]) & {"avg", "max", "vol", "sev", "code", "kg", "status"})
check("neither does its page data", not held, str(held))
samples = json.loads((Path(__file__).parent.parent / "gradio_app" / "samples" / "index.json").read_text(encoding="utf-8"))
held = [(s["id"], k) for s in samples for h in s["holes"] for k in ("avg", "max", "vol", "sev", "code", "kg", "status") if k in h]
check("nor a stored sample", not held, str(held[:3]))

typed = shown(flat, {"type": "depth", "n": 1, "value": "5,0"})
check("a typed depth gives the class of that depth", CLASS.findall(typed)[:1] == ["Sedang"], str(CLASS.findall(typed)))
check("and the same one whatever the depth map says", typed == shown(sunk, {"type": "depth", "n": 1, "value": "5,0"}))
check("a deeper one gives a deeper class", CLASS.findall(shown(flat, {"type": "depth", "n": 1, "value": "2"}))[:1] == ["Rendah"])

sys.exit(1 if failures else 0)
