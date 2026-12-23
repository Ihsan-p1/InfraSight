"""Verification test: the 3D view's surface is the hole's own, in real centimetres.

The first 3D view drew every hole alike: it stretched each one to the same box and fitted the
depth axis to each. Here a camera looks at a road with known holes, so the right answer is
known, and the checks are the owner's complaints turned round: different holes must give
different surfaces, sizes must be the measured ones, and nothing may be mirrored. A surface's floor
runs from 0 to 1; its depth in cm comes from a person's ruler, in the view.

Run: python tests/test_solid.py
"""
import io
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from PIL import Image  # noqa: E402

from gradio_app import solid  # noqa: E402
from gradio_app.photo import Photo  # noqa: E402
from src.core.calibration import Calibrator  # noqa: E402

failures = []
W, H, FOCAL = 1280, 960, 26.0


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


# ── A camera 1.1 m up, tilted 35 degrees, over a road measured in metres ─────────────────
F = FOCAL / Calibrator.FULL_FRAME_DIAGONAL_MM * np.hypot(W, H)
TILT = np.radians(35)
R = np.array([[1, 0, 0], [0, np.cos(TILT), np.sin(TILT)], [0, -np.sin(TILT), np.cos(TILT)]])  # road axes -> camera


def pixel(x, y):
    """Road point (x right, y towards the viewer), metres from the middle of the photo, to pixels."""
    p = R @ np.array([x, y - 1.1 * np.tan(TILT), 1.1])
    return [p[0] / p[2] * F + W / 2, p[1] / p[2] * F + H / 2]


def polygon(corners):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.array([pixel(*c) for c in corners]).round().astype(np.int32)], 1)
    return m


def box(cx, cy, w, d):
    return [(cx - w / 2, cy - d / 2), (cx + w / 2, cy - d / 2), (cx + w / 2, cy + d / 2), (cx - w / 2, cy + d / 2)]


def scene(holes, source="road_plane"):
    """holes: (cx, cy, width m, depth m, deepest cm)."""
    masks = [polygon(box(cx, cy, w, d)) for cx, cy, w, d, _ in holes]
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    ray = np.stack([(u - W / 2) / F, (v - H / 2) / F, np.ones_like(u)], -1) @ R  # back into road axes
    inverse = ray[..., 2] / 1.1
    for m, hole in zip(masks, holes):
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        inverse -= dist / dist.max() * hole[4] / 100 * 0.6
    rgb = np.full((H, W, 3), 120, np.uint8)
    for m, (cx, cy, w, d, _) in zip(masks, holes):
        rgb[m > 0] = (60, 60, 60)
        rgb[polygon(box(cx - w * 0.3, cy, w * 0.2, d * 0.5)) > 0] = (255, 0, 0)   # red on the left
        rgb[polygon(box(cx, cy + d * 0.35, w * 0.4, d * 0.15)) > 0] = (0, 0, 255)  # blue nearest the viewer
    potholes = [NS(mask=m) for m in masks]
    result = NS(scaled=True, potholes=potholes, reference_kind="a4_paper", reference_mask=polygon(box(0.42, 0.1, 0.21, 0.297)),
                area_source=source, depth_raw=(inverse - inverse.min()) / np.ptp(inverse), pothole_masks=masks)
    return Photo(rgb, FOCAL, "road.jpg"), result


HOLES = [(-0.25, 0.1, 0.40, 0.20, 12.0), (0.1, -0.2, 0.15, 0.15, 4.0)]
photo, result = scene(HOLES)
made = solid.surfaces(photo, result)
check("each hole gets a surface", [s["n"] for s in made] == [1, 2], str([s["n"] for s in made]))
big, small = made

for s, hole in zip(made, HOLES):
    ys, xs = np.nonzero(s["inside"])
    width, depth = (np.ptp(xs) + 1) * s["step"], (np.ptp(ys) + 1) * s["step"]
    check(f"hole {s['n']} is as wide and long as on the road", abs(width - hole[2] * 100) < 1.5 and abs(depth - hole[3] * 100) < 1.5,
          f"{width:.1f} x {depth:.1f} cm, road {hole[2] * 100:.0f} x {hole[3] * 100:.0f}")
    check(f"hole {s['n']}'s deepest point is 1, so the page can give it any depth", abs(s["floor"].max() - 1) < 1e-9, str(s["floor"].max()))
    check(f"the road around hole {s['n']} is flat at zero", np.all(s["floor"][~s["inside"]] == 0))
    check(f"hole {s['n']} slopes down from its edge", np.median(s["floor"][s["inside"]]) > 0.2 and s["floor"].min() >= 0)
    tex = s["texture"].astype(int)
    red = np.argwhere((tex[..., 0] > 180) & (tex[..., 2] < 90))
    blue = np.argwhere((tex[..., 2] > 180) & (tex[..., 0] < 90))
    centre = np.array(tex.shape[:2]) / 2
    check(f"hole {s['n']} is not mirrored", red[:, 1].mean() < centre[1] and blue[:, 0].mean() > centre[0])
    check(f"hole {s['n']}'s photo and surface cover the same road", abs(tex.shape[1] / tex.shape[0] - s["w"] / s["d"]) < 0.03)

check("different holes give different surfaces", big["w"] > 1.5 * small["w"])
check("a surface stays small enough to draw", max(max(s["floor"].shape) for s in made) <= solid.MAX_GRID)

# ── Only where the road plane is known and the hole was measured ─────────────────────────
check("no road plane, no 3D", solid.surfaces(*scene(HOLES, source="pixels")) == [])
check("no pothole, no 3D", solid.surfaces(photo, None) == [])
limit, solid.MAX_EDGE_M = solid.MAX_EDGE_M, 1.0
check("a mark farther off than the limit is left out, not drawn metres wide", solid.surfaces(photo, result) == [])
solid.MAX_EDGE_M = limit
_, odd = scene(HOLES)
odd.depth_raw = np.zeros((H, W))  # the model saw nothing: the outline still gives a bowl
flat = solid.surfaces(photo, odd)
check("a blank depth map still gives a finite surface", len(flat) == 2 and all(np.isfinite(s["floor"]).all() for s in flat))

# ── Saved for the page ──────────────────────────────────────────────────────────────────
out = Path(tempfile.mkdtemp())
view = dict(holes=[dict(n=1), dict(n=2)])
files = solid.save(view, made, out, "abc", lambda p: p.name)
check("each hole's files are written and named on it", len(files) == 4 and all((out / f).is_file() for f in files)
      and view["holes"][0]["solid"]["texture"] in files)
s = view["holes"][0]["solid"]
grid = np.asarray(Image.open(io.BytesIO((out / s["height"]).read_bytes()))).astype(float)
back = (grid[..., 0] * 256 + grid[..., 1]) / 65535
check("the floor survives the file", np.abs(back - big["floor"]).max() < 1e-4, str(np.abs(back - big["floor"]).max()))
check("the numbers on the page are plain ones, and none is a depth", all(type(s[k]) in (int, float) for k in ("w", "d")) and "deep" not in s, str(s))

sys.exit(1 if failures else 0)
