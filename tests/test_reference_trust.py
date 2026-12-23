"""Verification tests for reference trust, plane-failure gating, and road-plane sheet distance.

Covers:
- A1: a detected reference reaching any of the four photo edges is refused with its kind and mask
  kept, no distance, and a machine-readable code; a whole sheet just inside the margin
  still measures; the page note says the sheet is cut.
- A2: within 1.5 m, an A4 sheet whose road plane failed (missing corners or depth slope
  disagreement) stays unrated with rough areas only and shows the plane-failed note; a camera
  looking almost straight down stays rated.
- A3: when a road plane is agreed, camera_distance_m comes from road_plane.distance_m on the
  reference mask; without a plane, or when the plane-less far refusal runs, the pixel-area
  estimate is kept.

Run: python tests/test_reference_trust.py
"""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline_stubs import CONFIG, IMAGE_SIZE, ROAD_DEPTH, StubDepthEstimator, StubSegmenter, focal_for_distance, scene  # noqa: E402
from gradio_app.page import START, page, page_data  # noqa: E402
from gradio_app.photo import Photo  # noqa: E402
from gradio_app.result_view import to_view  # noqa: E402
from gradio_app.view import View  # noqa: E402
from src.core import road_plane  # noqa: E402
from src.core.calibration import Calibrator  # noqa: E402
from src.pipeline import Pipeline  # noqa: E402

DATA = page_data()
RATE = DATA["rate"]
failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def run_with_ref(ref_mask, depth_map=None, focal=None):
    """Run Pipeline.analyze on a 200x200 road with one pothole and a given reference mask."""
    image, default_depth, detections = scene(1, with_reference=False)
    depth = default_depth if depth_map is None else depth_map
    ys, xs = np.nonzero(ref_mask)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    ref_det = SimpleNamespace(class_id=1, class_name="a4", mask=ref_mask, bbox=bbox)
    ext = SimpleNamespace(detect=lambda img: ref_det)
    pipe = Pipeline(StubSegmenter(detections), StubDepthEstimator(depth), CONFIG, reference_detector=ext)
    if focal is None:
        focal = focal_for_distance(1.0, ref_px=int(ref_mask.sum()))
    result = pipe.analyze(image, focal_length_35mm=focal)
    view_data = dict(
        to_view(result, Photo(image, focal, "road.jpg"), "road.jpg"),
        id="t", img="x.jpg",
    )
    return result, view_data


def make_view(s):
    return View(DATA, s, "asphalt", RATE, [h["n"] for h in s["holes"]], {})


# ── Synthetic tilted / straight-down camera helpers ───────────────────────────
W, H, F = 1280, 960, 800.0
CX, CY = W / 2.0, H / 2.0
FOCAL_35 = F * Calibrator.FULL_FRAME_DIAGONAL_MM / np.hypot(W, H)


def projected_scene(tilt_deg, plane_d, ref_uv=(640, 700), hole_uv=(360, 700),
                    agree_depth=True, irregular_ref=False):
    """Build a synthetic 1280x960 road scene with known camera tilt and distance."""
    tilt = np.radians(tilt_deg)
    normal = np.array([0.0, np.sin(tilt), np.cos(tilt)])

    def on_plane(u, v):
        r = np.array([(u - CX) / F, (v - CY) / F, 1.0])
        return r * plane_d / normal.dot(r)

    def proj(pt):
        return np.array([F * pt[0] / pt[2] + CX, F * pt[1] / pt[2] + CY])

    def rect_mask(uv, w_m, h_m, turn_deg=15.0):
        e1 = np.array([1.0, 0.0, 0.0])
        e2 = np.cross(normal, e1)
        t = np.radians(turn_deg)
        a = np.cos(t) * e1 + np.sin(t) * e2
        b = -np.sin(t) * e1 + np.cos(t) * e2
        c = on_plane(*uv)
        pts = [proj(c + sx * w_m / 2 * a + sy * h_m / 2 * b) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        mask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
        return mask

    specs = Calibrator.get_reference_specs("a4_paper")
    ref_mask = rect_mask(ref_uv, specs["width"] / 100.0, specs["height"] / 100.0, turn_deg=15.0)
    if irregular_ref:
        # L-shaped mask with similar pixel area so reference_corners returns None.
        ys, xs = np.nonzero(ref_mask)
        cy_m, cx_m = int(ys.mean()), int(xs.mean())
        ref_mask[ys.min():cy_m, xs.min():cx_m] = 0
    hole_mask = rect_mask(hole_uv, 0.30, 0.25, turn_deg=5.0)

    vv, uu = np.mgrid[0:H, 0:W].astype(np.float32)
    inv_z = ((normal[0] * (uu - CX) + normal[1] * (vv - CY)) / F + normal[2]) / plane_d
    if agree_depth:
        raw = 3.5 * inv_z + 0.8
    else:
        raw = -3.5 * inv_z + 5.0  # slope points the opposite way

    rgb = np.full((H, W, 3), 120, np.uint8)
    hys, hxs = np.nonzero(hole_mask)
    hbbox = (int(hxs.min()), int(hys.min()), int(hxs.max()) + 1, int(hys.max()) + 1)
    rys, rxs = np.nonzero(ref_mask)
    rbbox = (int(rxs.min()), int(rys.min()), int(rxs.max()) + 1, int(rys.max()) + 1)

    hole_det = SimpleNamespace(class_id=0, mask=hole_mask, bbox=hbbox)
    ref_det = SimpleNamespace(class_id=1, class_name="a4", mask=ref_mask, bbox=rbbox)
    seg = StubSegmenter([hole_det])
    depth = StubDepthEstimator(raw)
    ext = SimpleNamespace(detect=lambda img: ref_det)
    pipe = Pipeline(seg, depth, CONFIG, reference_detector=ext)
    result = pipe.analyze(rgb, focal_length_35mm=FOCAL_35)
    view_data = dict(
        to_view(result, Photo(rgb, FOCAL_35, "road.jpg"), "road.jpg"),
        id="p", img="x.jpg",
    )
    return result, view_data, ref_mask, normal


# ── A1: Cut reference at each of the four edges ───────────────────────────────
edge_boxes = {
    "top": (10, 0, 70, 42),
    "bottom": (10, IMAGE_SIZE - 42, 70, IMAGE_SIZE),
    "left": (0, 10, 60, 52),
    "right": (IMAGE_SIZE - 60, 10, IMAGE_SIZE, 52),
    "near-top (4 px)": (10, 4, 70, 46),
    "near-right (5 px)": (IMAGE_SIZE - 65, 10, IMAGE_SIZE - 5, 52),
}
for label, (x1, y1, x2, y2) in edge_boxes.items():
    m = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.uint8)
    m[y1:y2, x1:x2] = 1
    res, vd = run_with_ref(m)
    check(
        f"cut A4 on {label} edge is refused with kind, mask, no distance and code",
        res is not None
        and res.scaled is False
        and res.potholes == []
        and res.reference_kind == "a4_paper"
        and res.reference_mask is not None and np.array_equal(res.reference_mask, m)
        and res.camera_distance_m is None
        and getattr(res, "unscaled_code", None) == "reference_cut"
        and vd["state"] == "refused"
        and vd["dist"] is None
        and vd["ref"] is not None
        and len(vd["found"]) == 1,
        f"scaled={res.scaled} kind={res.reference_kind} dist={res.camera_distance_m} code={getattr(res, 'unscaled_code', None)}",
    )

# ── A1: Whole sheet close to the edge (just inside the 6 px margin) ───────────
close_boxes = {
    "top (6 px)": (10, 6, 70, 48),
    "bottom (6 px)": (10, IMAGE_SIZE - 48, 70, IMAGE_SIZE - 6),
    "left (6 px)": (6, 10, 66, 52),
    "right (6 px)": (IMAGE_SIZE - 66, 10, IMAGE_SIZE - 6, 52),
}
for label, (x1, y1, x2, y2) in close_boxes.items():
    m = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.uint8)
    m[y1:y2, x1:x2] = 1
    res, vd = run_with_ref(m)
    check(
        f"whole A4 close to {label} edge still measures",
        res is not None and res.scaled is True and len(res.potholes) == 1,
        f"scaled={res and res.scaled} reason={res and res.unscaled_reason!r}",
    )

# ── A1: Page note for a cut sheet ─────────────────────────────────────────────
edge_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.uint8)
edge_mask[0:42, 10:70] = 1
note_html = make_view(run_with_ref(edge_mask)[1]).note()
check(
    "a cut sheet shows the cut-reference note, not missing or too-far",
    "<b>Kertas A4 terpotong tepi foto.</b> Ukurannya tidak bisa dipercaya, jadi foto ini tidak diukur. "
    "Foto ulang dari sekitar 1\u00a0m dengan seluruh kertas masuk foto, lalu pilih Foto lain." in note_html
    and "tidak ditemukan" not in note_html
    and "terlalu jauh" not in note_html,
    note_html,
)

# ── A2: Plane failed at a tilt is not rated (disagreeing depth & missing corners) ──
fail_a4, fail_a4_v, _, _ = projected_scene(tilt_deg=40, plane_d=0.95, agree_depth=False)
fail_a4_note = make_view(fail_a4_v).note()
want_plane_a4 = (
    "<b>Kemiringan jalan tidak terbaca.</b> Luasnya hanya kasar, tanpa kelas dan biaya. "
    "Foto ulang dari sekitar 1\u00a0m, agak miring ke bawah, dengan keempat sudut kertas terlihat jelas."
)
check(
    "tilted A4 whose depth slope disagrees stays unrated with pixels only",
    fail_a4.scaled is True
    and fail_a4.area_source == "pixels"
    and getattr(fail_a4, "straight_down", None) is False
    and fail_a4_v["state"] == "measured"
    and fail_a4_v["rated"] is False
    and "Rp" not in make_view(fail_a4_v).headline()[0],
    f"src={fail_a4.area_source} sd={getattr(fail_a4, 'straight_down', None)} rated={fail_a4_v['rated']}",
)
check(
    "tilted A4 with failed plane shows the plane-failed note, not the distance note",
    want_plane_a4 in fail_a4_note and "Makin jauh" not in fail_a4_note,
    fail_a4_note,
)

nocorn_a4, nocorn_a4_v, _, _ = projected_scene(tilt_deg=40, plane_d=0.95, irregular_ref=True)
check(
    "A4 whose corners are not found within 1.5 m is not rated and shows the plane-failed note",
    nocorn_a4.scaled is True
    and nocorn_a4.area_source == "pixels"
    and getattr(nocorn_a4, "straight_down", None) is False
    and nocorn_a4_v["rated"] is False
    and want_plane_a4 in make_view(nocorn_a4_v).note(),
    f"rated={nocorn_a4_v['rated']} note={make_view(nocorn_a4_v).note()}",
)

# ── A2: Straight down is still rated ──────────────────────────────────────────
down_a4, down_a4_v, _, _ = projected_scene(tilt_deg=3, plane_d=1.0, agree_depth=False)
check(
    "looking almost straight down keeps pixels rated",
    down_a4.scaled is True
    and down_a4.area_source == "pixels"
    and getattr(down_a4, "straight_down", None) is True
    and down_a4_v["rated"] is True
    and "Rp" in make_view(down_a4_v).headline()[0]
    and "Kemiringan jalan tidak terbaca" not in make_view(down_a4_v).note(),
    f"src={down_a4.area_source} sd={getattr(down_a4, 'straight_down', None)} rated={down_a4_v['rated']}",
)

# Keep slope_agrees meaning what its name says (still False for straight down).
down_plane = road_plane.RoadPlane(np.array([0.0, 0.05, 0.9987]), 1.0, F, CX, CY)
check(
    "slope_agrees still returns False when looking almost straight down",
    road_plane.slope_agrees(np.full((H, W), ROAD_DEPTH, np.float32), np.ones((H, W), bool), down_plane) is False,
)

# ── A3: Sheet distance comes from the agreed road plane; old estimate without one ──
# At 55 deg tilt, plane_d=1.00 m, sheet centred at (640, 620):
# plane distance is ~1.40 m (<= 1.5 m), while pixel-area estimate is > 1.5 m because area shrinks by cos(55 deg).
tilted_ok, tilted_ok_v, sheet_m, _ = projected_scene(
    tilt_deg=55, plane_d=1.00, ref_uv=(640, 620), hole_uv=(360, 620), agree_depth=True
)
old_est = Calibrator.camera_distance_m(sheet_m, "a4_paper", (H, W), FOCAL_35)
true_plane = road_plane.plane_from_reference(sheet_m, "a4_paper", (H, W), FOCAL_35)
plane_dist = road_plane.distance_m(true_plane, sheet_m)
check(
    "test fixture actually crosses 1.5 m between old pixel estimate and plane distance",
    old_est > 1.5 and plane_dist is not None and plane_dist < 1.5,
    f"old_est={old_est:.3f} m, plane_dist={plane_dist:.3f} m",
)
check(
    "with an agreed plane, camera_distance_m comes from road_plane.distance_m and keeps the photo rated",
    tilted_ok.scaled is True
    and tilted_ok.area_source == "road_plane"
    and abs(tilted_ok.camera_distance_m - plane_dist) < 0.01
    and tilted_ok_v["rated"] is True
    and abs(tilted_ok_v["dist"] - plane_dist) < 0.01,
    f"got {tilted_ok.camera_distance_m:.3f} m, want {plane_dist:.3f} m, rated={tilted_ok_v['rated']}",
)

# Same tilted sheet, but depth disagrees -> no plane -> "too far and no plane" uses the old estimate (> 1.5 m).
tilted_no, tilted_no_v, _, _ = projected_scene(
    tilt_deg=55, plane_d=1.00, ref_uv=(640, 620), hole_uv=(360, 620), agree_depth=False
)
check(
    "without a plane, the too-far refusal still uses the old pixel-area distance estimate",
    tilted_no.scaled is False
    and abs(tilted_no.camera_distance_m - old_est) < 0.01
    and tilted_no_v["state"] == "refused"
    and "terlalu jauh" in make_view(tilted_no_v).note(),
    f"scaled={tilted_no.scaled} dist={tilted_no.camera_distance_m:.3f} old={old_est:.3f}",
)

# Within 1.5 m with no plane (straight down), camera_distance_m stays the old pixel-area estimate.
down_old = Calibrator.camera_distance_m(down_a4.reference_mask, "a4_paper", (H, W), FOCAL_35)
check(
    "without a plane within 1.5 m, camera_distance_m stays the old pixel-area estimate",
    abs(down_a4.camera_distance_m - down_old) < 1e-6,
    f"got {down_a4.camera_distance_m:.4f}, want {down_old:.4f}",
)

# When a plane is agreed but road_plane.distance_m returns None, the old estimate stays.
saved_distance_m = road_plane.distance_m
try:
    road_plane.distance_m = lambda *a: None
    fallback_res, _, fallback_m, _ = projected_scene(
        tilt_deg=45, plane_d=0.95, agree_depth=True
    )
finally:
    road_plane.distance_m = saved_distance_m
fallback_old = Calibrator.camera_distance_m(fallback_m, "a4_paper", (H, W), FOCAL_35)
check(
    "when road_plane.distance_m returns None on an agreed plane, the old estimate stays",
    fallback_res.scaled is True
    and fallback_res.area_source == "road_plane"
    and abs(fallback_res.camera_distance_m - fallback_old) < 1e-6,
    f"got {fallback_res.camera_distance_m:.4f}, want {fallback_old:.4f}",
)

# End-to-end page rendering for the new states: no exceptions, no broken number-unit spaces.
for label, vd in (("cut-a4", run_with_ref(edge_mask)[1]), ("plane-failed", fail_a4_v)):
    html = page(dict(START, id=vd["id"], used=[h["n"] for h in vd["holes"]]), {vd["id"]: vd}, DATA, lambda rel: rel)
    check(
        f"full page renders cleanly for {label} with no-break spaces on units",
        bool(html) and not re.search(r"\d m[.,< ]", html),
        label,
    )

sys.exit(1 if failures else 0)
