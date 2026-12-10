"""Verification test for the road plane taken from the reference object.

Depth Anything's raw output is s / Z + t with s unknown per photo. On a flat road 1/Z
is affine in the pixel coordinates, with a slope set by the camera's tilt, height and
focal length. The reference's four corners give that slope through solvePnP, and the
model's slope over the same road then gives s. These checks build a synthetic camera
whose answer is known and see that each step recovers it.

Run: python tests/test_road_plane.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core import road_plane

results = []


def check(name, condition, detail=""):
    results.append((name, bool(condition), detail))


# A 1280 x 960 photo at 800 px focal length, tilted 45 degrees from looking straight
# down, 1.2 m from the road plane (y points down, z forward).
W, H, F = 1280, 960, 800.0
CX, CY = W / 2, H / 2
TILT = np.radians(45)
NORMAL = np.array([0.0, np.sin(TILT), np.cos(TILT)])
PLANE_D = 1.2
FOCAL_35 = F * 43.27 / np.hypot(W, H)  # the 35 mm-equivalent of 800 px


def ray(u, v):
    return np.array([(u - CX) / F, (v - CY) / F, 1.0])


def on_plane(u, v):
    r = ray(u, v)
    return r * PLANE_D / NORMAL.dot(r)


def project(point):
    return np.array([F * point[0] / point[2] + CX, F * point[1] / point[2] + CY])


def rectangle_mask(centre_uv, width_m, height_m, turn_deg=0.0):
    """A rectangle lying on the road, centred under pixel centre_uv, turned in the plane."""
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.cross(NORMAL, e1)
    t = np.radians(turn_deg)
    a, b = np.cos(t) * e1 + np.sin(t) * e2, -np.sin(t) * e1 + np.cos(t) * e2
    centre = on_plane(*centre_uv)
    corners = [centre + sx * width_m / 2 * a + sy * height_m / 2 * b
               for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    pixels = np.array([project(c) for c in corners], dtype=np.float32)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [np.round(pixels).astype(np.int32)], 1)
    return mask


# ── Corners ───────────────────────────────────────────────────────────────────
a4_mask = rectangle_mask((640, 700), 0.21, 0.297, turn_deg=20)
corners = road_plane.reference_corners(a4_mask)
check("an A4 sheet seen in perspective gives four corners", corners is not None
      and corners.shape == (4, 2), f"got {None if corners is None else corners.shape}")

coin = np.zeros((H, W), np.uint8)
cv2.ellipse(coin, (640, 700), (30, 18), 0, 0, 360, 1, -1)
check("a coin has no corners", road_plane.reference_corners(coin) is None)

# ── Plane from the reference ──────────────────────────────────────────────────
plane = road_plane.plane_from_reference(a4_mask, "a4_paper", (H, W), FOCAL_35)
check("the plane is found from an A4 sheet", plane is not None)
if plane is not None:
    check("the plane's tilt matches the camera's",
          np.degrees(np.arccos(np.clip(plane.normal.dot(NORMAL), -1, 1))) < 3,
          f"normal {plane.normal}, want {NORMAL}")
    check("the plane's distance matches the camera's",
          abs(plane.distance - PLANE_D) / PLANE_D < 0.05, f"got {plane.distance:.3f} m")
    z_true = on_plane(640, 300)[2]
    check("the distance to a road point higher in the frame comes out right",
          abs(plane.depth_at(640, 300) - z_true) / z_true < 0.05,
          f"got {plane.depth_at(640, 300):.3f} m, want {z_true:.3f}")

card_mask = rectangle_mask((500, 750), 0.085, 0.054, turn_deg=-35)
card_plane = road_plane.plane_from_reference(card_mask, "card", (H, W), FOCAL_35)
check("a turned card also gives the plane",
      card_plane is not None
      and np.degrees(np.arccos(np.clip(card_plane.normal.dot(NORMAL), -1, 1))) < 6,
      f"got {None if card_plane is None else card_plane.normal}")
check("a coin gives no plane",
      road_plane.plane_from_reference(coin, "coin_rp500", (H, W), FOCAL_35) is None)

# ── Depth scale from the road's slope ─────────────────────────────────────────
vv, uu = np.mgrid[0:H, 0:W].astype(np.float32)
inverse_z = ((NORMAL[0] * (uu - CX) + NORMAL[1] * (vv - CY)) / F + NORMAL[2]) / PLANE_D
S_TRUE, T_TRUE = 3.5, 0.8
raw = S_TRUE * inverse_z + T_TRUE
road = np.ones((H, W), bool)
if plane is not None:
    s = road_plane.depth_scale(raw, road, plane)
    check("the model's scale is recovered from the road's slope",
          s is not None and abs(s - S_TRUE) / S_TRUE < 0.05, f"got {s}, want {S_TRUE}")
    flat = np.full((H, W), 0.5, np.float32)
    check("a road with no slope in the model gives no scale",
          road_plane.depth_scale(flat, road, plane) is None)
    check("a slope the wrong way round gives no scale",
          road_plane.depth_scale(-raw, road, plane) is None)

# ── Through the pipeline ──────────────────────────────────────────────────────
from types import SimpleNamespace
from src.pipeline import Pipeline


class Stubs:
    """Segmenter, depth model and reference detector that return a fixed scene."""

    def __init__(self, hole_mask, hole_bbox, ref_mask, raw_map):
        self.hole = SimpleNamespace(class_id=0, mask=hole_mask, bbox=hole_bbox)
        ys, xs = np.nonzero(ref_mask)
        self.ref = SimpleNamespace(class_id=1, class_name="a4", mask=ref_mask,
                                   bbox=(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        self.raw_map = raw_map

    def detect(self, image, visualize=True):
        if visualize:  # the segmenter
            return {"detections": [self.hole], "annotated_image": image}
        return self.ref

    @staticmethod
    def get_largest_detection(detections, class_id):
        return None

    def predict_raw(self, image):
        return self.raw_map

    @staticmethod
    def visualize_depth(depth_map):
        return np.zeros((*depth_map.shape, 3), np.uint8)


class ReferenceStub:
    def __init__(self, stubs):
        self.stubs = stubs

    def detect(self, image):
        return self.stubs.ref


def tilted_measure(ref_centre, hole_box, dip):
    x1, y1, x2, y2 = hole_box
    hole = np.zeros((H, W), np.uint8)
    hole[y1:y2, x1:x2] = 1
    scene = raw.copy()
    scene[hole == 1] -= dip
    stubs = Stubs(hole, hole_box, rectangle_mask(ref_centre, 0.21, 0.297, turn_deg=15), scene)
    config = {"volumetric": {"calibration_constant": 8.46}, "models": {}}
    pipeline = Pipeline(stubs, stubs, None, config, reference_detector=ReferenceStub(stubs))
    return pipeline.analyze(np.zeros((H, W, 3), np.uint8), focal_length_35mm=FOCAL_35)


box = (600, 560, 680, 600)
shallow, deep = tilted_measure((640, 700), box, 0.3), tilted_measure((640, 700), box, 0.6)
z_hole = on_plane(640, 580)[2]
want = 100 * z_hole * PLANE_D * 0.3 / S_TRUE  # perpendicular cm for 0.3 more dip
got = deep.summary.avg_depth_cm - shallow.summary.avg_depth_cm if deep.scaled else None
check("on a tilted road the pipeline scales depth by the road's slope",
      got is not None and abs(got - want) / want < 0.05, f"got {got}, want {want:.3f}")
check("a photo within the calibrated distance keeps high confidence",
      deep.scaled and deep.potholes[0].volumetric.confidence == "High")

# Beside the sheet (x 578-697, y 357-449), not on it: a hole on the reference is dropped.
far_box = (600, 320, 680, 350)
far = tilted_measure((640, 400), far_box, 0.3)
check("a tilted photo from beyond 1.5 m is still measured from the road's slope",
      far.scaled, f"got unscaled: {far.unscaled_reason!r}")
check("but at low confidence, past the distance the method was checked at",
      far.scaled and far.potholes[0].volumetric.confidence == "Low")

# A hand-marked box is upright, not the sheet's outline in perspective, so its corners
# would give a wrong plane. It falls back to the constant, and so to the 1.5 m limit.
hole = np.zeros((H, W), np.uint8)
hole[far_box[1]:far_box[3], far_box[0]:far_box[2]] = 1
stubs = Stubs(hole, far_box, rectangle_mask((640, 400), 0.21, 0.297, turn_deg=15), raw)
by_hand = Pipeline(stubs, stubs, None, {"volumetric": {"calibration_constant": 8.46}},
                   reference_detector=ReferenceStub(stubs)).analyze(
    np.zeros((H, W, 3), np.uint8), reference_bbox=stubs.ref.bbox, reference_kind="a4",
    focal_length_35mm=FOCAL_35)
check("a hand-marked box does not set the road plane",
      not by_hand.scaled, f"got scaled={by_hand.scaled}")

# ── Report ────────────────────────────────────────────────────────────────────
failed = [r for r in results if not r[1]]
for name, ok, detail in results:
    line = f"[{'PASS' if ok else 'FAIL'}] {name}"
    if detail and not ok:
        line += f"  ({detail})"
    print(line)
print()
print(f"{len(results) - len(failed)}/{len(results)} passed")
sys.exit(1 if failed else 0)
