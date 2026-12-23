"""Verification test for the road plane taken from the reference object.

The reference's four corners give the road's tilt and distance through solvePnP, areas are laid on
that road, and the depth model's slope over it is the second opinion. These checks build a
synthetic camera whose answer is known and see that each step recovers it.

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
check("a round mark has no corners", road_plane.reference_corners(coin) is None)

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

check("a round mark gives no plane", road_plane.plane_from_reference(coin, "a4_paper", (H, W), FOCAL_35) is None)

# ── The depth model's slope as a second opinion ───────────────────────────────
vv, uu = np.mgrid[0:H, 0:W].astype(np.float32)
inverse_z = ((NORMAL[0] * (uu - CX) + NORMAL[1] * (vv - CY)) / F + NORMAL[2]) / PLANE_D
raw = 3.5 * inverse_z + 0.8  # the model's scale and shift are its own, different in every photo
road = np.ones((H, W), bool)
if plane is not None:
    flat = np.full((H, W), 0.5, np.float32)
    check("a model that sees the same slope agrees", road_plane.slope_agrees(raw, road, plane))
    check("one that sees no slope does not", not road_plane.slope_agrees(flat, road, plane))
    check("nor one that sees it the wrong way round", not road_plane.slope_agrees(-raw, road, plane))
    down = road_plane.RoadPlane(np.array([0.0, 0.1, 0.995]), 1.2, F, CX, CY)
    check("looking almost straight down, the slope says nothing", not road_plane.slope_agrees(raw, road, down))

# ── Area and patch on the road ────────────────────────────────────────────────
# Counting pixels against the sheet's holds only where both are equally far away: a 900 cm²
# hole read 594 cm² behind the sheet and 1363 in front of it (found 2026-12-20).
for where, uv in (("behind the sheet", (640, 330)), ("beside it", (900, 700)), ("in front of it", (250, 800))):
    hole = rectangle_mask(uv, 0.36, 0.25, turn_deg=10)
    got = road_plane.area_cm2(plane, hole, a4_mask, 623.7)
    check(f"a 900 cm² hole {where} measures 900 cm²", got is not None and abs(got / 900 - 1) < 0.06, f"got {got}")
    sides = road_plane.rectangle_cm(plane, hole, a4_mask, 623.7)
    check(f"and its patch is 36 x 25 cm {where}", sides is not None and abs(sides[0] - 36) < 1.5 and abs(sides[1] - 25) < 1.5, f"got {sides}")
# When solvePnP's distance disagrees with the reference's real area, both area_cm2 and
# rectangle_cm scale by the sheet's true area rather than the plane's raw distance.
shifted = road_plane.RoadPlane(plane.normal, plane.distance * 1.5, plane.focal_px, plane.cx, plane.cy)
sample_hole = rectangle_mask((900, 700), 0.36, 0.25, turn_deg=10)
sides_base = road_plane.rectangle_cm(plane, sample_hole, a4_mask, 623.7)
sides_shifted = road_plane.rectangle_cm(shifted, sample_hole, a4_mask, 623.7)
check("the patch gets the same reference-area scale correction as the area",
      sides_base is not None and sides_shifted is not None
      and abs(sides_shifted[0] - sides_base[0]) < 1e-4 and abs(sides_shifted[1] - sides_base[1]) < 1e-4,
      f"base {sides_base}, shifted {sides_shifted}")
check("the sheet itself measures what it is", abs(road_plane.area_cm2(plane, a4_mask, a4_mask, 623.7) - 623.7) < 1e-6)
sky = np.zeros((H, W), np.uint8)
sky[:40, 600:700] = 1
level = road_plane.RoadPlane(np.array([0.0, np.sin(np.radians(75)), np.cos(np.radians(75))]), 1.2, F, CX, CY)
check("a mark above the horizon has no area on the road", road_plane.area_cm2(level, sky, a4_mask, 623.7) is None
      and road_plane.rectangle_cm(level, sky, a4_mask, 623.7) is None)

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

    def predict_raw(self, image):
        return self.raw_map


class ReferenceStub:
    def __init__(self, stubs):
        self.stubs = stubs

    def detect(self, image):
        return self.stubs.ref


def tilted_measure(ref_centre, hole_box):
    x1, y1, x2, y2 = hole_box
    hole = np.zeros((H, W), np.uint8)
    hole[y1:y2, x1:x2] = 1
    stubs = Stubs(hole, hole_box, rectangle_mask(ref_centre, 0.21, 0.297, turn_deg=15), raw)
    config = {"volumetric": {}, "models": {}}
    pipeline = Pipeline(stubs, stubs, config, reference_detector=ReferenceStub(stubs))
    return pipeline.analyze(np.zeros((H, W, 3), np.uint8), focal_length_35mm=FOCAL_35)


box = (600, 560, 680, 600)
near = tilted_measure((640, 700), box)
check("on a tilted road the plane is used", near.area_source == "road_plane")
v, u = np.nonzero(np.ones((box[3] - box[1], box[2] - box[0])))
along = NORMAL[1] * (v + box[1] - CY) / F + NORMAL[2]
true_area = float(np.sum((PLANE_D * 100 / F) ** 2 / along ** 3))  # the road under the hole's pixels
hole_now = near.potholes[0]
check("the pipeline measures the hole's area on the road, not against the sheet's pixels",
      abs(hole_now.area_cm2 / true_area - 1) < 0.05, f"got {hole_now.area_cm2:.0f}, want {true_area:.0f}")
check("the patch follows from it", true_area / 1e4 < hole_now.repair.patch_area_m2 < 1.2 * true_area / 1e4,
      f"{hole_now.repair.patch_area_m2} m², hole {true_area:.0f} cm²")

# Beside the sheet (x 578-697, y 357-449), not on it: a hole on the reference is dropped.
far_box = (600, 320, 680, 350)
far = tilted_measure((640, 400), far_box)
check("a tilted photo from beyond 1.5 m is still measured on the road plane",
      far.scaled, f"got unscaled: {far.unscaled_reason!r}")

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
