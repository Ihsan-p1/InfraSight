"""Stub models and scenes shared by the pipeline tests.

The stubs let `Pipeline.analyze` run in under a second with no GPU and no weights. A scene
is a 200 x 200 flat road with 1000 px potholes and a 6237 px A4 sheet: 10 px per cm². The
holes dip in the depth map, and no test may see that as a depth.
"""
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

import src.pipeline as pipeline_module  # noqa: E402
from src.pipeline import Pipeline  # noqa: E402

ROAD_DEPTH = 0.8  # inverse depth of flat road: larger means nearer the camera
IMAGE_SIZE = 200


# ── Stubs ─────────────────────────────────────────────────────────────────────
@dataclass
class StubDetection:
    class_id: int
    mask: np.ndarray
    bbox: tuple


class StubSegmenter:
    """Returns whatever potholes the test hands it."""

    def __init__(self, detections):
        self.detections = [d for d in detections if d.class_id == 0]

    def detect(self, image, visualize=True):
        return {
            "detections": self.detections,
            "annotated_image": np.zeros_like(image),
        }

    def annotate(self, image, detections):
        self.annotated_with = list(detections)
        return np.zeros_like(image)


class StubReferenceDetector:
    """Returns the sheet among the test's detections, or None."""

    def __init__(self, detections):
        self.detection = next((d for d in detections if d.class_id == 1), None)

    def detect(self, image):
        return self.detection


class StubDepthEstimator:
    def __init__(self, depth_map):
        self.depth_map = depth_map

    def predict_raw(self, image):
        return self.depth_map


CONFIG = {
    "volumetric": {},
    "repair": {"rate_per_m2_idr": 512000, "rate_source": "test rate"},
}


def scene(n_potholes=1, with_reference=True):
    """A flat road with n potholes and, optionally, an A4 sheet beside them.

    The sheet covers 6237 px against its real 623.7 cm², giving exactly 10 pixels per cm². Each pothole covers 1000 px, so 100 cm², sunk 0.3 below the road
    in the depth map.
    """
    depth = np.full((IMAGE_SIZE, IMAGE_SIZE), ROAD_DEPTH, dtype=np.float32)
    image = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    detections = []

    for index in range(n_potholes):
        top = 20 + index * 45
        mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        mask[top:top + 40, 100:125] = 1  # 40 x 25 = 1000 px
        depth[mask == 1] = ROAD_DEPTH - 0.3
        detections.append(StubDetection(0, mask, (100, top, 125, top + 40)))

    if with_reference:
        ref = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        ref[10:104, 10:76] = 1  # 94 x 66 px, an A4 sheet's sides seen from straight above
        ref[104, 10:43] = 1     # and 33 px more make 6237
        detections.append(StubDetection(1, ref, (10, 10, 76, 105)))

    return image, depth, detections


def focal_for_distance(metres, ref_px=6237, ref_cm2=623.7):
    """The 35 mm-equivalent focal length that puts the reference `metres` from the camera."""
    px_per_cm = (ref_px / ref_cm2) ** 0.5
    return metres * 100 * px_per_cm * 43.27 / (IMAGE_SIZE * 2 ** 0.5)


def stub_pipeline(detections, depth):
    """The pipeline on fixed detections: class 0 are potholes, class 1 is the sheet."""
    return Pipeline(StubSegmenter(detections), StubDepthEstimator(depth), CONFIG, StubReferenceDetector(detections))


def build(n_potholes=1, with_reference=True, focal=focal_for_distance(1.0)):
    image, depth, detections = scene(n_potholes, with_reference)
    return stub_pipeline(detections, depth).analyze(image, focal_length_35mm=focal)


def StubPlane(distance: float = 1.0, focal_px: float = 100.0):
    """The road seen from straight above: no perspective, so areas stay pixel counts."""
    return pipeline_module.road_plane.RoadPlane(
        np.array([0.0, 0.0, 1.0]), distance, focal_px, IMAGE_SIZE / 2, IMAGE_SIZE / 2
    )


@contextmanager
def road_plane_stubbed():
    """Make every photo get a road plane, the branch a real A4 sheet reaches."""
    rp = pipeline_module.road_plane
    cal = pipeline_module.Calibrator
    saved = (rp.plane_from_reference, rp.road_region, rp.slope_agrees)

    def _plane(mask, ref_type, shape, focal_35mm):
        h, w = shape
        focal_px = focal_35mm / cal.FULL_FRAME_DIAGONAL_MM * float(np.hypot(w, h))
        dist = cal.camera_distance_m(mask, ref_type, shape, focal_35mm)
        return StubPlane(distance=dist, focal_px=focal_px)

    rp.plane_from_reference, rp.road_region, rp.slope_agrees = (
        _plane, lambda *a: None, lambda *a: True)
    try:
        yield
    finally:
        rp.plane_from_reference, rp.road_region, rp.slope_agrees = saved
