"""Verification test for the analysis pipeline.

Exercises `Pipeline.analyze` through its own interface with stub models, so it runs in
under a second with no GPU, no weights, and no Streamlit. The stubs are what make the
dependency injection worth having: if these ever need a real model, the pipeline has
grown a dependency it should not have.

Run: python tests/test_pipeline.py
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import Pipeline, AnalysisResult

ROAD_DEPTH = 0.8  # inverse depth of flat road: larger means nearer the camera
IMAGE_SIZE = 200

results = []


def check(name, condition, detail=""):
    results.append((name, bool(condition), detail))


# ── Stubs ─────────────────────────────────────────────────────────────────────
@dataclass
class StubDetection:
    class_id: int
    mask: np.ndarray
    bbox: tuple


class StubSegmenter:
    """Returns whatever detections the test hands it."""

    def __init__(self, detections):
        self.detections = detections

    def detect(self, image, visualize=True):
        return {
            "detections": self.detections,
            "annotated_image": np.zeros_like(image),
        }

    def annotate(self, image, detections):
        self.annotated_with = list(detections)
        return np.zeros_like(image)

    @staticmethod
    def get_largest_detection(detections, class_id):
        matching = [d for d in detections if d.class_id == class_id]
        if not matching:
            return None
        return max(matching, key=lambda d: np.sum(d.mask))


class StubDepthEstimator:
    def __init__(self, depth_map):
        self.depth_map = depth_map

    def predict_raw(self, image):
        return self.depth_map

    @staticmethod
    def visualize_depth(depth_map):
        return np.zeros((*depth_map.shape, 3), dtype=np.uint8)


class StubMaterialClassifier:
    def __init__(self, class_name, confidence):
        self.prediction = {"class": class_name, "confidence": confidence}

    def predict(self, crop):
        return self.prediction


CONFIG = {
    "volumetric": {"calibration_constant": 10.0},
    "models": {"material": {"confidence_threshold": 0.6}},
}


def scene(n_potholes=1, with_reference=True):
    """A flat road with n potholes and, optionally, a card beside them.

    The reference covers 459 px against the card's real 45.9 cm², giving exactly 10
    pixels per cm². Each pothole covers 1000 px, so 100 cm², sunk 0.3 below the road,
    which the calibration constant of 10.0 turns into 3 cm and 300 cm³.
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
        ref[10:27, 10:37] = 1  # 17 x 27 = 459 px, aspect ratio 1.59 so it reads as a card
        detections.append(StubDetection(1, ref, (10, 10, 37, 27)))

    return image, depth, detections


def focal_for_distance(metres, ref_px=459, ref_cm2=45.9):
    """The 35 mm-equivalent focal length that puts the reference `metres` from the camera.

    Depth scales with the camera distance squared, so the tests pin the distance at 1 m
    by default and the 0.3 dip still reads as 3 cm.
    """
    px_per_cm = (ref_px / ref_cm2) ** 0.5
    return metres * 100 * px_per_cm * 43.27 / (IMAGE_SIZE * 2 ** 0.5)


def build(n_potholes=1, with_reference=True, material=None, focal=focal_for_distance(1.0)):
    image, depth, detections = scene(n_potholes, with_reference)
    pipeline = Pipeline(
        StubSegmenter(detections), StubDepthEstimator(depth), material, CONFIG
    )
    return pipeline.analyze(image, focal_length_35mm=focal)


# ── No pothole ────────────────────────────────────────────────────────────────
empty = Pipeline(
    StubSegmenter([]),
    StubDepthEstimator(np.full((IMAGE_SIZE, IMAGE_SIZE), ROAD_DEPTH, dtype=np.float32)),
    None,
    CONFIG,
).analyze(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8))

check("no pothole in the photo returns None", empty is None, f"got {type(empty)}")

# ── No reference object ───────────────────────────────────────────────────────
# The bug this guards: the pipeline used to fall back to the pothole's own mask as the
# reference, which made every unscaled photo report exactly 45.9 cm².
unscaled = build(n_potholes=2, with_reference=False)

check("a photo without a reference object is marked unscaled",
      unscaled is not None and not unscaled.scaled)
check("an unscaled result carries no measurements", unscaled.potholes == [])
check("an unscaled result carries no summary", unscaled.summary is None)
check("an unscaled result still counts the potholes it found",
      unscaled.pothole_count == 2, f"got {unscaled.pothole_count}")
check("an unscaled result still carries the images to show",
      unscaled.annotated is not None and unscaled.depth_viz is not None)

# A reference detected but too small to cover a pixel has no area to calibrate against.
# Dividing by it used to raise out of analyze and drop the whole photo.
image, depth, detections = scene(1, with_reference=False)
detections.append(
    StubDetection(1, np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8), (10, 10, 12, 12))
)
try:
    empty_reference = Pipeline(
        StubSegmenter(detections), StubDepthEstimator(depth), None, CONFIG
    ).analyze(image)
    check("an empty reference mask is treated as no reference, not an error",
          empty_reference is not None and not empty_reference.scaled)
except Exception as exc:
    check("an empty reference mask is treated as no reference, not an error",
          False, f"raised {type(exc).__name__}: {exc}")

# ── One pothole, measured ─────────────────────────────────────────────────────
single = build(n_potholes=1)

check("a measured result is marked scaled", single.scaled)
check("one pothole in, one measurement out", len(single.potholes) == 1)
check("area is 100 cm²", abs(single.summary.area_cm2 - 100.0) < 0.01,
      f"got {single.summary.area_cm2:.4f}")
check("depth is 3 cm", abs(single.summary.avg_depth_cm - 3.0) < 0.01,
      f"got {single.summary.avg_depth_cm:.4f}")
check("volume is 300 cm³", abs(single.summary.volume_cm3 - 300.0) < 0.1,
      f"got {single.summary.volume_cm3:.4f}")
check("a single pothole names its own repair method",
      single.summary.repair_method != "Multiple",
      f"got {single.summary.repair_method}")
check("cost is above zero", single.summary.repair_cost_idr > 0)
check("the mask travels with the measurement so the 3D view can use it",
      single.potholes[0].mask.shape == (IMAGE_SIZE, IMAGE_SIZE))

# ── Several potholes ──────────────────────────────────────────────────────────
several = build(n_potholes=3)

check("three potholes in, three measurements out", len(several.potholes) == 3)
check("area sums across potholes",
      abs(several.summary.area_cm2 - 300.0) < 0.1, f"got {several.summary.area_cm2:.4f}")
check("volume sums across potholes",
      abs(several.summary.volume_cm3 - 900.0) < 0.5,
      f"got {several.summary.volume_cm3:.4f}")
check("depth averages rather than sums",
      abs(several.summary.avg_depth_cm - 3.0) < 0.01,
      f"got {several.summary.avg_depth_cm:.4f}, summing would give 9")
check("cost sums across potholes",
      several.summary.repair_cost_idr > single.summary.repair_cost_idr)
check("several potholes report Multiple as the method",
      several.summary.repair_method == "Multiple",
      f"got {several.summary.repair_method}")
check("the summary severity is one of the four levels",
      several.summary.severity_level in ("LOW", "MEDIUM", "HIGH", "CRITICAL"),
      f"got {several.summary.severity_level}")

# ── Material classifier ───────────────────────────────────────────────────────
# Losing the classifier must degrade the result, not block it. An unweighted network
# would answer confidently and at random, so a missing one is passed as None instead.
without_material = build(material=None)
check("a missing material classifier falls back to asphalt",
      without_material.potholes[0].surface_type == "asphalt")
check("a missing material classifier reports zero confidence",
      without_material.potholes[0].surface_confidence == 0.0)

confident = build(material=StubMaterialClassifier("concrete", 0.91))
check("a confident material prediction is used",
      confident.potholes[0].surface_type == "concrete",
      f"got {confident.potholes[0].surface_type}")
check("a confident prediction keeps its confidence",
      abs(confident.potholes[0].surface_confidence - 0.91) < 1e-6)

unsure = build(material=StubMaterialClassifier("concrete", 0.40))
check("a prediction below the threshold falls back to asphalt",
      unsure.potholes[0].surface_type == "asphalt",
      f"got {unsure.potholes[0].surface_type}")
check("a rejected prediction still reports what it scored",
      abs(unsure.potholes[0].surface_confidence - 0.40) < 1e-6)

# ── Reference from a separate detector ────────────────────────────────────────
# No pothole weight on disk was ever trained on a card, so the card comes from a second,
# zero-shot detector. It is only consulted when the pothole model found no reference.
class StubReferenceDetector:
    def __init__(self, detection):
        self.detection = detection
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        return self.detection


def card(bbox=(10, 10, 37, 27)):
    x1, y1, x2, y2 = bbox
    mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 1
    return StubDetection(1, mask, bbox)


def build_with(detections_reference, external=None, manual=None):
    image, depth, detections = scene(1, with_reference=detections_reference)
    pipeline = Pipeline(StubSegmenter(detections), StubDepthEstimator(depth), None, CONFIG,
                        reference_detector=external)
    return pipeline.analyze(image, reference_bbox=manual)


external = StubReferenceDetector(card())
from_external = build_with(False, external=external)
check("a card found by the reference detector scales the photo", from_external.scaled)
check("the reference detector's card gives the same 100 cm² as a built-in one",
      from_external.scaled and abs(from_external.summary.area_cm2 - 100.0) < 0.01,
      f"got {from_external.summary.area_cm2 if from_external.summary else None}")

external = StubReferenceDetector(card((0, 0, 80, 60)))
build_with(True, external=external)
check("the reference detector is skipped when the pothole model already found a card",
      external.calls == 0, f"called {external.calls} times")

nothing = build_with(False, external=StubReferenceDetector(None))
check("no card from either detector leaves the photo unscaled", not nothing.scaled)

# A card turned 45° has a near-square box, which the aspect-ratio rule reads as a coin
# and scales by the coin's 5.73 cm² instead of 45.9. A card detector already knows.
@dataclass
class NamedDetection(StubDetection):
    class_name: str = "card"


turned = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
corners = cv2.boxPoints(((40, 40), (27, 17), 45)).astype(np.int32)
cv2.fillPoly(turned, [corners], 1)
x, y, w, h = cv2.boundingRect(corners)
rotated = build_with(False, external=StubReferenceDetector(
    NamedDetection(1, turned, (x, y, x + w, y + h))))
expected = 1000 / (turned.sum() / 45.9)
check("a turned card from the card detector is scaled as a card, not a coin",
      rotated.scaled and abs(rotated.summary.area_cm2 - expected) < 0.01,
      f"got {rotated.summary.area_cm2 if rotated.summary else None}, want {expected:.2f}")

# The other way round: a coin seen at a slant is an ellipse whose box is 1.4 wide to 1
# tall, which the aspect-ratio rule reads as a card and scales by 45.9 cm², 8x the coin.
ellipse = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
cv2.ellipse(ellipse, (60, 60), (14, 10), 0, 0, 360, 1, -1)
x, y, w, h = cv2.boundingRect(ellipse)
slanted_coin = build_with(False, external=StubReferenceDetector(
    NamedDetection(1, ellipse, (x, y, x + w, y + h), class_name="coin")))
expected = 1000 / (ellipse.sum() / 5.73)
check("a slanted coin from the reference detector is scaled as a coin, not a card",
      slanted_coin.scaled and abs(slanted_coin.summary.area_cm2 - expected) < 0.01,
      f"got {slanted_coin.summary.area_cm2 if slanted_coin.summary else None}, "
      f"want {expected:.2f}")

# An A4 sheet is the third reference: its 623.7 cm² scales the photo.
sheet = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
sheet[10:52, 10:70] = 1
a4 = build_with(False, external=StubReferenceDetector(
    NamedDetection(1, sheet, (10, 10, 70, 52), class_name="a4")))
expected = 1000 / (sheet.sum() / 623.7)
check("an A4 sheet from the reference detector scales the photo by its own area",
      a4.scaled and abs(a4.summary.area_cm2 - expected) < 0.01,
      f"got {a4.summary.area_cm2 if a4.summary else None}, want {expected:.2f}")

# ── Reference marked by hand ──────────────────────────────────────────────────
manual = build_with(False, manual=(10, 10, 37, 27))
check("a card box marked by hand scales the photo", manual.scaled)
check("a hand-marked box measures like a detected one",
      manual.scaled and abs(manual.summary.area_cm2 - 100.0) < 0.01,
      f"got {manual.summary.area_cm2 if manual.summary else None}")

# The user marks the box because the detector got it wrong, so the box must win.
override = build_with(True, external=StubReferenceDetector(card((0, 0, 80, 60))),
                      manual=(10, 10, 37, 27))
check("a hand-marked box overrides any detected card",
      override.scaled and abs(override.summary.area_cm2 - 100.0) < 0.01,
      f"got {override.summary.area_cm2 if override.summary else None}")

# A hand-marked box says which reference it is. An A4 sheet's box is 1.41 wide to 1
# tall, which the aspect-ratio rule reads as a card: 45.9 cm² instead of 623.7, 14x off.
image, depth, detections = scene(1, with_reference=False)
hand_a4 = Pipeline(StubSegmenter(detections), StubDepthEstimator(depth), None, CONFIG
                   ).analyze(image, reference_bbox=(10, 10, 70, 52), reference_kind="a4")
expected = 1000 / (60 * 42 / 623.7)
check("a hand-marked A4 sheet scales by the sheet, not as a card",
      hand_a4.scaled and abs(hand_a4.summary.area_cm2 - expected) < 0.01,
      f"got {hand_a4.summary.area_cm2 if hand_a4.summary else None}, want {expected:.2f}")
hand_coin = Pipeline(StubSegmenter(detections), StubDepthEstimator(depth), None, CONFIG
                     ).analyze(image, reference_bbox=(10, 10, 24, 20), reference_kind="coin")
expected = 1000 / (14 * 10 / 5.73)
check("a hand-marked coin scales as a coin even when its box is not square",
      hand_coin.scaled and abs(hand_coin.summary.area_cm2 - expected) < 0.01,
      f"got {hand_coin.summary.area_cm2 if hand_coin.summary else None}, want {expected:.2f}")

flat = build_with(False, manual=(50, 50, 50, 60))
check("a hand-marked box with no area leaves the photo unscaled", not flat.scaled)

outside = build_with(False, manual=(500, 500, 600, 600))
check("a hand-marked box outside the photo leaves it unscaled", not outside.scaled)

# ── Camera distance ───────────────────────────────────────────────────────────
# Depth Anything's output has no unit and its scale changes from photo to photo. On
# PothRGBD's 1082 holes one constant gave Spearman 0.21; scaling the difference by the
# camera distance squared gave 0.83. The distance comes from the reference's pixel size
# and the focal length in the photo's EXIF.
far_photo = build(focal=focal_for_distance(1.4))
check("a hole 1.4 times as far reads 1.96 times the depth for the same dip",
      abs(far_photo.summary.avg_depth_cm - 5.88) < 0.01,
      f"got {far_photo.summary.avg_depth_cm:.4f}, want 5.88")
check("a photo with a known focal length keeps the card's high confidence",
      far_photo.potholes[0].volumetric.confidence == "High")
check("the focal length travels with the result so a re-measure can reuse it",
      abs(far_photo.focal_length_35mm - focal_for_distance(1.4)) < 1e-9)

# The constant was fitted on photos taken from 0.5 to 1.5 m. Real A4 photos taken from a
# median 2.6 m read a median 29 cm deep, because the model's scale changes with the
# scene. Past the fitted range the photo is left unmeasured instead.
too_far = build(focal=focal_for_distance(2.0))
check("a photo taken from beyond the calibrated distance is not measured",
      too_far.scaled is False and too_far.potholes == [] and too_far.summary is None)
check("an unmeasured far photo says why",
      "2.0 m" in too_far.unscaled_reason, f"got {too_far.unscaled_reason!r}")
check("a photo with no reference says that is why",
      "reference" in unscaled.unscaled_reason.lower(), f"got {unscaled.unscaled_reason!r}")

no_exif = build(focal=None)
check("a photo with no focal length in its EXIF still gets measured",
      no_exif.scaled and no_exif.summary.avg_depth_cm > 0)
check("a photo with no focal length reports low confidence",
      no_exif.potholes[0].volumetric.confidence == "Low",
      f"got {no_exif.potholes[0].volumetric.confidence}")

# ── A pothole lying on the reference ──────────────────────────────────────────
# The detector reads a coin as a pothole in 34% of coin photos and the A4 sheet in 7%
# of A4 photos (handoff §12.5). Measuring the reference as a hole is wrong twice over.
image, depth, detections = scene(n_potholes=1)
on_card = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
on_card[12:25, 12:35] = 1
seg = StubSegmenter([StubDetection(0, on_card, (12, 12, 35, 25))] + detections)
kept = Pipeline(seg, StubDepthEstimator(depth), None, CONFIG).analyze(
    image, focal_length_35mm=focal_for_distance(1.0))
check("a pothole lying on the reference is dropped before measuring",
      kept is not None and kept.pothole_count == 1 and len(kept.potholes) == 1,
      f"got {None if kept is None else kept.pothole_count}")
check("the annotated photo is redrawn without it",
      [d.bbox for d in getattr(seg, "annotated_with", [])][:1] == [(100, 20, 125, 60)])
only_card = StubSegmenter([StubDetection(0, on_card, (12, 12, 35, 25))] + detections[1:])
check("a photo whose only pothole is the reference has no pothole",
      Pipeline(only_card, StubDepthEstimator(depth), None, CONFIG).analyze(image) is None)

# ── Caller metadata ───────────────────────────────────────────────────────────
check("metadata the caller fills in later starts empty",
      single.image_name == "unknown"
      and single.annotated_path is None
      and single.latitude is None
      and single.db_id is None)
check("the result is the documented type", isinstance(single, AnalysisResult))

# ── Report ────────────────────────────────────────────────────────────────────
failed = [r for r in results if not r[1]]

for name, ok, detail in results:
    tag = "PASS" if ok else "FAIL"
    line = f"[{tag}] {name}"
    if detail and not ok:
        line += f"  ({detail})"
    print(line)

print()
print(f"{len(results) - len(failed)}/{len(results)} passed")
sys.exit(1 if failed else 0)
