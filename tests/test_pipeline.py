"""Verification test for the analysis pipeline.

Exercises `Pipeline.analyze` through its own interface with stub models, so it runs in
under a second with no GPU, no weights, and no interface. The stubs are what make the
dependency injection worth having: if these ever need a real model, the pipeline has
grown a dependency it should not have.

Run: python tests/test_pipeline.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.calibration import Calibrator
from src.pipeline import Pipeline, AnalysisResult
from pipeline_stubs import (CONFIG, IMAGE_SIZE, ROAD_DEPTH, StubDepthEstimator,  # noqa: E402
                            StubDetection, StubReferenceDetector, StubSegmenter, build,
                            focal_for_distance, road_plane_stubbed, scene, stub_pipeline)


results = []


def check(name, condition, detail=""):
    results.append((name, bool(condition), detail))


def area(result):
    return sum(p.area_cm2 for p in result.potholes)


def cost(result):
    return sum(p.repair.total_cost_idr or 0 for p in result.potholes)


# ── No pothole ────────────────────────────────────────────────────────────────
empty = stub_pipeline([], np.full((IMAGE_SIZE, IMAGE_SIZE), ROAD_DEPTH, dtype=np.float32)).analyze(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8))

check("no pothole in the photo returns None", empty is None, f"got {type(empty)}")

# ── No reference object ───────────────────────────────────────────────────────
# The bug this guards: the pipeline used to fall back to the pothole's own mask as the
# reference, which made every unscaled photo report the same area.
unscaled = build(n_potholes=2, with_reference=False)

check("a photo without a reference object is marked unscaled",
      unscaled is not None and not unscaled.scaled)
check("an unscaled result carries no measurements", unscaled.potholes == [])
check("an unscaled result still counts the potholes it found",
      unscaled.pothole_count == 2, f"got {unscaled.pothole_count}")
check("an unscaled result still carries the image to show",
      unscaled.annotated is not None)

# A reference detected but too small to cover a pixel has no area to calibrate against.
# Dividing by it used to raise out of analyze and drop the whole photo.
image, depth, detections = scene(1, with_reference=False)
detections.append(
    StubDetection(1, np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8), (10, 10, 12, 12))
)
try:
    empty_reference = stub_pipeline(detections, depth).analyze(image)
    check("an empty reference mask is treated as no reference, not an error",
          empty_reference is not None and not empty_reference.scaled)
except Exception as exc:
    check("an empty reference mask is treated as no reference, not an error",
          False, f"raised {type(exc).__name__}: {exc}")

# ── One pothole, measured ─────────────────────────────────────────────────────
single = build(n_potholes=1)

check("a measured result is marked scaled", single.scaled)
check("one pothole in, one measurement out", len(single.potholes) == 1)
check("area is 100 cm²", abs(area(single) - 100.0) < 0.01, f"got {area(single):.4f}")
# Its 40 x 25 px rectangle at 10 px per cm² is 0.01 m², which at Rp 512.000/m² is Rp 5.120.
check("cost is the patch rectangle times the configured rate", cost(single) == 5120, f"got {cost(single)}")
check("the mask travels with the measurement so the 3D view can use it",
      single.potholes[0].mask.shape == (IMAGE_SIZE, IMAGE_SIZE))

# ── Several potholes ──────────────────────────────────────────────────────────
several = build(n_potholes=3)

check("three potholes in, three measurements out", len(several.potholes) == 3)
check("every hole has its own area and price", abs(area(several) - 300.0) < 0.1 and cost(several) == 3 * 5120,
      f"got {area(several):.4f}, {cost(several)}")

# ── Road surface ──────────────────────────────────────────────────────────────
# The person on site names it; the pipeline takes asphalt when nobody does.
check("a surface nobody named is asphalt", build().potholes[0].surface_type == "asphalt")
image, depth, detections = scene(1)
named = {s: stub_pipeline(detections, depth).analyze(
    image, focal_length_35mm=focal_for_distance(1.0), surface_type=s) for s in ("asphalt", "concrete")}
check("a named surface is kept", [named[s].potholes[0].surface_type for s in named] == list(named))
check("an asphalt hole is priced", cost(named["asphalt"]) == 5120)
check("a concrete hole gets no asphalt price", named["concrete"].potholes[0].repair.total_cost_idr is None)
try:
    stub_pipeline(detections, depth).analyze(image, surface_type="gravel")
    check("an unknown surface name is refused", False, "no error raised")
except ValueError:
    check("an unknown surface name is refused", True)

# ── The A4 sheet is the only reference ────────────────────────────────────────
# Cards and coins were taken out on 2026-12-23: the photos the coin class learned from were mostly
# stock photos, and the card class took trouser legs and windows for cards.
sheet = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
sheet[10:52, 10:70] = 1
image, depth, detections = scene(1, with_reference=False)
small = stub_pipeline(detections + [StubDetection(1, sheet, (10, 10, 70, 52))], depth).analyze(
    image, focal_length_35mm=focal_for_distance(1.0, ref_px=int(sheet.sum())))
expected = 1000 / (sheet.sum() / 623.7)
check("the reference scales the photo by the area of an A4 sheet, whatever its shape in the photo",
      small.scaled and abs(area(small) - expected) < 0.01, f"got {area(small)}, want {expected:.2f}")
check("no other reference has a size", list(k for k in vars(Calibrator) if k.endswith("_SPECS")) == ["A4_SPECS"])

# ── Camera distance ───────────────────────────────────────────────────────────
# The distance comes from the reference's pixel size and the focal length in the photo's EXIF.
far_photo = build(focal=focal_for_distance(1.4))
check("the distance comes out of the focal length", abs(far_photo.camera_distance_m - 1.4) < 0.01, f"got {far_photo.camera_distance_m}")
check("the focal length travels with the result so a re-measure can reuse it",
      abs(far_photo.focal_length_35mm - focal_for_distance(1.4)) < 1e-9)

# From farther the sheet is a few dozen pixels, and without its plane nothing corrects the slant.
too_far = build(focal=focal_for_distance(2.0))
check("a photo from beyond 1.5 m with no road plane is not measured",
      too_far.scaled is False and too_far.potholes == [])
check("an unmeasured far photo says why",
      "2.0 m" in too_far.unscaled_reason, f"got {too_far.unscaled_reason!r}")
check("a photo with no reference says that is why",
      "reference" in unscaled.unscaled_reason.lower(), f"got {unscaled.unscaled_reason!r}")

no_exif = build(focal=None)
check("a photo with no focal length in its EXIF still gets measured",
      no_exif.scaled and area(no_exif) > 0)
at_26 = build(focal=26.0)
check("a photo without EXIF uses the 26 mm default lens",
      abs(no_exif.camera_distance_m - at_26.camera_distance_m) < 1e-9,
      f"got {no_exif.camera_distance_m}, want {at_26.camera_distance_m}")

# ── A pothole lying on the reference ──────────────────────────────────────────
# A pothole model can take the sheet for a hole. Measuring the reference as one is wrong twice over.
image, depth, detections = scene(n_potholes=1)
on_sheet = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
on_sheet[12:25, 12:35] = 1
seg = StubSegmenter([StubDetection(0, on_sheet, (12, 12, 35, 25))] + detections)
kept = Pipeline(seg, StubDepthEstimator(depth), CONFIG, StubReferenceDetector(detections)).analyze(
    image, focal_length_35mm=focal_for_distance(1.0))
check("a pothole lying on the reference is dropped before measuring",
      kept is not None and kept.pothole_count == 1 and len(kept.potholes) == 1,
      f"got {None if kept is None else kept.pothole_count}")
check("the annotated photo is redrawn without it",
      [d.bbox for d in getattr(seg, "annotated_with", [])][:1] == [(100, 20, 125, 60)])
only_sheet = [StubDetection(0, on_sheet, (12, 12, 35, 25))] + detections[1:]
check("a photo whose only pothole is the reference has no pothole",
      stub_pipeline(only_sheet, depth).analyze(image) is None)

# ── What the interface draws ──────────────────────────────────────────────────
check("a scaled result names its reference", single.reference_kind == "a4_paper",
      f"got {single.reference_kind!r}")
check("a scaled result carries the reference outline",
      single.reference_mask is not None and int(single.reference_mask.sum()) == 6237)
check("a scaled result carries the camera distance",
      abs(single.camera_distance_m - 1.0) < 0.01, f"got {single.camera_distance_m}")
check("an unscaled result still carries every pothole outline", len(unscaled.pothole_masks) == 2)
check("a measured result carries every kept outline", len(several.pothole_masks) == 3)
check("a pothole lying on the reference leaves no outline", len(kept.pothole_masks) == 1)
check("a far photo left unmeasured still says how far and against what",
      too_far.reference_kind == "a4_paper" and abs(too_far.camera_distance_m - 2.0) < 0.02)
# Past 1.5 m only a photo with a road plane gets measured; stub the plane to reach that branch.
with road_plane_stubbed():
    far_plane = build(focal=focal_for_distance(2.0))
check("a far photo with a road plane is measured", far_plane.scaled and far_plane.area_source == "road_plane")

# ── Caller metadata ───────────────────────────────────────────────────────────
check("metadata the caller fills in later starts empty",
      single.image_name == "unknown")
check("unused fields are gone from AnalysisResult",
      all(not hasattr(single, f) for f in ("db_id", "annotated_path", "latitude", "longitude", "depth_viz")))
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
