"""The analysis pipeline: one photo in, one measured result out.

Everything read from the photo lives here: outlines, the reference's scale, areas, the patch
and its cost, and the surface. What a hole's depth adds (class, repair method, volume) is worked
out from a person's ruler, in src/core/severity.py, repair_advisor.py and volumetric.py; the photo
gives no depth. Callers construct a `Pipeline` once and call `analyze` per image. Nothing in this
module imports Gradio, so the same code serves the web app, a batch script, and the tests.
"""
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

from src.core import road_plane
from src.core.calibration import Calibrator
from src.core.repair_advisor import RepairAdvisor, RepairRecommendation
from src.utils.logger import setup_logger

logger = setup_logger("Pipeline")

POTHOLE_CLASS = 0
REFERENCE_KIND = "a4_paper"  # the only reference the app scales by; its size is in calibration.py
# A pothole with at least this share of its area on the reference is the reference.
ON_REFERENCE = 0.5
# A detected reference within this many pixels of any photo edge is treated as cut off:
# on held-out A4 test photos, whole sheets stayed at least 109 px inside the frame while
# cut sheets' outlines stopped up to 5 px short of the edge.
REFERENCE_EDGE_MARGIN_PX = 6
DEFAULT_SURFACE = "asphalt"
SURFACES = ("asphalt", "concrete", "paving")


@dataclass
class PotholeResult:
    """One pothole, as far as the photo tells: its outline, area, patch and surface."""
    area_cm2: float
    repair: RepairRecommendation
    surface_type: str
    mask: np.ndarray
    # From the camera to the hole on the road plane; None when the photo gave no plane.
    distance_m: Optional[float] = None


@dataclass
class AnalysisResult:
    """What `Pipeline.analyze` returns.

    `scaled` is the field to check first. When it is False no reference object was
    found and `potholes` is empty: the images are still worth showing but there is no
    scale, so there are no centimetres to report.
    """
    annotated: np.ndarray
    depth_raw: np.ndarray
    original_rgb: np.ndarray
    pothole_count: int
    scaled: bool
    potholes: List[PotholeResult] = field(default_factory=list)
    # Why an unscaled result was not measured, worded for the person reading the app.
    unscaled_reason: str = ""
    # Machine-readable refusal code: "no_reference", "reference_cut", "too_far", or None.
    unscaled_code: Optional[str] = None

    # The photo's 35 mm-equivalent focal length from EXIF, or None.
    focal_length_35mm: Optional[float] = None

    # What the interface draws. Every kept pothole's outline, also on unscaled results.
    pothole_masks: List[np.ndarray] = field(default_factory=list)
    # The reference that set the scale ("a4_paper"), its outline and the camera distance
    # worked out from it. None when no reference was found.
    reference_kind: Optional[str] = None
    reference_mask: Optional[np.ndarray] = None
    camera_distance_m: Optional[float] = None
    # "road_plane" when areas were laid on the road under the A4 sheet, "pixels" when
    # they were counted against the sheet's pixels; None when unscaled. A hole that reaches
    # the plane's horizon is counted in pixels on its own.
    area_source: Optional[str] = None
    # True when the sheet showed the camera looking almost straight down, so
    # counting pixels stays trusted rather than marking a failed road plane.
    straight_down: bool = False

    # Filled in by the caller after analysis: where the image came from.
    image_name: str = "unknown"


def _touches_edge(mask: np.ndarray, margin: int = REFERENCE_EDGE_MARGIN_PX) -> bool:
    """Whether any pixel of `mask` sits within `margin` pixels of the photo's border."""
    m = min(margin, mask.shape[0], mask.shape[1])
    if m <= 0:
        return False
    return bool(
        mask[:m, :].any()
        or mask[-m:, :].any()
        or mask[:, :m].any()
        or mask[:, -m:].any()
    )


class Pipeline:
    """Turns a photo into measurements.

    Construct it once, since loading the models is the expensive part, then call
    `analyze` per image.
    """

    def __init__(self, segmenter, depth_estimator, config: dict, reference_detector):
        """
        Args:
            segmenter: PotholeSegmenter, already loaded.
            depth_estimator: DepthEstimator, already loaded.
            config: parsed config.yaml.
            reference_detector: ReferenceDetector, already loaded.
        """
        self.segmenter = segmenter
        self.reference_detector = reference_detector
        self.depth_estimator = depth_estimator
        self.max_camera_distance_m = config["volumetric"].get("max_camera_distance_m", 1.5)
        repair = config.get("repair", {})
        self.advisor = RepairAdvisor(
            rate_per_m2_idr=repair.get("rate_per_m2_idr"),
            rate_source=repair.get("rate_source", ""),
            patch_margin_cm=repair.get("patch_margin_cm", 0.0),
        )

    def analyze(self, image_rgb: np.ndarray,
                focal_length_35mm: Optional[float] = None,
                surface_type: str = DEFAULT_SURFACE) -> Optional[AnalysisResult]:
        """Measure every pothole in one RGB image.

        Returns None when the image holds no pothole. Returns a result with
        `scaled=False` when it holds potholes but no reference object.

        `focal_length_35mm` comes from the photo's EXIF. With the reference's size it
        gives the camera distance, and with its corners the road plane. Without it a
        typical phone lens is assumed.

        `surface_type` is the road surface named by the person on site, one of SURFACES;
        only asphalt holes are priced. The photo is not asked: a classifier tried for it was
        wrong more often than always saying asphalt (tests/test_no_surface_guess.py).
        """
        if surface_type not in SURFACES:
            raise ValueError(f"surface_type must be one of {SURFACES}, got {surface_type!r}")
        detection = self.segmenter.detect(image_rgb, visualize=True)
        potholes = [d for d in detection["detections"] if d.class_id == POTHOLE_CLASS]
        if not potholes:
            return None

        depth_map = self.depth_estimator.predict_raw(image_rgb)
        depth_display = (depth_map - depth_map.min()) / (np.ptp(depth_map) + 1e-8)
        annotated = detection["annotated_image"]
        reference = self.reference_detector.detect(image_rgb)
        # A pothole model can take the sheet for a hole; measured, it would be counted as one.
        if reference is not None:
            kept = [p for p in potholes if np.logical_and(p.mask, reference.mask).sum()
                    < ON_REFERENCE * np.sum(p.mask)]
            if not kept:
                return None
            if len(kept) < len(potholes):
                potholes = kept
                annotated = self.segmenter.annotate(image_rgb, potholes)
            # Show the sheet that sets the scale, so a wrong one can be caught.
            annotated = annotated.copy()
            x1, y1, x2, y2 = reference.bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 2)

        base = dict(
            annotated=annotated,
            depth_raw=depth_display,
            original_rgb=image_rgb,
            pothole_count=len(potholes),
            focal_length_35mm=focal_length_35mm,
            pothole_masks=[p.mask for p in potholes],
        )

        # Every figure in cm traces back to the reference object's known real area.
        # Without one there is no scale, so stop before inventing numbers. An empty mask
        # counts as no reference: a detection too small to cover a pixel carries no area
        # to calibrate against, and dividing by it would raise out of the whole photo.
        if reference is None or np.sum(reference.mask) == 0:
            logger.info("No usable reference object detected; reporting images only.")
            return AnalysisResult(scaled=False, unscaled_reason="No reference object",
                                  unscaled_code="no_reference", **base)

        # A detected reference cut off by the frame covers less than its real area, so
        # scaling against it inflates every hole.
        if _touches_edge(reference.mask):
            logger.info("Detected reference reaches the photo edge; leaving unscaled.")
            return AnalysisResult(
                scaled=False,
                unscaled_reason="Reference object is cut off by the photo edge",
                unscaled_code="reference_cut",
                reference_kind=REFERENCE_KIND,
                reference_mask=reference.mask,
                camera_distance_m=None,
                **base,
            )

        # No hole may count as road when the road plane is checked.
        all_potholes = np.zeros_like(potholes[0].mask)
        for pothole in potholes:
            all_potholes |= pothole.mask

        focal_known = focal_length_35mm is not None and focal_length_35mm > 0
        focal_used = focal_length_35mm if focal_known else Calibrator.DEFAULT_FOCAL_35MM
        camera_distance_m = Calibrator.camera_distance_m(
            reference.mask, REFERENCE_KIND, image_rgb.shape[:2], focal_used
        )
        if not focal_known:
            logger.info("No focal length in EXIF; assuming a typical phone lens.")

        # The road under the sheet, which areas are laid on. None for a sheet whose corners
        # are not found, a camera looking almost straight down, or a slope the depth model
        # does not see; pixels are counted then.
        plane = road_plane.plane_from_reference(
            reference.mask, REFERENCE_KIND, image_rgb.shape[:2], focal_used
        )
        straight_down = False
        if plane is not None:
            region = road_plane.road_region(
                image_rgb.shape[:2], [p.bbox for p in potholes] + [reference.bbox],
                all_potholes | reference.mask,
            )
            if not road_plane.slope_agrees(depth_map, region, plane):
                straight_down = road_plane.is_straight_down(plane)
                plane = None

        if plane is not None:
            plane_distance = road_plane.distance_m(plane, reference.mask)
            if plane_distance is not None:
                camera_distance_m = plane_distance

        base.update(reference_kind=REFERENCE_KIND, reference_mask=reference.mask,
                    camera_distance_m=camera_distance_m)

        far = camera_distance_m > self.max_camera_distance_m
        if far and plane is None:
            # From this far the sheet is a few dozen pixels and nothing corrects the slant.
            return AnalysisResult(
                scaled=False,
                unscaled_reason=(
                    f"Taken from about {camera_distance_m:.1f} m with no readable road "
                    f"plane; areas are counted only up to {self.max_camera_distance_m:.1f} m"
                ),
                unscaled_code="too_far",
                **base,
            )

        measured = [
            self._measure(
                pothole,
                reference.mask,
                image_rgb,
                plane=plane,
                surface_type=surface_type,
            )
            for pothole in potholes
        ]
        return AnalysisResult(
            scaled=True,
            potholes=measured,
            area_source="road_plane" if plane is not None else "pixels",
            straight_down=straight_down,
            **base,
        )

    def _measure(self, pothole, reference_mask, image_rgb, plane=None,
                 surface_type=DEFAULT_SURFACE):
        area = patch = None
        if plane is not None:
            real = Calibrator.get_reference_specs(REFERENCE_KIND)["area_cm2"]
            area = road_plane.area_cm2(plane, pothole.mask, reference_mask, real)
            patch = road_plane.rectangle_cm(plane, pothole.mask, reference_mask, real)
        if area is None:
            px_per_cm2 = Calibrator.calculate_pixels_per_cm2(reference_mask, REFERENCE_KIND)
            area = Calibrator.pixels_to_cm2(np.sum(pothole.mask), px_per_cm2)

        return PotholeResult(
            area_cm2=float(area),
            repair=self.advisor.recommend(area, pothole.mask, surface_type, patch_cm=patch),
            surface_type=surface_type,
            mask=pothole.mask,
            distance_m=road_plane.distance_m(plane, pothole.mask) if plane is not None else None,
        )
