"""The analysis pipeline: one photo in, one measured result out.

Everything between a JPEG and a repair estimate lives here: segmentation, depth,
calibration, volume, severity, material, and cost. Callers construct a `Pipeline` once
and call `analyze` per image. Nothing in this module imports Streamlit, so the same code
serves the web app, a batch script, and the tests.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.core import road_plane
from src.core.calibration import Calibrator
from src.core.repair_advisor import RepairAdvisor, RepairRecommendation
from src.core.severity import SeverityClassifier, SeverityResult
from src.core.volumetric import VolumetricCalculator, VolumetricResult
from src.models.yolo_segmentation import Detection
from src.utils.logger import setup_logger

logger = setup_logger("Pipeline")

POTHOLE_CLASS = 0
REFERENCE_CLASS = 1
# A pothole with at least this share of its area on the reference is the reference.
ON_REFERENCE = 0.5
DEFAULT_SURFACE = "asphalt"


@dataclass
class PotholeResult:
    """One pothole, measured."""
    volumetric: VolumetricResult
    severity: SeverityResult
    repair: RepairRecommendation
    surface_type: str
    surface_confidence: float
    mask: np.ndarray


@dataclass
class AnalysisSummary:
    """One photo's totals.

    Area, volume, material, and cost add up across potholes. Depth does not, so it is
    the mean. Severity belongs to the worst hole in the photo, not to the photo.
    """
    area_cm2: float
    avg_depth_cm: float
    volume_cm3: float
    severity_level: str
    severity_score: float
    repair_method: str
    repair_cost_idr: float
    repair_material_kg: float


@dataclass
class AnalysisResult:
    """What `Pipeline.analyze` returns.

    `scaled` is the field to check first. When it is False no reference object was
    found, `potholes` is empty and `summary` is None: the images are still worth showing
    but there is no scale, so there are no centimetres to report.
    """
    annotated: np.ndarray
    depth_viz: np.ndarray
    depth_raw: np.ndarray
    original_rgb: np.ndarray
    pothole_count: int
    scaled: bool
    potholes: List[PotholeResult] = field(default_factory=list)
    summary: Optional[AnalysisSummary] = None
    # Why an unscaled result was not measured, worded for the person reading the app.
    unscaled_reason: str = ""

    # The photo's 35 mm-equivalent focal length from EXIF, or None. Kept so a re-measure
    # with a hand-marked reference scales depth the same way.
    focal_length_35mm: Optional[float] = None

    # Filled in by the caller after analysis: where the image came from and went.
    image_name: str = "unknown"
    annotated_path: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    db_id: Optional[int] = None


def _box_reference(bbox, shape, kind: str = "card") -> Detection:
    """A reference box marked by hand, clipped to the photo.

    `kind` is "card", "coin" or "a4", as the user picked it. Guessing it from the box's
    aspect ratio would read an A4 sheet (1.41) as a card, 14x off.

    A box with no area left after clipping gets an empty mask, which `analyze` already
    treats as no reference.
    """
    height, width = shape
    x1, x2 = sorted(int(v) for v in (bbox[0], bbox[2]))
    y1, y2 = sorted(int(v) for v in (bbox[1], bbox[3]))
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    mask = np.zeros((height, width), dtype=np.uint8)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 1
    return Detection(REFERENCE_CLASS, kind, 1.0, (x1, y1, x2, y2), mask)


class Pipeline:
    """Turns a photo into measurements.

    Construct it once, since loading the models is the expensive part, then call
    `analyze` per image.
    """

    def __init__(self, segmenter, depth_estimator, material_classifier, config: dict,
                 reference_detector=None):
        """
        Args:
            segmenter: PotholeSegmenter, already loaded.
            depth_estimator: DepthEstimator, already loaded.
            material_classifier: MaterialClassifier, or None. When None the road surface
                is assumed to be asphalt, which changes only which repair material is
                recommended.
            config: parsed config.yaml.
            reference_detector: ReferenceDetector, or None. Asked for the card only when
                the segmenter found none, since no pothole weight on disk was trained
                on cards.
        """
        self.segmenter = segmenter
        self.reference_detector = reference_detector
        self.depth_estimator = depth_estimator
        self.material_classifier = material_classifier
        self.calculator = VolumetricCalculator(
            config["volumetric"]["calibration_constant"]
        )
        self.max_camera_distance_m = config["volumetric"].get("max_camera_distance_m", 1.5)
        self.severity = SeverityClassifier()
        self.advisor = RepairAdvisor()
        self.material_threshold = (
            config.get("models", {}).get("material", {}).get("confidence_threshold", 0.6)
        )

    def analyze(self, image_rgb: np.ndarray,
                reference_bbox: Optional[Tuple[int, int, int, int]] = None,
                reference_kind: str = "card",
                focal_length_35mm: Optional[float] = None) -> Optional[AnalysisResult]:
        """Measure every pothole in one RGB image.

        Returns None when the image holds no pothole. Returns a result with
        `scaled=False` when it holds potholes but no reference object.

        `reference_bbox` is a reference box (x1, y1, x2, y2) marked by hand, and
        `reference_kind` says whether it is a "card", "coin" or "a4". It wins over any
        detected reference, because the user marks one when the detector got it wrong.

        `focal_length_35mm` comes from the photo's EXIF. With the reference's size it
        gives the camera distance that scales depth. Without it a typical phone lens is
        assumed and every pothole is rated low confidence.
        """
        detection = self.segmenter.detect(image_rgb, visualize=True)
        potholes = [d for d in detection["detections"] if d.class_id == POTHOLE_CLASS]
        if not potholes:
            return None

        depth_map = self.depth_estimator.predict_raw(image_rgb)
        depth_display = (depth_map - depth_map.min()) / (np.ptp(depth_map) + 1e-8)
        annotated = detection["annotated_image"]
        if reference_bbox is not None:
            reference = _box_reference(reference_bbox, image_rgb.shape[:2], reference_kind)
            from_segmenter = False
        else:
            reference = self.segmenter.get_largest_detection(
                detection["detections"], REFERENCE_CLASS
            )
            from_segmenter = reference is not None
            if reference is None and self.reference_detector is not None:
                reference = self.reference_detector.detect(image_rgb)
        # The detector reads a coin as a pothole in 34% of coin photos and the A4 sheet
        # in 7% of A4 photos (docs/handoff.md §12.5); measured, it would be a hole.
        if reference is not None:
            kept = [p for p in potholes if np.logical_and(p.mask, reference.mask).sum()
                    < ON_REFERENCE * np.sum(p.mask)]
            if not kept:
                return None
            if len(kept) < len(potholes):
                potholes = kept
                others = [d for d in detection["detections"] if d.class_id != POTHOLE_CLASS]
                annotated = self.segmenter.annotate(image_rgb, potholes + others)
        if reference is not None and not from_segmenter:
            # The segmenter drew only its own detections; show the card that sets the
            # scale so a wrong one can be caught and marked by hand.
            annotated = annotated.copy()
            x1, y1, x2, y2 = reference.bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 2)

        base = dict(
            annotated=annotated,
            depth_viz=self.depth_estimator.visualize_depth(depth_display),
            depth_raw=depth_display,
            original_rgb=image_rgb,
            pothole_count=len(potholes),
            focal_length_35mm=focal_length_35mm,
        )

        # Every figure in cm traces back to the reference object's known real area.
        # Without one there is no scale, so stop before inventing numbers. An empty mask
        # counts as no reference: a detection too small to cover a pixel carries no area
        # to calibrate against, and dividing by it would raise out of the whole photo.
        if reference is None or np.sum(reference.mask) == 0:
            logger.info("No usable reference object detected; reporting images only.")
            return AnalysisResult(scaled=False, unscaled_reason="No reference object",
                                  **base)

        # A reference detector, or the user, knows which reference it is. Asking the
        # box's aspect ratio instead reads a card turned 45° as a coin, and a coin seen
        # at a slant as a card, each off by the 8x between their areas.
        named = {"card": "card", "coin": "coin_rp500", "a4": "a4_paper"}
        if getattr(reference, "class_name", None) in named:
            reference_type = named[reference.class_name]
        else:
            reference_type = Calibrator.detect_reference_type(
                reference.mask, reference.bbox
            )
        # A neighbouring hole inside this pothole's bounding box would otherwise count
        # as flat road when the ground plane is estimated.
        all_potholes = np.zeros_like(potholes[0].mask)
        for pothole in potholes:
            all_potholes |= pothole.mask

        focal_known = focal_length_35mm is not None and focal_length_35mm > 0
        focal_used = focal_length_35mm if focal_known else Calibrator.DEFAULT_FOCAL_35MM
        camera_distance_m = Calibrator.camera_distance_m(
            reference.mask, reference_type, image_rgb.shape[:2], focal_used
        )
        if not focal_known:
            logger.info("No focal length in EXIF; assuming a typical phone lens.")

        # This photo's own depth scale, from the road's slope under a card or A4 sheet.
        # None for a coin, a camera looking almost straight down, or a slope that does
        # not fit; the fitted constant is used then. A hand-marked box is upright, not
        # the sheet's outline in perspective, so its corners would give a wrong plane.
        plane = None if reference_bbox is not None else road_plane.plane_from_reference(
            reference.mask, reference_type, image_rgb.shape[:2], focal_used
        )
        scale = None
        if plane is not None:
            region = road_plane.road_region(
                image_rgb.shape[:2], [p.bbox for p in potholes] + [reference.bbox],
                all_potholes | reference.mask,
            )
            scale = road_plane.depth_scale(depth_map, region, plane)

        far = camera_distance_m > self.max_camera_distance_m
        if far and scale is None:
            # The depth constant was fitted on photos from 0.5 to 1.5 m. Real A4 photos
            # from a median 2.6 m read a median 29 cm deep: the model's scale shifts with
            # the scene, so past the fitted range the number would be invented.
            return AnalysisResult(
                scaled=False,
                unscaled_reason=(
                    f"Taken from about {camera_distance_m:.1f} m; depth is calibrated "
                    f"only up to {self.max_camera_distance_m:.1f} m"
                ),
                **base,
            )

        measured = [
            self._measure(
                pothole,
                reference.mask,
                reference_type,
                depth_map,
                image_rgb,
                others=(all_potholes & ~pothole.mask.astype(bool)).astype(np.uint8),
                camera_distance_m=camera_distance_m,
                cm_per_unit=self._plane_cm_per_unit(plane, scale, pothole.bbox),
            )
            for pothole in potholes
        ]
        if not focal_known or far:
            # Depth goes with distance squared, so a guessed lens 15% off is 32% off.
            # Past 1.5 m the road-slope scale has no ground truth behind it yet.
            for result in measured:
                result.volumetric.confidence = "Low"

        return AnalysisResult(
            scaled=True,
            potholes=measured,
            summary=self._summarize(measured),
            **base,
        )

    @staticmethod
    def _plane_cm_per_unit(plane, scale, bbox):
        """cm of depth, measured square to the road, per unit of raw depth difference.

        A step dD in the model's output is a step Z^2 dD / s along the camera's axis.
        Seen at a slant, that step is longer than the hole is deep: multiplying by
        distance-to-plane / Z turns it square to the road. Real A4 photos from 2.5 m and
        farther read a median 19.8 cm along the axis, 12.3 cm square to the road.
        """
        if scale is None:
            return None
        x1, y1, x2, y2 = bbox
        inverse_z = plane.inverse_depth_at((x1 + x2) / 2, (y1 + y2) / 2)
        if inverse_z <= 0:  # above the plane's horizon: the plane is wrong here
            return None
        return 100.0 * plane.distance / inverse_z / scale

    def _measure(self, pothole, reference_mask, reference_type, depth_map, image_rgb,
                 others=None, camera_distance_m=1.0, cm_per_unit=None):
        volumetric = self.calculator.calculate_volume(
            pothole.mask, reference_mask, pothole.bbox, depth_map, reference_type,
            exclude_mask=others, camera_distance_m=camera_distance_m,
            cm_per_unit=cm_per_unit,
        )

        surface_type, surface_confidence = self._classify_surface(
            pothole.bbox, image_rgb
        )

        severity = self.severity.classify(
            volumetric.avg_depth_cm, volumetric.area_cm2, volumetric.volume_cm3
        )
        repair = self.advisor.recommend(
            volumetric.volume_cm3,
            volumetric.avg_depth_cm,
            volumetric.area_cm2,
            severity_level=severity.level,
            surface_type=surface_type,
        )

        return PotholeResult(
            volumetric=volumetric,
            severity=severity,
            repair=repair,
            surface_type=surface_type,
            surface_confidence=surface_confidence,
            mask=pothole.mask,
        )

    def _classify_surface(self, bbox, image_rgb):
        """Classify the road surface from the pothole's own patch.

        Falls back to asphalt when the classifier is missing or unsure, since a wrong
        surface only picks a different repair material.
        """
        if self.material_classifier is None:
            return DEFAULT_SURFACE, 0.0

        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2 = min(image_rgb.shape[1], int(x2))
        y2 = min(image_rgb.shape[0], int(y2))
        crop = image_rgb[y1:y2, x1:x2]
        if crop.size == 0:
            return DEFAULT_SURFACE, 0.0

        prediction = self.material_classifier.predict(crop)
        confidence = prediction["confidence"]
        if confidence >= self.material_threshold:
            return prediction["class"], confidence
        return DEFAULT_SURFACE, confidence

    @staticmethod
    def _summarize(potholes: List[PotholeResult]) -> AnalysisSummary:
        worst = max(potholes, key=lambda p: p.severity.score)
        return AnalysisSummary(
            area_cm2=sum(p.volumetric.area_cm2 for p in potholes),
            avg_depth_cm=sum(p.volumetric.avg_depth_cm for p in potholes) / len(potholes),
            volume_cm3=sum(p.volumetric.volume_cm3 for p in potholes),
            severity_level=worst.severity.level,
            severity_score=worst.severity.score,
            repair_method=worst.repair.method if len(potholes) == 1 else "Multiple",
            repair_cost_idr=sum(p.repair.total_cost_idr for p in potholes),
            repair_material_kg=sum(p.repair.material_kg for p in potholes),
        )
