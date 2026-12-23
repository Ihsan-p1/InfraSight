"""Pothole outlines from a YOLOv8 segmentation weight."""
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.utils.logger import setup_logger

logger = setup_logger("YOLOSegmentation")

# An outline is dropped when it is both this large a share of the photo and under this
# confidence. On a real photo one such outline over a wet patch read 9361 cm2 by 48 cm; a
# size cap alone cost up to 9 points of recall on close-up photos.
OUTLINE_MAX_SHARE = 0.15
OUTLINE_MIN_CONF = 0.4
# A smaller outline with more than this share of its area inside a larger one is the same hole.
SAME_HOLE = 0.5


@dataclass
class Detection:
    """Detection result container"""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    mask: np.ndarray  # Binary mask


class PotholeSegmenter:
    """Finds the potholes in a photo; every outline the weight draws is one."""

    def __init__(self, weights_path: str, conf_threshold: float = 0.25, iou_threshold: float = 0.45):
        """
        Args:
            weights_path: a pothole segmentation weight (.pt file)
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for non-maximum suppression
        """
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("Please install ultralytics: pip install ultralytics")

        self.model = YOLO(weights_path)
        if self.model.task != "segment":
            raise ValueError(f"{weights_path} is a {self.model.task} weight; pothole outlines need a segmentation one")
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    def detect(self, image: np.ndarray, visualize: bool = False) -> Dict[str, any]:
        """The potholes in an RGB image (H, W, 3).

        Returns {'detections': List[Detection]}, with 'annotated_image' when `visualize` is set.
        """
        img_h, img_w = image.shape[:2]
        # ultralytics reads a numpy array as BGR, as cv2.imread gives it; passing the
        # pipeline's RGB cost 12 points of recall (81.7% to 69.9%).
        bgr = np.ascontiguousarray(image[..., ::-1])
        result = self.model.predict(bgr, conf=self.conf_threshold, iou=self.iou_threshold, verbose=False)[0]

        detections = []
        if result.masks is not None:
            # masks.xy is already in photo pixels.
            for polygon, conf in zip(result.masks.xy, result.boxes.conf):
                if len(polygon) < 3:
                    continue
                mask = np.zeros((img_h, img_w), dtype=np.uint8)
                cv2.fillPoly(mask, [polygon.astype(np.int32)], 1)
                if not mask.any():
                    continue
                if mask.sum() > OUTLINE_MAX_SHARE * img_h * img_w and float(conf) < OUTLINE_MIN_CONF:
                    continue
                ys, xs = np.nonzero(mask)
                bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
                detections.append(Detection(0, 'pothole', float(conf), bbox, mask))

        kept = []
        for d in sorted(detections, key=lambda d: d.mask.sum(), reverse=True):
            if not any(np.logical_and(k.mask, d.mask).sum() > SAME_HOLE * d.mask.sum() for k in kept):
                kept.append(d)
        detections = [d for d in detections if any(d is k for k in kept)]  # the model's own order

        found = {'detections': detections}
        if visualize:
            found['annotated_image'] = self.annotate(image, detections)
        return found

    @staticmethod
    def annotate(image: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """Draw each pothole's mask, box and number, in order."""
        annotated = image.copy()
        color = (0, 255, 0)
        for number, det in enumerate(detections, 1):
            colored_mask = np.zeros_like(annotated)
            colored_mask[det.mask == 1] = color
            annotated = cv2.addWeighted(annotated, 1.0, colored_mask, 0.4, 0)
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, f"#{number} {det.class_name} {det.confidence:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return annotated
