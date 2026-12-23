"""Detector for the A4 sheet that gives a photo its scale.

The weight also knows cards, from synthetic renders only. They are not asked for: held against
photos with no reference in them, the card class took trouser legs, windows and signs for cards,
up to a confidence of 0.96, and it was never tested on real cards on a road. The sheet class made
no such mistake outside dashcam photos, where it takes sky for a sheet. Nearly all of those touch
the photo's edge, and the pipeline refuses them.
"""
from typing import Optional

import cv2
import numpy as np

from src.models.yolo_segmentation import Detection
from src.utils.logger import setup_logger

logger = setup_logger("ReferenceDetector")

REFERENCE_CLASS = 1


class ReferenceDetector:
    def __init__(self, weights_path: str, conf_threshold: float = 0.6):
        from ultralytics import YOLO

        self.model = YOLO(weights_path)
        self.conf_threshold = conf_threshold
        self.classes = [i for i, name in self.model.names.items() if name.lower() == "a4"]
        if self.model.task != "segment" or not self.classes:
            raise ValueError(f"{weights_path} does not outline an A4 sheet: {self.model.task}, {self.model.names}")

    def detect(self, image_rgb: np.ndarray) -> Optional[Detection]:
        """The A4 sheet in the photo, or None. The most confident one wins."""
        # ultralytics reads a numpy array as BGR, as cv2.imread gives it. Passing RGB
        # swaps red and blue against what the model trained on.
        bgr = np.ascontiguousarray(image_rgb[..., ::-1])
        result = self.model.predict(bgr, conf=self.conf_threshold, classes=self.classes, verbose=False)[0]
        if len(result.boxes) == 0 or result.masks is None:
            return None

        best = int(result.boxes.conf.argmax())
        # masks.xy is already in photo pixels. masks.data is at the letterboxed input size, and
        # stretching it to the photo shifts the outline. Filled at 1/16 px: a whole-pixel fill
        # takes in every pixel the outline touches, which added 8 to 29% to small references.
        mask = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
        polygon = result.masks.xy[best]
        if len(polygon):
            cv2.fillPoly(mask, [np.round(polygon * 16).astype(np.int32)], 1, shift=4)
        x1, y1, x2, y2 = (int(v) for v in result.boxes.xyxy[best].tolist())
        confidence = float(result.boxes.conf[best])
        logger.info(f"A4 sheet found at {(x1, y1, x2, y2)}, confidence {confidence:.2f}")
        return Detection(REFERENCE_CLASS, "a4", confidence, (x1, y1, x2, y2), mask)
