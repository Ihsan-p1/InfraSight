"""Zero-shot card detector for the reference object.

No pothole weight on disk was trained on a card, so the card comes from YOLO-World with
its class text baked in by `scripts/build_card_detector.py`. It returns a box, and the
box is used as the mask: a card is a rectangle, so a filled box is close to its outline
when the photo is taken from above.
"""
from typing import Optional

import numpy as np

from src.models.yolo_segmentation import Detection
from src.utils.logger import setup_logger

logger = setup_logger("ReferenceDetector")

REFERENCE_CLASS = 1


class ReferenceDetector:
    def __init__(self, weights_path: str, conf_threshold: float = 0.1):
        from ultralytics import YOLO

        self.model = YOLO(weights_path)
        self.conf_threshold = conf_threshold
        logger.info(f"Reference detector loaded, classes: {list(self.model.names.values())}")

    def detect(self, image_rgb: np.ndarray) -> Optional[Detection]:
        """The largest card in the photo, or None."""
        result = self.model.predict(image_rgb, conf=self.conf_threshold, verbose=False)[0]
        if len(result.boxes) == 0:
            return None

        boxes = result.boxes.xyxy.cpu().numpy()
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        best = int(np.argmax(areas))
        x1, y1, x2, y2 = (int(v) for v in boxes[best])
        confidence = float(result.boxes.conf[best])

        height, width = image_rgb.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[max(0, y1):min(height, y2), max(0, x1):min(width, x2)] = 1
        logger.info(f"Card found at {(x1, y1, x2, y2)}, confidence {confidence:.2f}")
        return Detection(REFERENCE_CLASS, "reference_object", confidence,
                         (x1, y1, x2, y2), mask)
