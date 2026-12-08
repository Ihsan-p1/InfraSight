"""Detector for the reference object: an A4 sheet, a card or a coin.

No pothole weight on disk was trained on a reference, so it comes from a model of its
own: the segmenter trained by `scripts/train_card_detector.py`, or zero-shot YOLO-World
built by `scripts/build_card_detector.py`. A segmentation model gives the object's own
outline. A box-only model's box is used as the mask, which is close to the outline only
when the object lies square to the frame.
"""
from typing import Optional

import cv2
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
        logger.info(f"Reference detector loaded ({self.model.task}), "
                    f"classes: {list(self.model.names.values())}")

    def detect(self, image_rgb: np.ndarray) -> Optional[Detection]:
        """The most useful reference in the photo, or None."""
        # ultralytics reads a numpy array as BGR, as cv2.imread gives it. Passing RGB
        # swaps red and blue against what the model trained on.
        bgr = np.ascontiguousarray(image_rgb[..., ::-1])
        result = self.model.predict(bgr, conf=self.conf_threshold, verbose=False)[0]
        if len(result.boxes) == 0:
            return None

        height, width = image_rgb.shape[:2]
        if result.masks is not None:
            # masks.xy is already in photo pixels. masks.data is at the letterboxed
            # input size, and stretching it to the photo shifts the outline.
            # Filled at 1/16 px: a whole-pixel fill takes in every pixel the outline
            # touches, which added 8 to 29% to card area on the synthetic val set.
            masks = []
            for polygon in result.masks.xy:
                mask = np.zeros((height, width), dtype=np.uint8)
                if len(polygon):
                    cv2.fillPoly(mask, [np.round(polygon * 16).astype(np.int32)], 1, shift=4)
                masks.append(mask)
        else:
            masks = []
            for x1, y1, x2, y2 in result.boxes.xyxy.cpu().numpy().astype(int):
                mask = np.zeros((height, width), dtype=np.uint8)
                mask[max(0, y1):min(height, y2), max(0, x1):min(width, x2)] = 1
                masks.append(mask)

        # The most confident reference wins, the larger one on a tie. Ranking by kind
        # first (A4 > card > coin) let a false card at 0.70 beat a real coin at 0.88 and
        # scale the photo 8x off. A false reference costs that much; a real but smaller
        # one costs only a little relative error.
        names = [self.model.names[int(c)].lower() for c in result.boxes.cls]
        kinds = ["coin" if "coin" in n else "a4" if "a4" in n or "paper" in n else "card"
                 for n in names]
        best = max(range(len(masks)),
                   key=lambda i: (float(result.boxes.conf[i]), masks[i].sum()))
        x1, y1, x2, y2 = (int(v) for v in result.boxes.xyxy[best].tolist())
        confidence = float(result.boxes.conf[best])
        logger.info(f"{kinds[best].title()} found at {(x1, y1, x2, y2)}, "
                    f"confidence {confidence:.2f}")
        # Named "a4", "card" or "coin" so the pipeline scales it as one, without guessing
        # from the box's aspect ratio, which a turned card and a slanted coin both fail.
        return Detection(REFERENCE_CLASS, kinds[best], confidence, (x1, y1, x2, y2),
                         masks[best])
