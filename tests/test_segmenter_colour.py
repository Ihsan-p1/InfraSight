"""Verification test: PotholeSegmenter hands ultralytics BGR, not the pipeline's RGB.

ultralytics reads a numpy array as BGR, as cv2.imread gives it. The pipeline works in
RGB. Passing RGB through swapped red and blue against training and cost the pothole
model 12 points of recall on the multiple_pothole test split (81.7% to 69.9%).

Runs with a stub in place of ultralytics.YOLO, so no weights or GPU are needed.

Run: python tests/test_segmenter_colour.py
"""
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

seen = {}


class StubBoxes:
    xyxy, cls, conf = [], [], []


class StubResult:
    boxes = StubBoxes()
    masks = None


class StubYOLO:
    task = "detect"

    def __init__(self, weights):
        pass

    def predict(self, image, **kwargs):
        seen["image"] = image
        return [StubResult()]


sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=StubYOLO)
from src.models.yolo_segmentation import PotholeSegmenter  # noqa: E402

rgb = np.zeros((4, 4, 3), dtype=np.uint8)
rgb[..., 0] = 200  # red channel only
PotholeSegmenter("stub.pt").detect(rgb)

received = seen["image"]
ok = received[..., 2].min() == 200 and received[..., 0].max() == 0
print(f"[{'PASS' if ok else 'FAIL'}] the segmenter passes BGR: red lands in channel 2")
print()
print(f"{int(ok)}/1 passed")
sys.exit(0 if ok else 1)
