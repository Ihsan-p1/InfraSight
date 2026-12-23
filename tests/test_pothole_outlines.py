"""Verification test: PotholeSegmenter turns a segmentation weight's outlines into potholes.

Until 2026-12-23 a second weight's boxes were joined in. Its training photos held stock photos,
and it added more false marks than holes, so it was taken out.

Runs with stubs in place of ultralytics.YOLO, so no weights or GPU are needed.

Run: python tests/test_pothole_outlines.py
"""
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

SIZE = 120
results = []


def check(name, ok):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")


def square(x1, y1, x2, y2):
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


class StubYOLO:
    found = []  # (confidence, polygon) per outline, set per check

    def __init__(self, weights):
        self.task = "detect" if "box" in weights else "segment"

    def predict(self, image, conf, iou, verbose):
        kept = [(c, p) for c, p in self.found if c >= conf]
        masks = types.SimpleNamespace(xy=[p for _, p in kept]) if kept else None
        return [types.SimpleNamespace(boxes=types.SimpleNamespace(conf=torch.tensor([c for c, _ in kept])), masks=masks)]


sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=StubYOLO)
from src.models.yolo_segmentation import PotholeSegmenter  # noqa: E402

image = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)


def detect(*found):
    StubYOLO.found = list(found)
    return PotholeSegmenter("outline.pt").detect(image)["detections"]


hole = (0.8, square(15, 15, 45, 45))
one = detect(hole)
check("an outline is a pothole, filled", len(one) == 1 and one[0].class_id == 0 and one[0].mask.sum() == 31 * 31)
check("its box fits its mask", one[0].bbox == (15, 15, 46, 46))
check("nothing found is an empty list", detect() == [])
check("an outline of fewer than three points is skipped", detect((0.9, square(0, 0, 9, 9)[:2])) == [])
check("one under the confidence threshold is not asked for", detect((0.2, square(15, 15, 45, 45))) == [])

# On a real photo a large, unsure outline over a wet patch was measured as 9361 cm2 by 48 cm.
strip = square(0, 100, 119, 119)  # 120 x 20 = 17% of the photo
check("a large outline with low confidence is dropped", len(detect(hole, (0.3, strip))) == 1)
check("the same outline at higher confidence is kept", len(detect(hole, (0.6, strip))) == 2)
check("a small one with low confidence is kept", len(detect(hole, (0.3, square(100, 100, 115, 115)))) == 2)

# One hole outlined twice would be measured and priced twice.
inner = (0.9, square(20, 20, 35, 35))
twice = detect(inner, hole)
check("an outline mostly inside a larger one is dropped, whichever is surer", [d.bbox for d in twice] == [(15, 15, 46, 46)])
check("two outlines of one size over the same hole count once", len(detect(hole, (0.7, square(17, 15, 47, 45)))) == 1)
check("two outlines that only touch are both kept", len(detect(hole, (0.8, square(40, 15, 80, 45)))) == 2)

StubYOLO.found = [hole]
seen = PotholeSegmenter("outline.pt").detect(image, visualize=True)
check("the annotated photo is drawn, on a copy", seen["annotated_image"].shape == image.shape and seen["annotated_image"].any() and not image.any())
try:
    PotholeSegmenter("box.pt")
    check("a box-only weight is refused, not measured as boxes", False)
except ValueError:
    check("a box-only weight is refused, not measured as boxes", True)

print()
print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
