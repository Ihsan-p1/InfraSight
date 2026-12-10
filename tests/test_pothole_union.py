"""Verification test: PotholeSegmenter joins the detector's boxes with real outlines.

With an outline weight, every outline it draws on the photo is a pothole; a detector box
no outline covers is outlined inside a crop of itself, or kept as a box when nothing
fits; such a box under `leftover_min_conf` is dropped. Chosen on 2026-12-10 against
hand-drawn outlines (docs/handoff.md §12.5).

Runs with stubs in place of ultralytics.YOLO, so no weights or GPU are needed.

Run: python tests/test_pothole_union.py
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


class Boxes:
    def __init__(self, rows):
        self.xyxy = torch.tensor([r[:4] for r in rows], dtype=torch.float32).reshape(-1, 4)
        self.conf = torch.tensor([r[4] for r in rows], dtype=torch.float32)
        self.cls = torch.zeros(len(rows))


class Result:
    def __init__(self, rows, polygons=None):
        self.boxes = Boxes(rows)
        self.masks = None if polygons is None else types.SimpleNamespace(xy=polygons)


class StubYOLO:
    """'det' gives three boxes; 'outline' gives one outline on the whole photo, one in
    a 60 x 60 crop (box B) and nothing in any other crop."""

    EXTRA = []  # more (row, polygon) outlines on the whole photo, set per check

    def __init__(self, weights):
        self.kind = "outline" if "outline" in weights else "det"
        self.task = "segment" if self.kind == "outline" else "detect"

    def predict(self, image, conf=0.25, **kwargs):
        h, w = image.shape[:2]
        if self.kind == "det":
            rows = [(10, 10, 50, 50, 0.9),    # A: the outline covers it
                    (60, 10, 100, 50, 0.7),   # B: leftover, outlined in its crop
                    (10, 60, 50, 100, 0.3),   # C: leftover under the floor
                    (70, 70, 90, 90, 0.8)]    # D: leftover, nothing in its crop
            return [Result([r for r in rows if r[4] >= conf])]
        if (h, w) == (SIZE, SIZE):
            rows = [(15, 15, 45, 45, 0.8)] + [r for r, _ in self.EXTRA]
            return [Result(rows, [square(15, 15, 45, 45)] + [p for _, p in self.EXTRA])]
        if (h, w) == (60, 60):
            return [Result([(15, 15, 45, 45, 0.6)], [square(15, 15, 45, 45)])]
        return [Result([], None)]


sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=StubYOLO)
from src.models.yolo_segmentation import PotholeSegmenter  # noqa: E402

image = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)

boxes_only = PotholeSegmenter("det.pt").detect(image)["pothole_masks"]
check("without an outline weight the detector's boxes are the masks, as before",
      len(boxes_only) == 4 and boxes_only[0].sum() == 40 * 40)

joined = PotholeSegmenter("det.pt", outline_weights_path="outline.pt",
                          leftover_min_conf=0.5).detect(image, visualize=True)
masks = joined["pothole_masks"]
check("outline A, B outlined in its crop and D as a box; C dropped under the floor",
      len(masks) == 3)
check("A is the outline, not its box", 800 <= masks[0].sum() <= 1000)
b = masks[1]
check("B is outlined inside its own box, placed back in the photo",
      800 <= b.sum() <= 1000 and b[10:50, 60:100].sum() == b.sum())
check("D keeps its box when the crop holds no outline", masks[2].sum() == 20 * 20)
check("every pothole is a Detection with a box matching its mask",
      all(d.bbox[0] <= np.nonzero(d.mask)[1].min() for d in joined["detections"]))
check("the annotated photo is drawn", joined["annotated_image"].shape == image.shape)
check("annotate() draws any list of detections",
      PotholeSegmenter("det.pt").annotate(image, joined["detections"][:1]).shape == image.shape)


# A large outline with no detector box under it and low confidence: on a real photo one
# such outline over a wet patch was measured as 9361 cm2 by 48 cm (handoff §12.5).
def joined_with(extra):
    StubYOLO.EXTRA = extra
    seg = PotholeSegmenter("det.pt", outline_weights_path="outline.pt", leftover_min_conf=0.5)
    return [d.mask.sum() for d in seg.detect(image)["detections"]]


strip = square(0, 100, 119, 119)  # 120 x 20 = 17% of the photo, no box under it
check("a large outline with no box and low confidence is dropped",
      len(joined_with([((0, 100, 119, 119, 0.3), strip)])) == 3)
check("the same outline at higher confidence is kept",
      len(joined_with([((0, 100, 119, 119, 0.6), strip)])) == 4)
check("a small low-confidence outline with no box is kept",
      len(joined_with([((100, 100, 115, 115, 0.3), square(100, 100, 115, 115))])) == 4)
over_d = square(60, 55, 115, 115)  # 18% of the photo, holds box D
check("a large low-confidence outline over a detector box is kept",
      any(m > 0.15 * SIZE * SIZE for m in joined_with([((60, 55, 115, 115, 0.3), over_d)])))
StubYOLO.EXTRA = []

print()
print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
