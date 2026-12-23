"""Verification test: ReferenceDetector answers with the A4 sheet, and with nothing else.

The weight also has a card class, which took trouser legs, windows and signs for cards on photos
with no reference in them. A false reference scales every hole in the photo wrong, so the class
is not asked for. Of several sheets the most confident one wins.

Runs with a stub in place of ultralytics.YOLO, so no weights or GPU are needed.

Run: python tests/test_reference_ranking.py
"""
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not ok else ""))


class StubBoxes:
    def __init__(self, rows):
        self.xyxy = torch.tensor([r[2] for r in rows], dtype=torch.float32).reshape(-1, 4)
        self.conf = torch.tensor([r[1] for r in rows])

    def __len__(self):
        return len(self.conf)


class StubYOLO:
    task = "segment"
    names = {0: "card", 1: "a4"}
    found = []  # (class, confidence, box)

    def __init__(self, weights):
        pass

    def predict(self, image, conf, classes, verbose):
        rows = [r for r in self.found if r[0] in classes and r[1] >= conf]
        corners = [np.array([[a, b], [c, b], [c, d], [a, d]], np.float32) for _, _, (a, b, c, d) in rows]
        return [types.SimpleNamespace(boxes=StubBoxes(rows), masks=types.SimpleNamespace(xy=corners) if rows else None)]


sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=StubYOLO)
from src.models.reference_detector import ReferenceDetector  # noqa: E402

image = np.zeros((200, 200, 3), dtype=np.uint8)


def detect(*found):
    StubYOLO.found = list(found)
    return ReferenceDetector("stub.pt").detect(image)


sheet = detect((1, 0.7, (10, 10, 52, 70)))
check("a sheet is found, with its outline and box", sheet.class_name == "a4" and sheet.bbox == (10, 10, 52, 70) and sheet.mask[40, 30] == 1)
check("a card alone is no reference", detect((0, 0.96, (10, 10, 95, 64))) is None)
picked = detect((0, 0.96, (10, 10, 95, 64)), (1, 0.7, (100, 10, 190, 140)))
check("a more confident card does not hide the sheet", picked is not None and picked.bbox == (100, 10, 190, 140))
picked = detect((1, 0.7, (10, 10, 180, 180)), (1, 0.9, (100, 100, 142, 160)))
check("the most confident sheet wins", picked.bbox == (100, 100, 142, 160), str(picked.bbox))
check("a sheet under 0.6 is not used", detect((1, 0.5, (10, 10, 52, 70))) is None)
StubYOLO.names = {0: "card", 1: "coin"}
try:
    ReferenceDetector("stub.pt")
    check("a weight that knows no sheet is refused", False)
except ValueError:
    check("a weight that knows no sheet is refused", True)

print()
print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
