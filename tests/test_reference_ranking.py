"""Verification test: which reference ReferenceDetector picks when it finds several.

On the real coin test photos one photo held a coin at 0.88 and a false card at 0.70.
Ranking by kind first (A4 > card > coin) picked the card, and scaled the photo by an
object 8x the coin's area. A false reference costs 8x or more; picking a real but
smaller one costs a little relative error. So confidence ranks first, area second.

Runs with a stub in place of ultralytics.YOLO, so no weights or GPU are needed.

Run: python tests/test_reference_ranking.py
"""
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

detections = []


class StubBoxes:
    def __init__(self):
        self.xyxy = torch.tensor([d[2] for d in detections], dtype=torch.float32)
        self.cls = torch.tensor([d[0] for d in detections])
        self.conf = torch.tensor([d[1] for d in detections])

    def __len__(self):
        return len(detections)


class StubResult:
    def __init__(self):
        self.boxes = StubBoxes()
        self.masks = None


class StubYOLO:
    task = "detect"
    names = {0: "card", 1: "coin", 2: "a4"}

    def __init__(self, weights):
        pass

    def predict(self, image, **kwargs):
        return [StubResult()]


sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=StubYOLO)
from src.models.reference_detector import ReferenceDetector  # noqa: E402

results = []
detector = ReferenceDetector("stub.pt", conf_threshold=0.6)
image = np.zeros((200, 200, 3), dtype=np.uint8)

detections[:] = [(1, 0.88, (10, 10, 30, 30)), (1, 0.74, (50, 50, 68, 68)),
                 (0, 0.70, (100, 100, 185, 154))]
picked = detector.detect(image)
results.append(("a coin at 0.88 beats a card at 0.70", picked.class_name == "coin",
                f"got {picked.class_name} at {picked.confidence:.2f}"))

detections[:] = [(0, 0.80, (10, 10, 95, 64)), (2, 0.80, (100, 10, 190, 140))]
picked = detector.detect(image)
results.append(("at equal confidence the larger reference wins", picked.class_name == "a4",
                f"got {picked.class_name}"))

failed = [r for r in results if not r[1]]
for name, ok, detail in results:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if not ok else ""))
print()
print(f"{len(results) - len(failed)}/{len(results)} passed")
sys.exit(1 if failed else 0)
