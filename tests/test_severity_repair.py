"""Pothole class (Bina Marga Pd 01-2016-B), repair method (UPR.02.1 1992) and cost.

Sources: Bina Marga Pd 01-2016-B (Tabel 3 and 9.15.2 b), Bina Marga UPR.02.1 1992 (P5/P6),
and Perbup Gresik 38/2024 (SHSPK Kabupaten Gresik 2025, item 8.1.02.03.04.0003).
"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.severity import SeverityClassifier
from src.core.repair_advisor import RepairAdvisor, cold_mix_kg, method_code, patch_rectangle_cm

results = []


def check(name, condition, detail=""):
    results.append((name, bool(condition), detail))


def area_for(diameter_mm):
    """Area in cm² of a circle `diameter_mm` across."""
    return math.pi * (diameter_mm / 20.0) ** 2


classifier = SeverityClassifier()


def level(depth_mm, diameter_mm):
    return classifier.classify(depth_mm / 10.0, area_for(diameter_mm)).level


# ── Tabel 3: maximum depth x average diameter ────────────────────────────────
TABLE = {
    20: ("LOW", "LOW", "MEDIUM"),      # 13 to 25 mm
    40: ("LOW", "MEDIUM", "HIGH"),     # over 25 to 50 mm
    60: ("MEDIUM", "MEDIUM", "HIGH"),  # over 50 mm
}
for depth, row in TABLE.items():
    for diameter, expected in zip((150, 300, 600), row):
        got = level(depth, diameter)
        check(f"Tabel 3: {depth} mm deep, {diameter} mm across is {expected}",
              got == expected, f"got {got}")

# Band edges: each band includes its upper edge.
for depth, diameter, expected in [
    (25, 300, "LOW"), (25.5, 300, "MEDIUM"),
    (50, 300, "MEDIUM"), (50.5, 150, "MEDIUM"), (50, 150, "LOW"),
    (40, 200, "LOW"), (40, 200.5, "MEDIUM"),
    (40, 450, "MEDIUM"), (40, 450.5, "HIGH"),
    (13, 100, "LOW"), (20, 750, "MEDIUM"),
]:
    got = level(depth, diameter)
    check(f"band edge: {depth} mm deep, {diameter} mm across is {expected}",
          got == expected, f"got {got}")

# ── Outside the table ────────────────────────────────────────────────────────
for depth, diameter, why in [(12.5, 300, "under 13 mm deep"),
                             (0, 300, "no depth measured"),
                             (30, 95, "under 100 mm across")]:
    result = classifier.classify(depth / 10.0, area_for(diameter))
    check(f"{why} is UNRATED", result.level == "UNRATED", f"got {result.level}")
    check(f"{why} says why it is not rated", result.description != "")

nan = classifier.classify(float("nan"), area_for(300))
check("a NaN depth is UNRATED, not HIGH", nan.level == "UNRATED", f"got {nan.level}")

# ── Over 750 mm: 9.15.2 b, counted as 0.5 m² equivalent holes ────────────────
big = classifier.classify(2.0, area_for(1000))
check("over 750 mm and 25 mm deep or less is MEDIUM", big.level == "MEDIUM",
      f"got {big.level}")
check("over 750 mm and deeper than 25 mm is HIGH", level(30, 1000) == "HIGH")
check("over 750 mm counts area / 0.5 m² equivalent holes",
      abs(big.equivalent_holes - area_for(1000) / 1e4 / 0.5) < 1e-9,
      f"got {big.equivalent_holes}")
check("a hole in the table counts as one", classifier.classify(4.0, area_for(300))
      .equivalent_holes == 1)
check("over 750 mm names clause 9.15.2 b", "9.15.2 b" in big.basis, big.basis)

# ── What the result carries ──────────────────────────────────────────────────
r = classifier.classify(4.0, area_for(300))
check("diameter is the equal-area circle", abs(r.diameter_mm - 300) < 0.1,
      f"got {r.diameter_mm}")
check("depth is reported in mm", abs(r.max_depth_mm - 40) < 1e-9)
check("the Indonesian class name is carried", r.label_id == "Sedang", r.label_id)
check("the basis names Pd 01-2016-B", "Pd 01-2016-B" in r.basis, r.basis)
check("the old 1-10 score is gone", not hasattr(r, "score"))

# ── Patch rectangle ──────────────────────────────────────────────────────────
# 40 x 25 px at 10 px per cm² (0.3162 cm per px) is 12.65 x 7.91 cm, 100 cm².
mask = np.zeros((100, 100), dtype=np.uint8)
mask[10:50, 30:55] = 1
length, width = patch_rectangle_cm(mask, 100.0)
check("an upright hole's rectangle has its own sides",
      abs(length - 40 * 0.1 ** 0.5) < 1e-6 and abs(width - 25 * 0.1 ** 0.5) < 1e-6,
      f"got {length:.4f} x {width:.4f}")
length, width = patch_rectangle_cm(mask, 100.0, margin_cm=10)
check("the margin is added on every side",
      abs(length - (40 * 0.1 ** 0.5 + 20)) < 1e-6
      and abs(width - (25 * 0.1 ** 0.5 + 20)) < 1e-6, f"got {length:.4f} x {width:.4f}")

# A rectangle turned 45° fits its own rectangle, not the much larger upright box.
tilted = np.zeros((200, 200), dtype=np.uint8)
box = cv2.boxPoints(((100, 100), (100, 40), 45)).astype(np.int32)
cv2.fillPoly(tilted, [box], 1)
pixels = int(tilted.sum())
length, width = patch_rectangle_cm(tilted, float(pixels))  # 1 px = 1 cm²
check("a turned hole's rectangle follows the hole, not the upright box",
      length * width < 1.15 * pixels, f"rectangle {length * width:.0f}, hole {pixels}")
check("an empty mask gives no rectangle, not an error",
      patch_rectangle_cm(np.zeros((10, 10), dtype=np.uint8), 0.0) == (0.0, 0.0))

# ── Repair method and cost ───────────────────────────────────────────────────
RATE = 512_000
advisor = RepairAdvisor(rate_per_m2_idr=RATE, rate_source="Perbup Gresik 38/2024")

deep = advisor.recommend(100.0, mask)
check("under 20 mm is P6 levelling", method_code(1.9) == "P6")
check("20 mm and deeper is P5 patching", method_code(2.0) == "P5")
check("the patch is the hole's rectangle in m²", abs(deep.patch_area_m2 - 0.01) < 1e-9,
      f"got {deep.patch_area_m2}")
check("cost is the patch area times the rate", deep.total_cost_idr == 5120,
      f"got {deep.total_cost_idr}")
check("the rate and its source travel with the cost",
      deep.rate_per_m2_idr == RATE and "Gresik" in deep.rate_source)

wide = RepairAdvisor(rate_per_m2_idr=RATE, patch_margin_cm=10).recommend(100.0, mask)
check("a margin makes the patch and the cost larger",
      wide.total_cost_idr > deep.total_cost_idr, f"got {wide.total_cost_idr}")

concrete = advisor.recommend(100.0, mask, surface_type="concrete")
check("the asphalt rate is not used for concrete", concrete.total_cost_idr is None,
      f"got {concrete.total_cost_idr}")
check("an unpriced hole says why", "asphalt" in concrete.notes, concrete.notes)

no_rate = RepairAdvisor().recommend(100.0, mask)
check("without a configured rate there is no cost", no_rate.total_cost_idr is None)
check("cold-mix quantity follows the volume", abs(cold_mix_kg(300) - 300 * 0.0021 * 1.25) < 1e-9)

# ── Report ───────────────────────────────────────────────────────────────────
failed = [r for r in results if not r[1]]
for name, ok, detail in results:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not ok else ""))
print(f"\n{len(results) - len(failed)}/{len(results)} passed")
sys.exit(1 if failed else 0)
