"""Verification test for the pixel-to-cm conversion and the volume of a measured hole.

Run: python tests/test_volumetric_calibration.py
"""
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.calibration import Calibrator
from src.core.volumetric import volume_cm3

results = []


def check(name, condition, detail=""):
    results.append((name, bool(condition), detail))


# 6237 reference pixels over the sheet's 623.7 cm² give exactly 10 pixels per cm².
ref = np.zeros((200, 200), dtype=np.uint8)
ref[10:109, 10:73] = 1  # 99 x 63 = 6237 px
empty = np.zeros((200, 200), dtype=np.uint8)

# ── Volume ────────────────────────────────────────────────────────────────────
check("a hole fills 0.58 of its area times its deepest point", abs(volume_cm3(1000, 5) - 2900) < 1e-6, str(volume_cm3(1000, 5)))
check("a hole with no depth has no volume", volume_cm3(1000, 0) == 0)

# ── Calibration ───────────────────────────────────────────────────────────────
for other in ("card", "coin_rp500", "brick"):
    try:
        Calibrator.get_reference_specs(other)
        check(f"{other} is no reference", False, "no error raised")
    except ValueError:
        check(f"{other} is no reference", True)

px_per_cm2 = Calibrator.calculate_pixels_per_cm2(ref, "a4_paper")
check("6237 reference pixels give 10 pixels per cm²",
      abs(px_per_cm2 - 10.0) < 1e-6, f"got {px_per_cm2:.6f}")
check("2000 pixels convert back to 200 cm²",
      abs(Calibrator.pixels_to_cm2(2000, px_per_cm2) - 200.0) < 1e-6)

try:
    Calibrator.calculate_pixels_per_cm2(empty, "a4_paper")
    check("an empty reference mask is rejected", False, "no error raised")
except ValueError:
    check("an empty reference mask is rejected", True)

# An A4 sheet is 21 x 29.7 cm, ISO 216.
check("an A4 sheet scales by 623.7 cm²",
      abs(Calibrator.get_reference_specs("a4_paper")["area_cm2"] - 623.7) < 1e-6)

# ── Camera distance ───────────────────────────────────────────────────────────
# A 300 x 400 photo has a 500 px diagonal; at 43.27 mm (the full-frame diagonal) the
# focal length is also 500 px. The sheet covers 10 px per cm², 3.162 px per cm, so it
# sits 500 / 3.162 = 158.1 cm from the camera.
sheet_10 = np.zeros((300, 400), dtype=np.uint8)
sheet_10[10:109, 10:73] = 1  # 6237 px over 623.7 cm²
distance = Calibrator.camera_distance_m(sheet_10, "a4_paper", (300, 400), 43.27)
check("camera distance comes from the reference's size and the focal length",
      abs(distance - 1.5811) < 1e-3, f"got {distance:.4f} m")
check("a longer lens puts the same reference farther away",
      Calibrator.camera_distance_m(sheet_10, "a4_paper", (300, 400), 86.54) > distance)
check("the default lens when EXIF is missing is 26 mm",
      Calibrator.DEFAULT_FOCAL_35MM == 26.0, f"got {Calibrator.DEFAULT_FOCAL_35MM}")

# ── Report ────────────────────────────────────────────────────────────────────
failed = [r for r in results if not r[1]]

for name, ok, detail in results:
    tag = "PASS" if ok else "FAIL"
    line = f"[{tag}] {name}"
    if detail and not ok:
        line += f"  ({detail})"
    print(line)

print()
print(f"{len(results) - len(failed)}/{len(results)} passed")
sys.exit(1 if failed else 0)
