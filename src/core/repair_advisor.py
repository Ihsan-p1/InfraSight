"""
Repair Advisor: repair method, patch size and cost for one pothole.

- Method: Bina Marga "Petunjuk Praktis Pemeliharaan Rutin Jalan", UPR. 02.1 (1992),
  A1.8: holes under 20 mm deep get P6 Perataan (levelling), deeper ones P5
  Penambalan lubang (patching). The depth is a person's ruler reading, so this is a function
  of its own (`method_code`), apart from what the photo gives.
- Patch: P5 marks a rectangle around the hole. The guide gives no margin width, so it
  is a setting (`patch_margin_cm`, default 0: the hole's own rectangle).
- Cost: patch area (m²) x a regional unit rate per m² for asphalt roads, with its
  regulation named. No national price exists; each region sets its own SHSPK/HSPK.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from src.utils.logger import setup_logger

logger = setup_logger("RepairAdvisor")

# A1.8: under 20 mm is levelling, 20 mm and deeper is patching.
PATCH_FROM_DEPTH_MM = 20.0
# Fill quantity only; the rate per m² already covers material. Density in kg per cm³ and
# compaction, neither from a cited source.
COLD_MIX_KG_PER_CM3 = 0.0021 * 1.25


def method_code(deepest_cm: float) -> str:
    """"P5" (patching) or "P6" (levelling)."""
    return "P5" if deepest_cm * 10.0 >= PATCH_FROM_DEPTH_MM else "P6"


def cold_mix_kg(volume_cm3: float) -> float:
    return volume_cm3 * COLD_MIX_KG_PER_CM3


@dataclass
class RepairRecommendation:
    """Patch and cost for one hole."""
    patch_length_cm: float
    patch_width_cm: float
    patch_area_m2: float
    rate_per_m2_idr: Optional[float]  # None when no rate applies
    rate_source: str                  # regulation and year of the rate
    total_cost_idr: Optional[float]   # None when the hole cannot be priced
    notes: str


def patch_rectangle_cm(mask: np.ndarray, area_cm2: float,
                       margin_cm: float = 0.0) -> Tuple[float, float]:
    """Sides (long, short) in cm of the smallest rectangle around the hole's outline.

    The scale is the one the area was measured with: cm per pixel = sqrt(area / pixels).
    `margin_cm` is added on every side.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0 or area_cm2 <= 0:
        return 0.0, 0.0
    points = np.column_stack([xs, ys]).astype(np.float32)
    _, (w, h), _ = cv2.minAreaRect(points)
    # minAreaRect runs through pixel centres; one more pixel covers their full extent.
    cm_per_px = (area_cm2 / len(xs)) ** 0.5
    sides = sorted(((w + 1) * cm_per_px, (h + 1) * cm_per_px), reverse=True)
    return sides[0] + 2 * margin_cm, sides[1] + 2 * margin_cm


class RepairAdvisor:
    """Patch size, and cost by a regional rate per m²."""

    def __init__(self, rate_per_m2_idr: Optional[float] = None, rate_source: str = "",
                 patch_margin_cm: float = 0.0):
        """
        Args:
            rate_per_m2_idr: unit rate for patching an asphalt road, per m². None means
                no cost is given.
            rate_source: the regulation, region and year the rate comes from.
            patch_margin_cm: sound pavement taken in around the hole, per side.
        """
        self.rate_per_m2_idr = rate_per_m2_idr
        self.rate_source = rate_source
        self.patch_margin_cm = patch_margin_cm

    def recommend(
        self,
        area_cm2: float,
        mask: np.ndarray,
        surface_type: str = 'asphalt',
        patch_cm: Optional[Tuple[float, float]] = None,
    ) -> RepairRecommendation:
        """
        Args:
            area_cm2: outline area in cm².
            mask: the hole's outline in image pixels, for the patch rectangle.
            surface_type: 'asphalt', 'concrete' or 'paving'.
            patch_cm: the patch rectangle's sides on the road plane, when the caller knows
                them (src/core/road_plane.py); otherwise they are read from the mask's pixels.
        """
        if patch_cm is None:
            length, width = patch_rectangle_cm(mask, area_cm2, self.patch_margin_cm)
        else:
            length, width = (side + 2 * self.patch_margin_cm for side in patch_cm)
        patch_area_m2 = length * width / 1e4

        notes = []
        rate = self.rate_per_m2_idr
        if rate is None:
            notes.append("No unit rate configured, so no cost.")
        elif surface_type != 'asphalt':
            notes.append(f"The configured rate is for asphalt roads; this surface reads as "
                         f"{surface_type}, so no cost.")
            rate = None
        total = round(patch_area_m2 * rate) if rate is not None else None

        return RepairRecommendation(
            patch_length_cm=length,
            patch_width_cm=width,
            patch_area_m2=patch_area_m2,
            rate_per_m2_idr=rate,
            rate_source=self.rate_source if rate is not None else "",
            total_cost_idr=total,
            notes=" ".join(notes),
        )
