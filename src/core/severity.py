"""
Pothole class from Bina Marga Pd 01-2016-B, "Pedoman Penentuan Indeks Kondisi
Perkerasan (IKP)" (SE Menteri PUPR No. 19/SE/M/2016), section 9.15, based on ASTM
D6433-09.

- 9.15.2 a, Tabel 3: under 750 mm across, the class (Rendah, Sedang, Tinggi) comes from
  the maximum depth and the average diameter.
- 9.15.2 b: over 750 mm, the area in m² divided by 0.5 m² gives the number of
  equivalent holes; 25 mm deep or less is Sedang, deeper is Tinggi.

Assumptions, stated wherever the class is shown:
- The maximum depth is a person's ruler reading; the photo gives none.
- The pipeline measures an outline area, not a diameter. The average diameter is taken
  as the circle of the same area, d = 2 sqrt(A / pi).
- Tabel 3 starts at 13 mm deep and 100 mm across; a hole below either is not rated.
  The 13 mm floor is applied to holes over 750 mm as well, which 9.15.2 b does not say.
- Each band includes its upper edge (25 mm, 50 mm, 200 mm, 450 mm, 750 mm), as in
  ASTM D6433. Values are rounded to 0.1 mm before they are compared.
"""
from dataclasses import dataclass
import math

# Level codes keep the English names the rest of the code uses; label_id is the class
# as Pd 01-2016-B names it.
LABEL_ID = {"LOW": "Rendah", "MEDIUM": "Sedang", "HIGH": "Tinggi",
            "UNRATED": "Tidak dinilai"}
COLORS = {"LOW": "#4CAF50", "MEDIUM": "#FF9800", "HIGH": "#F44336",
          "UNRATED": "#9E9E9E"}
# Worst first when a photo holds several holes.
RANK = {"UNRATED": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}

# Tabel 3. Rows: depth up to 25, up to 50, over 50 mm. Columns: diameter up to 200,
# up to 450, up to 750 mm.
TABLE_3 = (
    ("LOW", "LOW", "MEDIUM"),
    ("LOW", "MEDIUM", "HIGH"),
    ("MEDIUM", "MEDIUM", "HIGH"),
)
MIN_DEPTH_MM = 13.0
MIN_DIAMETER_MM = 100.0
MAX_TABLE_DIAMETER_MM = 750.0
EQUIVALENT_HOLE_M2 = 0.5


@dataclass
class SeverityResult:
    """One hole's class under Pd 01-2016-B."""
    level: str              # LOW, MEDIUM, HIGH or UNRATED
    label_id: str           # Rendah, Sedang, Tinggi or Tidak dinilai
    color: str              # Hex color for visualization
    max_depth_mm: float
    diameter_mm: float      # equal-area circle
    equivalent_holes: float  # 1 in Tabel 3; area / 0.5 m² over 750 mm
    basis: str              # the clause the class comes from
    description: str        # how the class was reached, or why there is none


def diameter_mm(area_cm2: float) -> float:
    """Across the circle of the same area."""
    return round(2.0 * math.sqrt(max(0.0, area_cm2) / math.pi) * 10.0, 1)


def _band(value, edges):
    """Index of the first band whose upper edge holds `value`."""
    for index, edge in enumerate(edges):
        if value <= edge:
            return index
    return len(edges)


class SeverityClassifier:
    """Classify one pothole by Pd 01-2016-B section 9.15."""

    def classify(self, max_depth_cm: float, area_cm2: float) -> SeverityResult:
        """
        Args:
            max_depth_cm: maximum depth of the hole, in cm.
            area_cm2: outline area, in cm².
        """
        depth_mm = round(max(0.0, max_depth_cm) * 10.0, 1)
        across = diameter_mm(area_cm2)
        sizes = f"Max depth {depth_mm:.0f} mm, diameter {across:.0f} mm (equal-area circle)"

        def result(level, basis, why, equivalent=1.0):
            return SeverityResult(
                level=level, label_id=LABEL_ID[level], color=COLORS[level],
                max_depth_mm=depth_mm, diameter_mm=across,
                equivalent_holes=equivalent, basis=basis, description=f"{sizes}. {why}",
            )

        # Written as "not >=" so a NaN depth or diameter is unrated, not Tinggi.
        if not depth_mm >= MIN_DEPTH_MM:
            return result("UNRATED", "Pd 01-2016-B Tabel 3",
                          f"Under {MIN_DEPTH_MM:.0f} mm deep: below Tabel 3, not rated.")
        if not across >= MIN_DIAMETER_MM:
            return result("UNRATED", "Pd 01-2016-B Tabel 3",
                          f"Under {MIN_DIAMETER_MM:.0f} mm across: below Tabel 3, not rated.")

        if across > MAX_TABLE_DIAMETER_MM:
            equivalent = area_cm2 / 1e4 / EQUIVALENT_HOLE_M2
            level = "MEDIUM" if depth_mm <= 25.0 else "HIGH"
            return result(level, "Pd 01-2016-B 9.15.2 b",
                          f"Over 750 mm across: {equivalent:.1f} equivalent holes of 0.5 m², "
                          f"{LABEL_ID[level]}.", equivalent)

        row = _band(depth_mm, (25.0, 50.0))
        column = _band(across, (200.0, 450.0))
        level = TABLE_3[row][column]
        return result(level, "Pd 01-2016-B 9.15.2 a, Tabel 3",
                      f"Tabel 3 class {LABEL_ID[level]}.")
