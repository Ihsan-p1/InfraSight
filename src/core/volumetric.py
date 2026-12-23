"""Volume of a hole from its outline's area and its deepest point, measured with a ruler.

The photo gives the outline only. Until 2026-12-20 this module also read a depth from the depth
model, against the median of the road around the hole; the road's slope stayed in it, so the
camera's tilt read as depth (tests/test_no_photo_depth.py has the case).
"""
# How much of area x deepest point a hole fills: the median over 1005 holes of PothRGBD, whose
# depth sensor gives the true volume. As a test, the same median taken from the earlier half of the photos
# alone (also 0.58) was tried on the later half (515 holes): off by a median 12 %, 9 in 10 under 44 %.
FILLED_SHARE = 0.58


def volume_cm3(area_cm2: float, deepest_cm: float) -> float:
    return area_cm2 * deepest_cm * FILLED_SHARE
