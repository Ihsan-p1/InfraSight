"""The road plane from the reference object, and the depth model's scale from it.

Depth Anything's raw output is s / Z + t, with s and t unknown and different in every
photo. A hole's depth is Z^2 x (difference in raw output) / s, so s is what is needed.

On a flat road 1/Z is affine in the pixel coordinates, 1/Z = a*u + b*v + c, and the
slope (a, b) is set by the camera's tilt, its height and the focal length. The four
corners of an A4 sheet or a card, through solvePnP, give all three. The model's own
slope over the same road is s * (a, b), so dividing one by the other gives s.

On PothRGBD, with the road plane taken from the depth sensor, this scale gave a median
depth error of 1.6 cm against 1.9 cm for one global constant, and 2.4 against 3.5 cm on
the most tilted third of photos. Taking the plane from the reference instead has no
ground truth to be checked against yet.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from src.core.calibration import Calibrator

# Below this tilt the road barely changes depth across the frame, so its slope says
# little about the model's scale. ponytail: about 12 degrees, picked, not tuned.
MIN_SIN_TILT = 0.2
# The model's slope must point roughly the way the plane's does (cosine of the angle
# between them). A low value means the fitted region is not flat road. Picked, not tuned.
MIN_AGREEMENT = 0.5


@dataclass
class RoadPlane:
    """The road in camera coordinates: unit normal, distance from the camera in metres."""
    normal: np.ndarray
    distance: float
    focal_px: float
    cx: float
    cy: float

    def inverse_depth_at(self, u: float, v: float) -> float:
        nx, ny, nz = self.normal
        return (nx * (u - self.cx) / self.focal_px + ny * (v - self.cy) / self.focal_px
                + nz) / self.distance

    def depth_at(self, u: float, v: float) -> float:
        """Distance along the optical axis to the road under pixel (u, v), in metres."""
        return 1.0 / self.inverse_depth_at(u, v)

    @property
    def slope(self) -> Tuple[float, float]:
        """d(1/Z)/du and d(1/Z)/dv, in 1/m per pixel."""
        return (self.normal[0] / (self.focal_px * self.distance),
                self.normal[1] / (self.focal_px * self.distance))


def reference_corners(mask: np.ndarray) -> Optional[np.ndarray]:
    """The four corners of a rectangular reference, clockwise from the top-left, or None.

    A shape whose four-point outline covers much less than the mask, such as a coin,
    is not a rectangle and gives None.
    """
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if area < 20:
        return None
    for fraction in (0.01, 0.02, 0.03, 0.05, 0.08):
        approx = cv2.approxPolyDP(contour, fraction * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            if abs(cv2.contourArea(approx) / area - 1) > 0.1:
                return None
            points = approx.reshape(4, 2).astype(np.float32)
            start = int(np.argmin(points.sum(axis=1)))
            points = np.roll(points, -start, axis=0)
            # Clockwise in image coordinates (y down) means a positive signed area.
            x, y = points[:, 0], points[:, 1]
            if np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y) < 0:
                points = np.concatenate([points[:1], points[1:][::-1]])
            return points
    return None


def plane_from_reference(mask: np.ndarray, ref_type: str, image_shape: Tuple[int, int],
                         focal_35mm: float) -> Optional[RoadPlane]:
    """The road plane from a card's or A4 sheet's corners, or None for a coin or a bad fit.

    The principal point is taken as the photo's centre, which phones keep close to.
    """
    if ref_type not in ("card", "a4_paper"):
        return None
    corners = reference_corners(mask)
    if corners is None:
        return None
    specs = Calibrator.get_reference_specs(ref_type)
    w_m, h_m = specs["width"] / 100.0, specs["height"] / 100.0
    height, width = image_shape
    focal_px = focal_35mm / Calibrator.FULL_FRAME_DIAGONAL_MM * np.hypot(width, height)
    cx, cy = width / 2.0, height / 2.0
    camera = np.array([[focal_px, 0, cx], [0, focal_px, cy], [0, 0, 1]], dtype=np.float64)
    target = np.array([[0, 0, 0], [w_m, 0, 0], [w_m, h_m, 0], [0, h_m, 0]], np.float64)

    best = None
    # Which image corner is the sheet's first corner is unknown: try all four.
    for shift in range(4):
        image_points = np.roll(corners, -shift, axis=0).astype(np.float64)
        ok, rvecs, tvecs, errors = cv2.solvePnPGeneric(
            target, image_points, camera, None, flags=cv2.SOLVEPNP_IPPE)
        for rvec, tvec, error in zip(rvecs, tvecs, np.ravel(errors) if ok else []):
            if tvec[2, 0] <= 0:
                continue
            if best is None or error < best[0]:
                best = (error, rvec, tvec)
    if best is None:
        return None
    _, rvec, tvec = best
    normal = cv2.Rodrigues(rvec)[0][:, 2]
    distance = float(normal.dot(tvec.ravel()))
    if distance < 0:
        normal, distance = -normal, -distance
    if distance <= 0:
        return None
    return RoadPlane(normal, distance, float(focal_px), cx, cy)


def road_region(shape: Tuple[int, int], boxes, exclude: np.ndarray) -> np.ndarray:
    """Road near the potholes and the reference: the box around them all, grown by a
    quarter of its longer side, less `exclude`. The whole frame would take in sky and
    kerbs in a photo taken from a distance."""
    x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    margin = int(0.25 * max(x2 - x1, y2 - y1))
    region = np.zeros(shape, bool)
    region[max(0, int(y1) - margin):int(y2) + margin,
           max(0, int(x1) - margin):int(x2) + margin] = True
    return region & (exclude == 0)


def depth_scale(raw: np.ndarray, road: np.ndarray, plane: RoadPlane) -> Optional[float]:
    """The model's scale s (raw units per 1/m) from its slope over the road, or None.

    None when the camera looks almost straight down, when the model's slope disagrees
    with the plane's, or when it comes out zero or negative.
    """
    if np.hypot(plane.normal[0], plane.normal[1]) < MIN_SIN_TILT:
        return None
    vv, uu = np.nonzero(road)
    if len(uu) < 50:
        return None
    step = max(1, len(uu) // 20000)
    uu, vv = uu[::step].astype(np.float64), vv[::step].astype(np.float64)
    design = np.stack([uu, vv, np.ones_like(uu)], axis=1)
    alpha, beta, _ = np.linalg.lstsq(design, raw[vv.astype(int), uu.astype(int)],
                                     rcond=None)[0]
    a, b = plane.slope
    model_norm, plane_norm = np.hypot(alpha, beta), np.hypot(a, b)
    if model_norm == 0 or (alpha * a + beta * b) / (model_norm * plane_norm) < MIN_AGREEMENT:
        return None
    s = (alpha * a + beta * b) / (plane_norm ** 2)
    return float(s) if s > 0 else None
