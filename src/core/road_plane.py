"""The road plane from the reference object, and areas on it.

The four corners of the A4 sheet, through solvePnP, give the road's tilt and
distance, and with them where every pixel lies on the road.

The depth model is the plane's second opinion. Its raw output is s / Z + t, with s and t
unknown and different in every photo, and on a flat road 1/Z is affine in the pixel
coordinates, 1/Z = a*u + b*v + c. So the model's slope over the road must point the way the
plane's (a, b) does; where it does not, the corners or the road are wrong.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from src.core.calibration import Calibrator

# Below this tilt the road barely changes depth across the frame, so its slope says
# little, and counting pixels is close enough. About 12 degrees; picked, not tuned.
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

    A shape whose four-point outline covers much less than the mask is not a rectangle and
    gives None.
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
    """The road plane from the A4 sheet's corners, or None for a bad fit.

    The principal point is taken as the photo's centre, which phones keep close to.
    """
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


def on_road_cm(plane: RoadPlane, u: np.ndarray, v: np.ndarray) -> Optional[np.ndarray]:
    """Where photo points lie on the road, in cm: (N, 2), right and towards the viewer.
    None when any of them is at or above the horizon, where no road is seen."""
    ray = np.stack([(u - plane.cx) / plane.focal_px, (v - plane.cy) / plane.focal_px,
                    np.ones(len(u))], axis=1).astype(np.float64)
    along = ray @ plane.normal
    if along.min() <= 1e-3:
        return None
    right = np.cross([0.0, 1.0, 0.0], plane.normal)
    right /= np.linalg.norm(right)
    spot = ray * (plane.distance / along)[:, None] * 100
    return np.stack([spot @ right, spot @ np.cross(plane.normal, right)], axis=1)


def _road_per_pixel(plane: RoadPlane, mask: np.ndarray) -> Optional[float]:
    """The road a mask covers, in units that cancel in a ratio of two masks of one photo.

    A pixel's patch of road grows with the cube of 1 / (ray . normal): farther away, and
    seen at a flatter angle.
    """
    v, u = np.nonzero(mask)
    along = ((u - plane.cx) / plane.focal_px * plane.normal[0]
             + (v - plane.cy) / plane.focal_px * plane.normal[1] + plane.normal[2])
    return float(np.sum(along ** -3.0)) if len(u) and along.min() > 1e-3 else None


def distance_m(plane: RoadPlane, mask: np.ndarray) -> Optional[float]:
    """How far the camera is from the middle of a mask on the road, in metres. None for an
    empty mask or one centred at or above the horizon."""
    v, u = np.nonzero(mask)
    if not len(u):
        return None
    ray = np.array([(u.mean() - plane.cx) / plane.focal_px, (v.mean() - plane.cy) / plane.focal_px, 1.0])
    along = float(ray @ plane.normal)
    return None if along <= 1e-3 else float(np.linalg.norm(ray) * plane.distance / along)


def area_cm2(plane: RoadPlane, mask: np.ndarray, reference_mask: np.ndarray,
             reference_cm2: float) -> Optional[float]:
    """A mask's area on the road, scaled so that the reference measures its real area.

    Dividing pixel counts, as before 2026-12-20, holds only where hole and sheet are equally
    far from the camera. None for a mask that reaches the horizon.
    """
    hole, sheet = _road_per_pixel(plane, mask), _road_per_pixel(plane, reference_mask)
    return None if not hole or not sheet else hole / sheet * reference_cm2


def rectangle_cm(plane: RoadPlane, mask: np.ndarray, reference_mask: np.ndarray,
                 reference_cm2: float) -> Optional[Tuple[float, float]]:
    """Sides (long, short) in cm of the smallest rectangle on the road around a mask."""
    area = area_cm2(plane, mask, reference_mask, reference_cm2)
    if area is None:
        return None
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    edge = np.concatenate(contours).reshape(-1, 2).astype(np.float64)
    # A contour runs through pixel centres; half a pixel outwards covers their full extent.
    edge = np.concatenate([edge + [dx, dy] for dx in (-0.5, 0.5) for dy in (-0.5, 0.5)])
    spots = on_road_cm(plane, edge[:, 0], edge[:, 1])
    if spots is None:
        return None
    _, (a, b), _ = cv2.minAreaRect(spots.astype(np.float32))
    # The plane's own distance and the reference's area differ a little; the area rules.
    sheet = _road_per_pixel(plane, reference_mask) * (plane.distance * 100 / plane.focal_px) ** 2
    fit = (reference_cm2 / sheet) ** 0.5
    return max(a, b) * fit, min(a, b) * fit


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


def is_straight_down(plane: RoadPlane) -> bool:
    """Whether the camera looks almost straight down at the road."""
    return bool(np.hypot(plane.normal[0], plane.normal[1]) < MIN_SIN_TILT)


def slope_agrees(raw: np.ndarray, road: np.ndarray, plane: RoadPlane) -> bool:
    """Whether the depth model sees the road slope the way the plane does.

    False when the camera looks almost straight down, where the slope says nothing.
    """
    if is_straight_down(plane):
        return False
    vv, uu = np.nonzero(road)
    if len(uu) < 50:
        return False
    step = max(1, len(uu) // 20000)
    uu, vv = uu[::step].astype(np.float64), vv[::step].astype(np.float64)
    design = np.stack([uu, vv, np.ones_like(uu)], axis=1)
    alpha, beta, _ = np.linalg.lstsq(design, raw[vv.astype(int), uu.astype(int)],
                                     rcond=None)[0]
    a, b = plane.slope
    model_norm, plane_norm = np.hypot(alpha, beta), np.hypot(a, b)
    return bool(model_norm > 1e-9 and (alpha * a + beta * b) / (model_norm * plane_norm) >= MIN_AGREEMENT)
