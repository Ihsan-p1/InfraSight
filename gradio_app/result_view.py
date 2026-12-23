"""An analysis as the page data the approved desktop view reads.

The keys match the schema that gradio_app/view.py and the stored sample index
(gradio_app/samples/index.json) use, so a live result and a stored sample render the same way.
Numbers stay raw; the view formats them. No depth, class or volume is here:
they come from the depth a person types, worked out in the view.
"""
import math
import re
from typing import Optional

import cv2
import numpy as np

from gradio_app.photo import Photo
from src.core import road_plane
from src.core.calibration import Calibrator
from src.core.severity import diameter_mm

NOTED_BY_HAND = " (dicatat manual)"


def to_view(result, photo: Photo, name: str, note: Optional[str] = None,
            max_distance_m: float = 1.5) -> dict:
    """Page data for one photo. `max_distance_m` is the pipeline's
    `max_camera_distance_m`; `note` is a sample's hand-written note, never the pipeline's."""
    height, width = photo.rgb.shape[:2]
    view = dict(name=name, box=[0, 0, width, height], holes=[], rated=False,
                exif=bool(photo.focal_35mm), focal=photo.focal_35mm or Calibrator.DEFAULT_FOCAL_35MM,
                maxDist=max_distance_m, dist=None, ref=None, corners=False,
                note=note + NOTED_BY_HAND if note else None)
    if result is None:
        return dict(view, state="none")

    view.update(dist=result.camera_distance_m, ref=_reference_shape(result.reference_mask),
                corners=result.area_source == "road_plane")
    if not result.scaled:
        found = [dict(n=i, d=_outline(m), bbox=_bbox(m))
                 for i, m in enumerate(result.pothole_masks, 1) if m.any()]
        return dict(view, state="refused", reason=result.unscaled_reason,
                    reasonCode=result.unscaled_code, found=found)

    rated = (
        result.camera_distance_m <= max_distance_m
        and (result.area_source == "road_plane" or result.straight_down)
    )
    view.update(state="measured", rated=rated,
                holes=[_hole(i, p, max_distance_m if rated else None) for i, p in enumerate(result.potholes, 1)])
    return view


def points(d: str) -> np.ndarray:
    """An SVG path of this module ("M x yL x y…Z") as a contour."""
    return np.array(re.findall(r"(-?\d+) (-?\d+)", d), dtype=np.int32).reshape(-1, 1, 2)


# Where a number may sit around its hole, best first.
AROUND = [(-1, -1), (1, -1), (0, -1), (-1, 0), (1, 0), (-1, 1), (1, 1), (0, 1)]


def discs(view: dict) -> dict:
    """Centre and radius of each mark's number disc, {n: (cx, cy, r)}, beside its own outline.

    A disc touches the outline it names. It takes the first place around it that covers no
    other hole, disc or reference and is clearly nearest to its own hole; failing that, the
    least bad one. The radius follows the side that limits the photo on the page, so the
    number reads the same size on every photo shape. The page and the downloaded copy
    (measure.lined) both use it."""
    x, y, w, h = view["box"]
    r = max(w * 0.0118, h * 0.0214)
    shapes = {m["n"]: points(m["d"]) for m in view["holes"] + view.get("found", [])}
    ref, placed = view.get("ref"), {}

    def gap(shape, c):
        return -cv2.pointPolygonTest(shape, c, True) - r

    for n, shape in shapes.items():
        best = None
        for rank, (ux, uy) in enumerate(AROUND):
            length = math.hypot(ux, uy)
            edge = shape.reshape(-1, 2)
            ax, ay = edge[np.argmax(edge @ np.array([ux, uy]))]
            cx = float(min(max(ax + ux / length * r * 1.2, x + r * 1.2), x + w - r * 1.2))
            cy = float(min(max(ay + uy / length * r * 1.2, y + r * 1.2), y + h - r * 1.2))
            own = max(0.0, gap(shape, (cx, cy)))
            others = [gap(s, (cx, cy)) for k, s in shapes.items() if k != n]
            bad = sum(g <= 2 for g in others) * 8 + sum(g < own + r for g in others) * 3
            bad += sum(math.hypot(cx - p[0], cy - p[1]) < 2.2 * r for p in placed.values()) * 8
            if ref:
                bad += (gap(points(ref["d"]), (cx, cy)) <= 0) * 4
            bad += (gap(shape, (cx, cy)) < -r) * 2  # pushed onto its own hole by the photo's edge
            if best is None or bad + rank * 0.1 < best[0]:
                best = (bad + rank * 0.1, (cx, cy, r))
        placed[n] = best[1]
    return placed


def _hole(n, pothole, limit_m):
    """`far` marks a hole past the limit in a photo whose sheet is within it."""
    rep, dist = pothole.repair, pothole.distance_m
    return dict(n=n, d=_outline(pothole.mask), bbox=_bbox(pothole.mask), area=pothole.area_cm2,
                dia=diameter_mm(pothole.area_cm2), len=rep.patch_length_cm, wid=rep.patch_width_cm,
                m2=rep.patch_area_m2,
                dist=dist, far=limit_m is not None and dist is not None and dist > limit_m)


def _reference_shape(mask):
    """The sheet's four corners, or its outline as detected."""
    if mask is None or not mask.any():
        return None
    corners = road_plane.reference_corners(mask)
    if corners is not None:
        return dict(d=_path(np.asarray(corners).tolist()))
    return dict(d=_outline(mask))


def _outline(mask) -> str:
    """The mask's outer edge as an SVG path, smoothed as on the approved page."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 0.8, True).reshape(-1, 2).tolist()
    step = 3 if len(points) > 24 else 1
    return _path(_chaikin([tuple(p) for p in points[::step]]))


def _chaikin(points, rounds=2):
    for _ in range(rounds):
        out = []
        for i, (ax, ay) in enumerate(points):
            bx, by = points[(i + 1) % len(points)]
            out += [(0.75 * ax + 0.25 * bx, 0.75 * ay + 0.25 * by),
                    (0.25 * ax + 0.75 * bx, 0.25 * ay + 0.75 * by)]
        points = out
    return points


def _path(points) -> str:
    return "M" + "L".join(f"{round(x)} {round(y)}" for x, y in points) + "Z"


def _bbox(mask):
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
