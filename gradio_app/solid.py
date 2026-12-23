"""The 3D view's surfaces: each hole laid flat on the road plane, in real centimetres.

The plane under the A4 sheet turns every pixel of a hole into a point on the road, so
the outline, its size and the photo on it are to scale. Here a floor runs from 0 (the road) to
1 (the deepest point); the page gives it its depth in cm (view.py), from a person's ruler. The
floor's shape is an estimate, and the page says so: against PothRGBD's depth sensor the model's
relief alone followed the floor less well (correlation 0.55) than a plain bowl drawn from the
outline (0.68), so the floor is half of each.

The first 3D view (retired with Streamlit) fitted its depth axis and its box to every hole,
which is why they all looked the same. Nothing here is fitted to the picture.
"""
from pathlib import Path
from typing import Callable, List

import cv2
import numpy as np
from PIL import Image

from src.core import road_plane
from src.core.calibration import Calibrator

MAX_GRID = 160       # vertices along the longer side; WebGL's 16-bit indices allow about 250 x 250
MAX_TEXTURE = 640    # px along the longer side; the photo itself holds about 8 px per cm
ROAD_AROUND = 0.2    # road kept around the hole, as a share of its longer side
MIN_ROAD_CM = 4.0
MAX_EDGE_M = 3.0     # an outline point farther off than this is near the horizon, where a pixel spans decimetres


def surfaces(photo, result) -> List[dict]:
    """One dict per hole that can be drawn to scale: n, w, d (cm across and towards the
    viewer), step (cm per cell), floor (0 is the road, 1 the deepest point), inside, texture (RGB)."""
    if result is None or not result.scaled or result.area_source != "road_plane":
        return []
    plane = road_plane.plane_from_reference(result.reference_mask, result.reference_kind, photo.rgb.shape[:2],
                                            photo.focal_35mm or Calibrator.DEFAULT_FOCAL_35MM)
    if plane is None:
        return []
    out = []
    for n, hole in enumerate(result.potholes, 1):
        made = _surface(photo.rgb, hole.mask.astype(np.uint8), result.depth_raw, plane)
        if made is not None:
            out.append(dict(made, n=n))
    return out


def _surface(rgb, mask, depth, plane):
    normal, f = plane.normal, plane.focal_px
    right = np.cross([0.0, 1.0, 0.0], normal)
    right /= np.linalg.norm(right)
    near = np.cross(normal, right)  # along the road towards the viewer

    contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    edge = road_plane.on_road_cm(plane, *contour.reshape(-1, 2).astype(np.float64).T)
    if edge is None or np.hypot(np.hypot(*edge.T), plane.distance * 100).max() > MAX_EDGE_M * 100:
        return None
    a, b = edge.T
    pad = max(MIN_ROAD_CM, ROAD_AROUND * max(np.ptp(a), np.ptp(b)))
    a0, b0, w, d = a.min() - pad, b.min() - pad, np.ptp(a) + 2 * pad, np.ptp(b) + 2 * pad

    def look(cells):
        """Photo coordinates of a grid over the patch, `cells` along its longer side."""
        step = max(w, d) / (cells - 1)
        ga, gb = np.meshgrid(a0 + np.arange(round(w / step) + 1) * step, b0 + np.arange(round(d / step) + 1) * step)
        p = plane.distance * 100 * normal + ga[..., None] * right + gb[..., None] * near
        return step, (p[..., 0] / p[..., 2] * f + plane.cx).astype(np.float32), (p[..., 1] / p[..., 2] * f + plane.cy).astype(np.float32)

    step, gu, gv = look(MAX_GRID)
    soft = cv2.remap(mask.astype(np.float32), gu, gv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    inside = cv2.GaussianBlur(soft, (0, 0), 1.0) > 0.5  # an edge, not the photo's pixel steps
    if inside.sum() < 20 or inside.all():
        return None
    # A thread of the outline can come loose on the grid; the hole is the largest piece.
    _, part, stats, _ = cv2.connectedComponentsWithStats(inside.astype(np.uint8))
    inside = part == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    relief = cv2.remap(depth.astype(np.float32), gu, gv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    _, tu, tv = look(MAX_TEXTURE)
    return dict(w=float(w), d=float(d), step=float(step), inside=inside, floor=_floor(relief, inside),
                texture=cv2.remap(rgb, tu, tv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))


def _floor(relief, inside):
    """Depth below the road from 0 to 1: half the model's relief, half a bowl from the outline."""
    y, x = np.nonzero(~inside)
    # The road around the hole, a plane in the model's output too, is what the relief is taken from.
    coef = np.linalg.lstsq(np.stack([x, y, np.ones(len(x))], 1).astype(np.float64), relief[~inside], rcond=None)[0]
    gx, gy = np.meshgrid(np.arange(inside.shape[1]), np.arange(inside.shape[0]))
    drop = np.maximum(cv2.GaussianBlur(coef[0] * gx + coef[1] * gy + coef[2] - relief, (0, 0), 1.5), 0) * inside
    bowl = np.sqrt(cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float64))
    floor = bowl / bowl[inside].mean()
    if drop[inside].mean() > 1e-6:
        # The wall starts at the edge, so the model's share fades in over the first quarter.
        floor = floor + drop / drop[inside].mean() * np.clip(bowl / bowl.max() * 4, 0, 1)
    return floor / floor.max()


def attach(view: dict, photo, result, folder: Path, stem: str, name: Callable[[Path], str]) -> List[str]:
    """Give every rated hole of `view` that can be drawn its 3D surface; the files written."""
    return save(view, surfaces(photo, result), folder, stem, name) if view["rated"] else []


def save(view: dict, made: List[dict], folder: Path, stem: str, name: Callable[[Path], str]) -> List[str]:
    """Write each surface's photo (JPEG) and floor (PNG: red the high byte, green the low) and
    name them on its hole in the page data. `name(path)` is how the page refers to a file."""
    files = []
    holes = {h["n"]: h for h in view["holes"]}
    for s in made:
        photo, grid = folder / f"{stem}_3d{s['n']}.jpg", folder / f"{stem}_3d{s['n']}.png"
        Image.fromarray(s["texture"]).save(photo, quality=88)
        level = np.round(s["floor"] * 65535).astype(np.uint32)
        Image.fromarray(np.stack([level >> 8, level & 255, np.zeros_like(level)], -1).astype(np.uint8)).save(grid)
        holes[s["n"]]["solid"] = dict(texture=name(photo), height=name(grid), w=round(s["w"], 2), d=round(s["d"], 2))
        files += [photo.name, grid.name]
    return files
