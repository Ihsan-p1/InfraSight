"""Loading an uploaded photo: upright, capped in size, with the EXIF the pipeline uses."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.utils.gps_utils import focal_length_35mm

# Long side in px. The models were trained and evaluated on A4 photos shrunk to 1280 px
# (scripts/add_a4_photos.py LONG_SIDE). On 58 held-out A4 photos from their 5712 px
# originals, the area error was smallest at 1280 (median 41.9 %) and grew with size:
# 50.0 % at 1600, 83.8 % at full size (pothole IoU 0.570 against 0.341). It also keeps
# a 12 to 50 MP phone photo from spending the GPU call on resizing.
MAX_SIDE = 1280
REFUSED_SUFFIXES = {".heic", ".heif"}  # Pillow cannot read them without pillow-heif


class PhotoError(Exception):
    """A photo that cannot be measured. `key` names the message the interface shows."""

    def __init__(self, key: str):
        super().__init__(key)
        self.key = key


@dataclass
class Photo:
    rgb: np.ndarray
    focal_35mm: Optional[float]
    name: str


def load_photo(path: str) -> Photo:
    """Read a photo for `Pipeline.analyze`. Raises PhotoError("unsupported_file") for
    HEIC, a broken file or anything that is not an image."""
    name = Path(path).name
    if Path(path).suffix.lower() in REFUSED_SUFFIXES:
        raise PhotoError("unsupported_file")
    try:
        with Image.open(path) as image:
            image.load()  # a truncated file fails here, not on open
            focal = focal_length_35mm(image)
            upright = ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise PhotoError("unsupported_file") from exc

    rgb = np.asarray(upright)
    height, width = rgb.shape[:2]
    scale = MAX_SIDE / max(height, width)
    if scale < 1:
        size = (round(width * scale), round(height * scale))
        if min(size) < 1:
            raise PhotoError("unsupported_file")
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    return Photo(rgb=np.ascontiguousarray(rgb), focal_35mm=focal, name=name)
