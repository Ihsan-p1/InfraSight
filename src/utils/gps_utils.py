"""EXIF camera metadata utilities for InfraSight: reads the 35 mm-equivalent focal length."""
from src.utils.logger import setup_logger

logger = setup_logger("GPSUtils")

FOCAL_LENGTH_35MM_TAG = 0xA405  # FocalLengthIn35mmFilm, in the Exif sub-IFD
EXIF_IFD = 0x8769


def focal_length_35mm(image):
    """The 35 mm-equivalent focal length of an open PIL image, or None if EXIF has none.

    Phones write it; photos passed through chat apps or editors often lose it.
    """
    try:
        value = image.getexif().get_ifd(EXIF_IFD).get(FOCAL_LENGTH_35MM_TAG)
        return float(value) if value else None
    except Exception as e:
        logger.warning(f"Could not read focal length from EXIF: {e}")
        return None
