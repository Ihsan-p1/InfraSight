"""
GPS Utilities for InfraSight
Extracts Latitude and Longitude from image EXIF metadata, and the camera's focal length.
"""
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
from src.utils.logger import setup_logger

logger = setup_logger("GPSUtils")

def get_exif_data(image):
    """Returns a dictionary from the exif data of an PIL Image item. Also converts the GPS tags."""
    exif_data = {}
    info = image._getexif()
    if info:
        for tag, value in info.items():
            decoded = TAGS.get(tag, tag)
            if decoded == "GPSInfo":
                gps_data = {}
                for t in value:
                    sub_decoded = GPSTAGS.get(t, t)
                    gps_data[sub_decoded] = value[t]
                exif_data[decoded] = gps_data
            else:
                exif_data[decoded] = value
    return exif_data

def _get_if_exist(data, key):
    if key in data:
        return data[key]
    return None

def _convert_to_degrees(value):
    """Helper function to convert the GPS coordinates stored in the EXIF to degrees in float format"""
    d = float(value[0])
    m = float(value[1])
    s = float(value[2])
    return d + (m / 60.0) + (s / 3600.0)

def get_lat_lon(exif_data):
    """Returns the latitude and longitude, if available, from the provided exif_data"""
    lat = None
    lon = None

    if "GPSInfo" in exif_data:		
        gps_info = exif_data["GPSInfo"]

        gps_latitude = _get_if_exist(gps_info, "GPSLatitude")
        gps_latitude_ref = _get_if_exist(gps_info, "GPSLatitudeRef")
        gps_longitude = _get_if_exist(gps_info, "GPSLongitude")
        gps_longitude_ref = _get_if_exist(gps_info, "GPSLongitudeRef")

        if gps_latitude and gps_latitude_ref and gps_longitude and gps_longitude_ref:
            lat = _convert_to_degrees(gps_latitude)
            if gps_latitude_ref != "N":                     
                lat = 0 - lat

            lon = _convert_to_degrees(gps_longitude)
            if gps_longitude_ref != "E":
                lon = 0 - lon

    return lat, lon

def extract_gps(image_path):
    """
    Extract GPS coordinates from an image file.
    Returns (lat, lon) or (None, None) if not found.
    """
    try:
        with Image.open(image_path) as img:
            exif_data = get_exif_data(img)
            return get_lat_lon(exif_data)
    except Exception as e:
        logger.error(f"Error extracting GPS: {e}")
        return None, None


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
