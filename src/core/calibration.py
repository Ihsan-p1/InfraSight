"""
Calibration utilities for pixel-to-real-world conversion
"""
import numpy as np
from typing import Tuple
import math


class Calibrator:
    """Convert pixel measurements to real-world units using reference object"""
    
    # ISO 216 A4, in cm.
    A4_SPECS = {
        'width': 21.0,
        'height': 29.7,
        'area_cm2': 623.7,  # 21 x 29.7
    }

    # A 35 mm-equivalent focal length is given against the full-frame diagonal.
    FULL_FRAME_DIAGONAL_MM = 43.27
    # Assumed when a photo's EXIF has no focal length: a typical phone main camera
    # (Estimate, not measured on any phone).
    DEFAULT_FOCAL_35MM = 26.0

    @staticmethod
    def camera_distance_m(mask: np.ndarray, ref_type: str, image_shape: Tuple[int, int],
                          focal_35mm: float) -> float:
        """Distance from the camera to the reference, in metres, by the pinhole model.

        The focal length in pixels is the 35 mm-equivalent focal length scaled from the
        full-frame diagonal to the photo's diagonal; the reference's real size over its
        size in pixels turns that into a distance. A tilted reference covers fewer
        pixels than its full area and so reads a little too far away.
        """
        specs = Calibrator.get_reference_specs(ref_type)
        reference_pixels = np.sum(mask)
        if reference_pixels == 0:
            raise ValueError("Reference mask is empty")
        height, width = image_shape
        focal_px = focal_35mm / Calibrator.FULL_FRAME_DIAGONAL_MM * math.hypot(width, height)
        px_per_cm = math.sqrt(reference_pixels / specs['area_cm2'])
        return focal_px / px_per_cm / 100.0

    @staticmethod
    def get_reference_specs(ref_type: str) -> dict:
        """Get specifications for reference object type"""
        if ref_type == 'a4_paper':
            return Calibrator.A4_SPECS
        raise ValueError(f"Unknown reference type: {ref_type}")
    
    @staticmethod
    def calculate_pixels_per_cm2(
        mask: np.ndarray,
        ref_type: str
    ) -> float:
        """
        Calculate pixels per cm² ratio from reference object
        
        Args:
            mask: Binary mask of reference object
            ref_type: 'a4_paper'
            
        Returns:
            pixels_per_cm2: Conversion factor
        """
        specs = Calibrator.get_reference_specs(ref_type)
        
        # Count pixels in mask
        reference_pixels = np.sum(mask)
        
        if reference_pixels == 0:
            raise ValueError("Reference mask is empty")
        
        # Calculate conversion factor
        px_per_cm2 = reference_pixels / specs['area_cm2']
        
        return px_per_cm2
    
    @staticmethod
    def pixels_to_cm2(
        pixel_area: float,
        px_per_cm2: float
    ) -> float:
        """
        Convert pixel area to cm²
        
        Args:
            pixel_area: Area in pixels
            px_per_cm2: Conversion factor from calculate_pixels_per_cm2
            
        Returns:
            area_cm2: Area in square centimeters
        """
        return pixel_area / px_per_cm2
