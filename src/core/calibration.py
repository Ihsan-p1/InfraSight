"""
Calibration utilities for pixel-to-real-world conversion
"""
import numpy as np
from typing import Tuple, Optional
import math
from src.utils.logger import setup_logger

logger = setup_logger("Calibrator")


class Calibrator:
    """Convert pixel measurements to real-world units using reference object"""
    
    # Reference object specifications (in cm)
    CARD_SPECS = {
        'width': 8.5,
        'height': 5.4,
        'area_cm2': 45.9,  # 8.5 × 5.4
        'aspect_ratio': 8.5 / 5.4  # ~1.57
    }
    
    COIN_SPECS = {
        'diameter': 2.7,
        'area_cm2': 5.73,  # π × (1.35)²
        'aspect_ratio': 1.0
    }

    # ISO 216 A4. Only the reference detector names one; the aspect-ratio rule in
    # detect_reference_type never returns it, since A4's 1.41 sits between card and coin.
    A4_SPECS = {
        'width': 21.0,
        'height': 29.7,
        'area_cm2': 623.7,  # 21 × 29.7
        'aspect_ratio': 29.7 / 21.0  # ~1.41
    }
    
    # A 35 mm-equivalent focal length is given against the full-frame diagonal.
    FULL_FRAME_DIAGONAL_MM = 43.27
    # Assumed when a photo's EXIF has no focal length: a typical phone main camera
    # (Estimate, not measured on any phone). Results built on it are rated low confidence.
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
    def detect_reference_type(
        mask: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]] = None
    ) -> str:
        """
        Detect whether reference object is CARD or COIN based on aspect ratio
        
        Args:
            mask: Binary mask of reference object
            bbox: Bounding box (x1, y1, x2, y2) - optional for faster computation
            
        Returns:
            'card' or 'coin_rp500'
        """
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            width = x2 - x1
            height = y2 - y1
        else:
            # Calculate from mask
            coords = np.where(mask == 1)
            if len(coords[0]) == 0:
                return 'unknown'
            
            y_min, y_max = coords[0].min(), coords[0].max()
            x_min, x_max = coords[1].min(), coords[1].max()
            width = x_max - x_min
            height = y_max - y_min
        
        aspect_ratio = max(width, height) / (min(width, height) + 1e-8)
        
        # Card aspect ratio ~1.57, Coin ~1.0
        if aspect_ratio > 1.3:  # Closer to 1.57
            return 'card'
        else:
            return 'coin_rp500'
    
    @staticmethod
    def get_reference_specs(ref_type: str) -> dict:
        """Get specifications for reference object type"""
        if ref_type == 'card':
            return Calibrator.CARD_SPECS
        elif ref_type == 'coin_rp500':
            return Calibrator.COIN_SPECS
        elif ref_type == 'a4_paper':
            return Calibrator.A4_SPECS
        else:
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
            ref_type: 'card' or 'coin_rp500'
            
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
    
    @staticmethod
    def get_confidence_level(ref_type: str) -> str:
        """
        Get confidence level based on reference object type
        CARD, A4 = High (easier detection, larger)
        COIN = Low (harder detection, smaller)

        Args:
            ref_type: Reference object type

        Returns:
            'High' or 'Low'
        """
        return 'High' if ref_type in ('card', 'a4_paper') else 'Low'


if __name__ == "__main__":
    # Example usage
    
    # Simulated reference object mask (100x100 pixels)
    ref_mask = np.zeros((500, 500), dtype=np.uint8)
    ref_mask[100:200, 100:300] = 1  # Rectangle 100x200 pixels
    
    # Detect type
    ref_type = Calibrator.detect_reference_type(ref_mask)
    logger.info(f"Detected reference type: {ref_type}")
    
    # Calculate calibration
    px_per_cm2 = Calibrator.calculate_pixels_per_cm2(ref_mask, ref_type)
    logger.info(f"Pixels per cm²: {px_per_cm2:.2f}")
    
    # Convert pothole area
    pothole_pixels = 50000
    pothole_cm2 = Calibrator.pixels_to_cm2(pothole_pixels, px_per_cm2)
    logger.info(f"Pothole area: {pothole_cm2:.2f} cm²")
