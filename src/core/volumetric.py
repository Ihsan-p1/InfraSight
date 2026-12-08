"""
Volumetric calculation using surface-vs-bottom heuristic approach
CRITICAL MODULE: Implements the core depth estimation and volume calculation
"""
import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
from src.core.calibration import Calibrator
from src.utils.logger import setup_logger

logger = setup_logger("Volumetric")


@dataclass
class VolumetricResult:
    """Container for volumetric measurement results"""
    area_cm2: float
    avg_depth_cm: float
    max_depth_cm: float
    volume_cm3: float
    confidence: str  # 'High' or 'Low'
    reference_type: str  # 'card', 'coin_rp500' or 'a4_paper'


class VolumetricCalculator:
    """
    Calculate pothole volume using Surface vs Bottom heuristic
    
    IMPORTANT: This uses RELATIVE depth (not metric). The difference in the model's raw
    inverse depth is turned into cm by an empirical constant times the camera distance
    squared: for small depth steps, distance change = distance^2 x inverse-depth change.
    """

    def __init__(self, calibration_constant: float = 8.46):
        """
        Initialize calculator

        Args:
            calibration_constant: cm of depth per unit of raw inverse-depth difference at
                1 m from the camera. 8.46 was fitted on PothRGBD (1082 potholes, RealSense
                depth as truth, Depth Anything V2 Small): median error 1.9 cm on the
                half it was not fitted on, against a median true depth of 5.8 cm. That
                used the sensor's camera distance; the app's distance comes from the
                reference and the focal length, whose error is not measured yet.
        """
        self.calibration_constant = calibration_constant
    
    def calculate_volume(
        self,
        pothole_mask: np.ndarray,
        reference_mask: np.ndarray,
        pothole_bbox: Tuple[int, int, int, int],
        depth_map: np.ndarray,
        reference_type: str,
        exclude_mask: Optional[np.ndarray] = None,
        camera_distance_m: float = 1.0,
        cm_per_unit: Optional[float] = None
    ) -> VolumetricResult:
        """
        Calculate volumetric measurements using SURFACE vs BOTTOM approach
        
        REFINED ALGORITHM (Heuristic for Relative Depth):
        
        1. GROUND PLANE ESTIMATION (d_surface)
           - Healthy asphalt in a ring around the pothole; the card only if the ring
             is empty
           - This represents our "zero level" (flat road)
        
        2. POTHOLE BOTTOM ESTIMATION (d_bottom)
           - Use bottom 10% deepest pixels to avoid noise
        
        3. RELATIVE DEPTH DIFFERENCE
           - depth_diff_normalized = d_surface - d_bottom, floored at zero
        
        4. CALIBRATION TO REAL-WORLD
           - real_depth_cm = depth_diff × calibration_constant × camera_distance_m²
        
        5. AREA CALCULATION
           - Convert pixel area to cm² using reference object
        
        6. VOLUME ESTIMATION
           - volume_cm³ = area_cm² × average_depth_cm
        
        Args:
            pothole_mask: Binary mask (H, W) of pothole
            reference_mask: Binary mask (H, W) of reference object
            pothole_bbox: Bounding box (x1, y1, x2, y2) of pothole
            depth_map: Raw relative inverse depth (H, W) from the model, not min-max
                normalized: normalizing rescales every photo differently.
            reference_type: 'card', 'coin_rp500' or 'a4_paper'. Its real area comes from
                Calibrator, so the type and the area cannot fall out of step.
            exclude_mask: other potholes in the frame, so a neighbour inside this
                pothole's bounding box is not mistaken for flat road.
            camera_distance_m: camera to road, from Calibrator.camera_distance_m.
            cm_per_unit: cm per unit of depth difference, when the caller knows this
                photo's own scale (src/core/road_plane.py). Overrides the constant.

        Returns:
            VolumetricResult with measurements
        """
        # Step 1: GROUND PLANE ESTIMATION
        d_surface = self._estimate_ground_plane(
            reference_mask,
            pothole_mask,
            pothole_bbox,
            depth_map,
            exclude_mask
        )
        
        # Step 2: POTHOLE BOTTOM ESTIMATION
        d_bottom = self._estimate_pothole_bottom(
            pothole_mask,
            depth_map,
            percentile=10  # Use bottom 10% deepest pixels
        )
        
        # Step 3: RELATIVE DEPTH DIFFERENCE
        # Signed on purpose. Under inverse depth the hole floor reads lower than the
        # road, so this is positive for any real depression. Taking abs() here would
        # turn a backwards reading into a confident depth: the probe found 1 photo in 12
        # where the masked region reads nearer than the road around it, which means the
        # mask or the depth map is wrong for that photo, not that the hole is deep.
        depth_diff_normalized = d_surface - d_bottom
        if depth_diff_normalized < 0:
            logger.warning(
                "Pothole region reads nearer than the road around it "
                f"(difference {depth_diff_normalized:.4f}). Reporting zero depth rather "
                "than a sign-flipped measurement."
            )
            depth_diff_normalized = 0.0

        # Step 4: CALIBRATION TO REAL-WORLD
        # The same step in inverse depth is a bigger step in distance the farther the
        # camera is: d(distance) = distance^2 x d(inverse depth).
        if cm_per_unit is None:
            cm_per_unit = self.calibration_constant * camera_distance_m ** 2
        real_depth_cm = depth_diff_normalized * cm_per_unit

        # Max depth uses the single deepest pixel, which is the smallest value.
        pothole_depths = depth_map[pothole_mask == 1]
        max_depth_normalized = max(0.0, float(d_surface - np.min(pothole_depths)))
        max_depth_cm = max_depth_normalized * cm_per_unit
        
        # Step 5: AREA CALCULATION
        # Calibrator owns the pixel-to-cm conversion. Repeating the arithmetic here
        # would mean any change to calibration has two places to land.
        px_per_cm2 = Calibrator.calculate_pixels_per_cm2(reference_mask, reference_type)
        pothole_area_cm2 = Calibrator.pixels_to_cm2(np.sum(pothole_mask), px_per_cm2)


        # Step 6: VOLUME ESTIMATION
        volume_cm3 = pothole_area_cm2 * real_depth_cm
        
        # Confidence based on reference type
        confidence = Calibrator.get_confidence_level(reference_type)
        
        return VolumetricResult(
            area_cm2=pothole_area_cm2,
            avg_depth_cm=real_depth_cm,
            max_depth_cm=max_depth_cm,
            volume_cm3=volume_cm3,
            confidence=confidence,
            reference_type=reference_type
        )
    
    def _estimate_ground_plane(
        self,
        reference_mask: np.ndarray,
        pothole_mask: np.ndarray,
        pothole_bbox: Tuple[int, int, int, int],
        depth_map: np.ndarray,
        exclude_mask: Optional[np.ndarray] = None
    ) -> float:
        """
        Estimate ground plane depth from the healthy asphalt in a ring around the
        pothole: its box grown by a quarter of its longer side, less this pothole and
        any other damage.

        The card is not part of it. A road photographed at a slant sits at a different
        depth in every row, so the card's depth is the road's depth where the card
        lies, not where the hole is. With detection-only weights the mask fills the
        whole box, the old inside-the-box road sample was empty, and the card alone
        set the plane: the same hole read 0 cm with the card far up the frame and
        11 cm with it near the camera. The card is used only when the ring is empty.

        Args:
            exclude_mask: other damage in the frame, typically the union of the
                remaining pothole masks. A neighbouring hole in the ring would
                otherwise count as flat road and pull the ground plane down toward
                hole level, understating the depth.

        Returns:
            Median ground plane depth value
        """
        x1, y1, x2, y2 = pothole_bbox
        height, width = pothole_mask.shape
        margin = max(5, int(0.25 * max(x2 - x1, y2 - y1)))
        ring = np.zeros_like(pothole_mask, dtype=bool)
        ring[max(0, y1 - margin):min(height, y2 + margin),
             max(0, x1 - margin):min(width, x2 + margin)] = True

        # Healthy asphalt = in the ring, outside this pothole and any other damage
        ring &= (pothole_mask == 0)
        if exclude_mask is not None:
            ring &= (exclude_mask == 0)
        asphalt_depths = depth_map[ring]

        if len(asphalt_depths) == 0:
            ref_depths = depth_map[reference_mask == 1]
            if len(ref_depths) == 0:
                raise ValueError("Cannot estimate ground plane: no reference data")
            return np.median(ref_depths)

        # Use median for robustness against outliers
        return np.median(asphalt_depths)
    
    def _estimate_pothole_bottom(
        self,
        pothole_mask: np.ndarray,
        depth_map: np.ndarray,
        percentile: int = 10
    ) -> float:
        """
        Estimate pothole bottom depth using bottom percentile of deepest pixels
        
        Args:
            pothole_mask: Binary mask of pothole
            depth_map: Depth map
            percentile: Percentile to use (10 = bottom 10% deepest pixels)
            
        Returns:
            Average depth of bottom percentile
        """
        pothole_depths = depth_map[pothole_mask == 1]

        if len(pothole_depths) == 0:
            raise ValueError("Pothole mask is empty")

        # Depth Anything V2 emits inverse depth: larger values are nearer the camera.
        # A pothole bottom sits farther away, so the deepest pixels are the SMALLEST
        # values. Measured on 12 Indonesian pothole photos, 11 agreed with this
        # direction; see scripts/probe_depth_convention.py.
        # The threshold is never below the array minimum, so this always selects at
        # least one pixel and the empty case cannot arise here.
        percentile_threshold = np.percentile(pothole_depths, percentile)
        deepest_pixels = pothole_depths[pothole_depths <= percentile_threshold]

        return np.mean(deepest_pixels)
    
    def set_calibration_constant(self, new_constant: float):
        """
        Update calibration constant based on empirical measurements
        
        Workflow:
        1. Measure 3-5 potholes manually (tape measure)
        2. Run system on same potholes
        3. Calculate: constant = manual_depth_cm / (raw depth difference x distance_m^2)
        4. Average the constants
        5. Set here
        
        Args:
            new_constant: New empirical calibration constant
        """
        self.calibration_constant = new_constant
        logger.info(f"Calibration constant updated to {new_constant:.2f}")


if __name__ == "__main__":
    # Example usage
    
    # Simulated data
    h, w = 480, 640
    
    # Create simulated pothole mask
    pothole_mask = np.zeros((h, w), dtype=np.uint8)
    pothole_mask[200:300, 250:400] = 1  # 100x150 pixels
    
    # Create simulated reference mask
    reference_mask = np.zeros((h, w), dtype=np.uint8)
    reference_mask[350:400, 100:200] = 1  # ~50x100 pixels
    
    # Create simulated depth map
    depth_map = np.random.rand(h, w) * 0.3 + 0.5  # [0.5, 0.8]
    # Inverse depth: farther away reads lower, so a hole subtracts
    depth_map[pothole_mask == 1] -= 0.2
    
    # Pothole bbox
    bbox = (250, 200, 400, 300)
    
    # Calculate
    calculator = VolumetricCalculator()
    result = calculator.calculate_volume(
        pothole_mask=pothole_mask,
        reference_mask=reference_mask,
        pothole_bbox=bbox,
        depth_map=depth_map,
        reference_type='card'
    )
    
    print(f"Pothole Area: {result.area_cm2:.2f} cm²")
    print(f"Average Depth: {result.avg_depth_cm:.2f} cm")
    print(f"Max Depth: {result.max_depth_cm:.2f} cm")
    print(f"Volume: {result.volume_cm3:.2f} cm³")
    print(f"Confidence: {result.confidence}")
