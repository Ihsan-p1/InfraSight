"""
YOLOv8 Detection/Segmentation for pothole and reference object detection.
Supports both segmentation models (mask output) and detection-only models
(bbox-to-mask fallback).
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from src.utils.logger import setup_logger

logger = setup_logger("YOLOSegmentation")

# A detector box counts as already outlined when more than half of an outline lies in
# it, or an outline fills more than half of it.
COVERED = 0.5
# Inside a crop of one box the outline weight runs at this lower confidence: the box
# already says there is a hole, the outline only says where its edge is.
CROP_CONF = 0.1
# An outline no detector box confirms is dropped when it is both this large a share of
# the photo and under this confidence. On a real photo one such outline over a wet patch
# read 9361 cm2 by 48 cm; the guard cost 1.2 points of recall on close-up photos and none
# elsewhere, where a size cap alone cost up to 9 (docs/handoff.md §12.5).
OUTLINE_MAX_SHARE = 0.15
OUTLINE_MIN_CONF = 0.4


def _fill(polygon: np.ndarray, img_h: int, img_w: int, dx: int = 0, dy: int = 0) -> np.ndarray:
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.fillPoly(mask, [(polygon + [dx, dy]).astype(np.int32)], 1)
    return mask


def _bbox_of(mask: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _covered(box_mask: np.ndarray, outlines: List[np.ndarray]) -> bool:
    for outline in outlines:
        inter = np.logical_and(outline, box_mask).sum()
        if inter > COVERED * outline.sum() or inter > COVERED * box_mask.sum():
            return True
    return False


@dataclass
class Detection:
    """Detection result container"""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    mask: np.ndarray  # Binary mask


class PotholeSegmenter:
    """YOLO inference for pothole and reference object detection.
    Supports segmentation models (preferred) and detection-only models
    (bbox used as rectangular mask fallback).
    """
    
    def __init__(self, weights_path: str, conf_threshold: float = 0.25,
                 iou_threshold: float = 0.45, outline_weights_path: Optional[str] = None,
                 leftover_min_conf: float = 0.5):
        """
        Initialize YOLO model (auto-detects seg vs detect task).

        Args:
            weights_path: Path to trained weights (.pt file)
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for non-maximum suppression
            outline_weights_path: a pothole segmentation weight, or None. With it, every
                outline it draws is a pothole, and a detector box no outline covers is
                outlined inside a crop of itself. On hand-drawn outlines this found 80%
                of holes against 63% for boxes, with area error 9% against 42%
                (docs/handoff.md §12.5).
            leftover_min_conf: a detector box no outline covers is kept only from this
                confidence up. Few of those boxes are real holes (8 to 33%); 0.5 traded
                5 points of recall for 13 of precision on unseen road photos.
        """
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("Please install ultralytics: pip install ultralytics")

        self.model = YOLO(weights_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.class_names = {0: 'pothole', 1: 'reference_object'}
        
        self.is_detection_only = (self.model.task == 'detect')
        logger.info(f"Model loaded — task: {'detection (bbox mask fallback)' if self.is_detection_only else 'segmentation'}")
        self.outline_model = YOLO(outline_weights_path) if outline_weights_path else None
        self.leftover_min_conf = leftover_min_conf
    
    def _bbox_to_mask(self, bbox: Tuple[int,int,int,int], img_h: int, img_w: int) -> np.ndarray:
        """Create a filled rectangular mask from a bounding box."""
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        x1, y1, x2, y2 = bbox
        mask[max(0,y1):min(img_h,y2), max(0,x1):min(img_w,x2)] = 1
        return mask

    def _outline_in_box(self, bgr: np.ndarray, bbox: Tuple[int, int, int, int],
                        box_mask: np.ndarray) -> np.ndarray:
        """The largest outline the outline weight draws inside a crop of one box, padded
        by a quarter of its size; the box itself when no outline lies mostly in it."""
        img_h, img_w = bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        pad_x, pad_y = (x2 - x1) // 4, (y2 - y1) // 4
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(img_w, x2 + pad_x), min(img_h, y2 + pad_y)
        if cx2 <= cx1 or cy2 <= cy1:
            return box_mask
        result = self.outline_model.predict(
            np.ascontiguousarray(bgr[cy1:cy2, cx1:cx2]), conf=CROP_CONF,
            iou=self.iou_threshold, verbose=False)[0]
        best = box_mask
        if result.masks is not None:
            for polygon in result.masks.xy:
                if len(polygon) < 3:
                    continue
                mask = _fill(polygon, img_h, img_w, cx1, cy1)
                inside = np.logical_and(mask, box_mask).sum()
                if inside > COVERED * mask.sum() and (best is box_mask or mask.sum() > best.sum()):
                    best = mask
        return best

    def _join_outlines(self, bgr: np.ndarray, detections: List[Detection]) -> List[Detection]:
        """Outlines first, then detector boxes no outline covers, if confident enough."""
        img_h, img_w = bgr.shape[:2]
        result = self.outline_model.predict(bgr, conf=self.conf_threshold,
                                            iou=self.iou_threshold, verbose=False)[0]
        boxes = [d.mask for d in detections if d.class_id == 0]
        joined = []
        if result.masks is not None:
            for polygon, conf in zip(result.masks.xy, result.boxes.conf):
                mask = _fill(polygon, img_h, img_w) if len(polygon) >= 3 else None
                if mask is None or not mask.any():
                    continue
                unconfirmed = not any(_covered(box, [mask]) for box in boxes)
                if (unconfirmed and mask.sum() > OUTLINE_MAX_SHARE * img_h * img_w
                        and float(conf) < OUTLINE_MIN_CONF):
                    continue
                joined.append(Detection(0, 'pothole', float(conf), _bbox_of(mask), mask))
        outlines = [d.mask for d in joined]
        for det in detections:
            if det.class_id != 0:
                joined.append(det)
            elif not _covered(det.mask, outlines) and det.confidence >= self.leftover_min_conf:
                mask = self._outline_in_box(bgr, det.bbox, det.mask)
                if mask.any():
                    joined.append(Detection(0, 'pothole', det.confidence, _bbox_of(mask), mask))
        return joined

    def detect(
        self,
        image: np.ndarray,
        visualize: bool = False
    ) -> Dict[str, any]:
        """
        Detect potholes (and optionally reference objects) in an image.
        
        Args:
            image: RGB image (H, W, 3)
            visualize: If True, return annotated image
            
        Returns:
            {
                'detections': List[Detection],
                'pothole_masks': List[np.ndarray],
                'reference_masks': List[np.ndarray],
                'annotated_image': np.ndarray (if visualize=True)
            }
        """
        img_h, img_w = image.shape[:2]
        
        # Run inference. ultralytics reads a numpy array as BGR, as cv2.imread gives it;
        # passing the pipeline's RGB cost 12 points of recall on the multiple_pothole
        # test split (81.7% to 69.9%).
        bgr = np.ascontiguousarray(image[..., ::-1])
        results = self.model.predict(
            bgr,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False
        )[0]
        
        detections = []
        pothole_masks = []
        reference_masks = []
        
        has_masks = (results.masks is not None) and not self.is_detection_only
        
        if has_masks:
            # Segmentation model: use predicted masks
            for i, (box, mask_data, cls) in enumerate(zip(
                results.boxes.xyxy,
                results.masks.data,
                results.boxes.cls
            )):
                class_id = int(cls.item())
                confidence = float(results.boxes.conf[i].item())
                
                # Convert box to integers
                x1, y1, x2, y2 = map(int, box.tolist())
                
                # Convert mask to binary numpy array (resize to original image size)
                mask = mask_data.cpu().numpy()
                mask = cv2.resize(
                    mask,
                    (img_w, img_h),
                    interpolation=cv2.INTER_LINEAR
                )
                mask = (mask > 0.5).astype(np.uint8)
                
                detection = Detection(
                    class_id=class_id,
                    class_name=self.class_names.get(class_id, 'unknown'),
                    confidence=confidence,
                    bbox=(x1, y1, x2, y2),
                    mask=mask
                )
                
                detections.append(detection)
                
                # Separate by class
                if class_id == 0:  # Pothole
                    pothole_masks.append(mask)
                elif class_id == 1:  # Reference object
                    reference_masks.append(mask)
        else:
            # Detection-only model: fill bbox as mask approximation
            for i, (box, cls) in enumerate(zip(
                results.boxes.xyxy,
                results.boxes.cls
            )):
                class_id = int(cls.item())
                confidence = float(results.boxes.conf[i].item())
                
                # Convert box to integers
                x1, y1, x2, y2 = map(int, box.tolist())
                
                # Create mask from bbox
                mask = self._bbox_to_mask((x1, y1, x2, y2), img_h, img_w)
                
                detection = Detection(
                    class_id=class_id,
                    class_name=self.class_names.get(class_id, 'unknown'),
                    confidence=confidence,
                    bbox=(x1, y1, x2, y2),
                    mask=mask
                )
                detections.append(detection)
                
                # Separate by class
                if class_id == 0:  # Pothole
                    pothole_masks.append(mask)
                elif class_id == 1:  # Reference object
                    reference_masks.append(mask)

        if self.outline_model is not None:
            detections = self._join_outlines(bgr, detections)
            pothole_masks = [d.mask for d in detections if d.class_id == 0]
            reference_masks = [d.mask for d in detections if d.class_id == 1]

        result = {
            'detections': detections,
            'pothole_masks': pothole_masks,
            'reference_masks': reference_masks
        }

        if visualize:
            result['annotated_image'] = self.annotate(image, detections)

        return result

    @staticmethod
    def annotate(image: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """Draw each detection's mask, box and label; potholes are numbered in order."""
        annotated = image.copy()

        pothole_idx = 0
        for det in detections:
            # Draw mask
            color = (0, 255, 0) if det.class_id == 0 else (255, 0, 0)
            colored_mask = np.zeros_like(annotated)
            colored_mask[det.mask == 1] = color
            annotated = cv2.addWeighted(annotated, 1.0, colored_mask, 0.4, 0)

            # Draw bounding box
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Label with ID for potholes
            if det.class_id == 0:
                pothole_idx += 1
                label = f"#{pothole_idx} {det.class_name} {det.confidence:.2f}"
            else:
                label = f"{det.class_name} {det.confidence:.2f}"

            cv2.putText(
                annotated, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
            )

        return annotated
    
    def get_largest_detection(
        self,
        detections: List[Detection],
        class_id: int
    ) -> Optional[Detection]:
        """Get largest detection of specific class (by mask area)."""
        filtered = [d for d in detections if d.class_id == class_id]
        
        if not filtered:
            return None
        
        # Sort by mask area
        filtered.sort(key=lambda d: np.sum(d.mask), reverse=True)
        return filtered[0]


if __name__ == "__main__":
    # Example usage
    segmenter = PotholeSegmenter("models/weights/pothole_det/best.pt")
    
    # Load test image
    image = cv2.imread("test_image.jpg")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Detect
    results = segmenter.detect(image, visualize=True)
    
    print(f"Found {len(results['pothole_masks'])} potholes")
    
    # Show annotated image
    if 'annotated_image' in results:
        cv2.imshow("Detections", cv2.cvtColor(results['annotated_image'], cv2.COLOR_RGB2BGR))
        cv2.waitKey(0)
