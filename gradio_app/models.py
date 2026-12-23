"""The measuring pipeline, built once per process, and the one call that runs it.

Weights come from disk, else from the Hub repo in config.yaml (src/utils/weights.py). On a
ZeroGPU Space the call is wrapped in spaces.GPU, which holds a GPU only while it runs, and the
models load when the app starts; locally they load with the first photo.
"""
import functools
import os
from pathlib import Path

import yaml

from src.models.depth_estimation import DepthEstimator
from src.models.reference_detector import ReferenceDetector
from src.models.yolo_segmentation import PotholeSegmenter
from src.pipeline import Pipeline
from src.utils.weights import resolve_from_config

CONFIG = Path(__file__).resolve().parent.parent / "config" / "config.yaml"


@functools.lru_cache(maxsize=1)
def config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def max_distance_m() -> float:
    """The pipeline's own limit, read without loading a model."""
    return config()["volumetric"].get("max_camera_distance_m", 1.5)


@functools.lru_cache(maxsize=1)
def get_pipeline() -> Pipeline:
    models = config()["models"]
    yolo, reference = models["yolo"], models["reference"]
    segmenter = PotholeSegmenter(resolve_from_config(yolo),
                                 conf_threshold=yolo["conf_threshold"], iou_threshold=yolo["iou_threshold"])
    detector = ReferenceDetector(resolve_from_config(reference), reference["conf_threshold"])
    return Pipeline(segmenter, DepthEstimator(models["depth"]["model_name"]), config(),
                    reference_detector=detector)


def analyze(photo, surface=None):
    """Pipeline.analyze on a loaded photo; None when no pothole is found."""
    return get_pipeline().analyze(photo.rgb, focal_length_35mm=photo.focal_35mm, surface_type=surface)


if os.environ.get("SPACE_ID"):  # on a Hugging Face Space only; locally the GPU is always there
    import spaces  # before the models: it stands in for CUDA until a GPU call

    # A GPU call runs in a forked worker. Models loaded in there would die with it, and every
    # new worker would load them again on the visitor's quota.
    get_pipeline()
    # spaces 0.53.0 multiplies duration by 1.5 on RTX PRO 6000 hardware (20 -> 30 s reserved);
    # an anonymous visitor has 120 s a day, and shorter requests get better queue priority.
    analyze = spaces.GPU(duration=20)(analyze)
