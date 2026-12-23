"""Guard: on a Space the models load when the app starts, never inside a GPU call.

ZeroGPU runs each GPU call in a worker process forked from the app (spaces 0.53.0,
zero/wrappers/_worker.py). Models loaded in there die with the worker, so the next worker loads
them again, on the visitor's quota and inside the call's GPU duration. Its documentation asks for loading
at start-up (huggingface.co/docs/hub/spaces-zerogpu, read 2026-12-23), after `import spaces`,
which puts the stand-in for CUDA in place.

The model classes and the `spaces` package are stubs, so nothing is loaded or downloaded. What
only a real Space can show stays in docs/DEPLOY.md, "Not verified yet".

Run: python tests/test_space_models.py
"""
import importlib
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import depth_estimation, reference_detector, yolo_segmentation  # noqa: E402
from src.utils import weights  # noqa: E402

failures = []
events = []
durations = []
init_calls = {}


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def loader(name):
    class Stub:
        def __init__(self, *args, **kwargs):
            ready = hasattr(sys.modules["gradio_app.models"], "spaces")
            events.append(f"load {name}" + ("" if ready else " before spaces"))
            init_calls[name] = (args, kwargs)
    return Stub


yolo_segmentation.PotholeSegmenter = loader("potholes")
reference_detector.ReferenceDetector = loader("reference")
depth_estimation.DepthEstimator = loader("depth")
weights.resolve = lambda *args, **kwargs: "stub.pt"
LOADS = ["load depth", "load potholes", "load reference"]


def gpu(duration=None):
    durations.append(duration)

    def wrap(task):
        def call(*args, **kwargs):
            events.append("GPU call")
            return task(*args, **kwargs)
        return call
    return wrap


def start(space):
    """gradio_app.models as a fresh process would import it."""
    events.clear()
    durations.clear()
    os.environ.pop("SPACE_ID", None)
    if space:
        os.environ["SPACE_ID"] = "someone/InfraSight"
    sys.modules["spaces"] = types.SimpleNamespace(GPU=gpu)
    sys.modules.pop("gradio_app.models", None)
    return importlib.import_module("gradio_app.models")


models = start(space=False)
check("on a laptop the start loads nothing", events == [], str(events))

models = start(space=True)
check("on a Space all three models load at the start, once, after spaces is imported",
      sorted(events) == LOADS, str(events))
cfg = models.config()
yolo_kwargs = init_calls.get("potholes", ((), {}))[1]
check("both YOLO thresholds from config.yaml are passed to PotholeSegmenter",
      yolo_kwargs.get("conf_threshold") == cfg["models"]["yolo"]["conf_threshold"]
      and yolo_kwargs.get("iou_threshold") == cfg["models"]["yolo"]["iou_threshold"],
      str(yolo_kwargs))
check("config.yaml keeps no unread sections or keys",
      set(cfg) == {"models", "volumetric", "repair"}
      and "architecture" not in cfg["models"]["yolo"]
      and "classes" not in cfg["models"]["yolo"]
      and "device" not in cfg["models"]["depth"]
      and "min_pothole_area_px" not in cfg["volumetric"]
      and "currency" not in cfg["repair"],
      str(list(cfg)))
check("the GPU call asks for 30 s or less",
      len(durations) == 1 and isinstance(durations[0], (int, float)) and 0 < durations[0] <= 30,
      str(durations))

events.clear()
calls = []


def stub_analyze(*args, **kwargs):
    calls.append((args, kwargs))
    return "measured"


models.get_pipeline().analyze = stub_analyze
photo = types.SimpleNamespace(rgb="pixels", focal_35mm=28.5)
answers = [models.analyze(photo, "asphalt"), models.analyze(photo, "asphalt")]
check("a photo is measured inside a GPU call, which loads nothing",
      answers == ["measured"] * 2 and events == ["GPU call"] * 2, f"{answers} {events}")
check("models.analyze passes the photo's EXIF focal length on to the pipeline",
      len(calls) == 2 and calls[0][1].get("focal_length_35mm") == 28.5, str(calls))

sys.exit(1 if failures else 0)
