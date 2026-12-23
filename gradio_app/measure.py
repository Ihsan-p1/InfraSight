"""From an uploaded file to the page: checks, analysis, saved photos and plain errors.

The browser uploads with Gradio's upload() and sends back the server path. That path is
untrusted: only a file inside Gradio's upload folder is opened.
"""
import datetime
import tempfile
import time
import uuid
from pathlib import Path
from urllib.parse import quote

import cv2
import httpx
import numpy as np
import torch
from gradio.utils import get_upload_folder
from PIL import Image
from spaces.zero.errors import ZeroGPUException, ZeroGPUQuotaExceeded, ZeroGPUTaskException

from gradio_app import models, solid
from gradio_app.page import START as PAGE_START
from gradio_app.page import apply_action, page, whole
from gradio_app.photo import PhotoError, load_photo
from gradio_app.result_view import discs, points, to_view
from src.utils.logger import setup_logger
from src.utils.weights import WeightsError

logger = setup_logger("Measure")
START = dict(PAGE_START, upload=None, error=None)
SAMPLE_DIR = Path(__file__).resolve().parent / "samples"
UPLOAD_ROOT = Path(get_upload_folder())
# One folder per process; copies older than 24 h are pruned before a new upload is saved.
OUT_DIR = Path(tempfile.mkdtemp(prefix="infrasight_"))
KEEP_SECONDS = 24 * 60 * 60
# The server's own failures: no GPU, a cut-off call, its API unreachable, memory full.
SERVER_ERRORS = (ZeroGPUException, httpx.HTTPError, MemoryError, torch.cuda.OutOfMemoryError)
HOLE, REF, FOUND, INK = (242, 194, 48), (58, 169, 224), (201, 201, 201), (17, 17, 17)


def act(state: dict, action, samples: dict, data: dict):
    """One browser action in, (page HTML, new state) out."""
    if isinstance(action, dict) and action.get("type") == "upload":
        state = upload(action.get("path"), state.get("rate"))
    else:
        state = apply_action(state, action, _with_upload(state, samples))
    state = dict(state, seq=whole(action.get("seq")) if isinstance(action, dict) else 0)
    return page(state, _with_upload(state, samples), data, url), state


def upload(path, rate=None) -> dict:
    """The state after one upload; `rate` is the user's own rate, kept from photo to photo."""
    try:
        file = _inside_uploads(path)
        try:
            photo = _load(file)
        finally:
            _drop(file)
        result = models.analyze(photo, "asphalt")
    except Exception as exc:  # noqa: BLE001 - every failure ends on one plain sentence
        logger.warning(f"Upload not measured: {exc!r}")
        return dict(START, rate=rate, error=error_key(exc))
    _prune(OUT_DIR)
    uid = uuid.uuid4().hex[:12]
    view = to_view(result, photo, photo.name, max_distance_m=models.max_distance_m())
    img = OUT_DIR / f"{uid}.jpg"
    Image.fromarray(photo.rgb).save(img, quality=90)
    view.update(id=uid, img=str(img), drawn=None, measured=datetime.date.today().isoformat())
    if result is not None:
        drawn = OUT_DIR / f"{uid}_garis.jpg"
        Image.fromarray(lined(photo.rgb, view)).save(drawn, quality=90)
        view["drawn"] = str(drawn)
        try:
            solid.attach(view, photo, result, OUT_DIR, uid, str)
        except Exception as exc:  # noqa: BLE001 - the measurement stands without its 3D view
            logger.warning(f"No 3D view: {exc!r}")
    return dict(START, rate=rate, id=uid, upload=view, used=[h["n"] for h in view["holes"]])


def error_key(exc: Exception) -> str:
    if isinstance(exc, PhotoError):
        return "unsupported_file"
    if isinstance(exc, ZeroGPUQuotaExceeded) or "quota" in str(exc).lower():  # the daily limit
        return "gpu_quota"
    if isinstance(exc, ZeroGPUTaskException):  # raised by the pipeline inside the GPU call
        exc = exc.exception
    if isinstance(exc, WeightsError):  # a fresh clone before the weights are published
        return "model_missing"
    if isinstance(exc, SERVER_ERRORS) or "ZeroGPU" in str(exc):  # its API errors are RuntimeErrors
        return "server_failed"
    return "analysis_failed"


def url(path: str) -> str:
    """Served address of a saved upload (absolute path) or a sample file (relative)."""
    full = Path(path) if Path(path).is_absolute() else SAMPLE_DIR / path
    return "/gradio_api/file=" + quote(full.as_posix())


def _inside_uploads(path) -> Path:
    if not isinstance(path, str) or not path:
        raise PhotoError("unsupported_file")
    file, root = Path(path).resolve(), UPLOAD_ROOT.resolve()
    if root not in file.parents:
        raise PhotoError("unsupported_file")
    return file


def _load(file: Path):
    """The photo, with up to a second's patience: Gradio answers an upload before it has
    finished moving the file into place, so a good photo can be missing or half written."""
    for wait in (0.1, 0.3, 0.6):
        try:
            return load_photo(str(file))
        except PhotoError:
            time.sleep(wait)
    try:
        return load_photo(str(file))
    except PhotoError:
        # Another visitor sending the same photo can delete the shared upload before we read it.
        if not file.exists():
            raise FileNotFoundError(file)
        raise


def _drop(file: Path) -> None:
    """Remove an uploaded original once read; it may carry GPS EXIF."""
    try:
        file.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning(f"Could not delete upload {file.name}: {exc!r}")


def _prune(folder: Path, max_age: float = KEEP_SECONDS) -> None:
    """Delete saved copies older than 24 hours before writing new ones; no background thread."""
    cutoff = time.time() - max_age
    for child in folder.iterdir():
        try:
            if child.is_file() and child.stat().st_mtime < cutoff:
                child.unlink(missing_ok=True)
        except OSError:
            pass


def _with_upload(state: dict, samples: dict) -> dict:
    up = state.get("upload")
    return dict(samples, **{up["id"]: up}) if up else samples


def lined(rgb: np.ndarray, view: dict) -> np.ndarray:
    """The photo with the page's own lines and number discs burnt in: the same smoothed
    paths and disc places the page draws (gradio_app/view.py), so the two never differ."""
    out = rgb.copy()
    width = out.shape[1]
    thick = max(2, width // 400)
    ref = view.get("ref")
    if ref:
        cv2.polylines(out, [points(ref["d"])], True, REF, thick, cv2.LINE_AA)
    shapes = [(h["n"], h["d"], HOLE) for h in view["holes"]]
    shapes += [(f["n"], f["d"], FOUND) for f in view.get("found", [])]
    places = discs(view)
    for _, d, colour in shapes:
        cv2.polylines(out, [points(d)], True, colour, thick, cv2.LINE_AA)
    for n, _, colour in shapes:
        cx, cy, r = (round(v) for v in places[n])
        cv2.circle(out, (cx, cy), r, INK, -1, cv2.LINE_AA)
        cv2.circle(out, (cx, cy), r, colour, max(1, thick // 2), cv2.LINE_AA)
        scale = r / 18
        (tw, th), _ = cv2.getTextSize(str(n), cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, thick // 2))
        cv2.putText(out, str(n), (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), max(1, thick // 2), cv2.LINE_AA)
    return out

