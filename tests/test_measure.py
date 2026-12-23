"""Verification test: an uploaded photo goes through load, analysis and the page.

The pipeline is a stub, so this runs without weights or a GPU. What it holds:
- the browser sends a server path after upload(); only a file inside Gradio's upload folder
  is read, so a crafted path cannot make the server open another file;
- HEIC, a broken file, a GPU quota error, a server failure and any other failure end on one
  plain sentence, never a traceback, and the page stays usable;
- a failure on the server's side never blames the photo;
- the photo shown is the loaded one (upright, capped), saved beside a copy with the lines
  burnt in for "Unduh foto bergaris";
- changing the surface or the rate does not spend another analysis.

Run: python tests/test_measure.py
"""
import os
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import httpx
import torch
from gradio.route_utils import delete_files_created_by_app
from PIL import Image
from spaces.zero import errors as zero

from pipeline_stubs import build
from gradio_app import measure
from src.utils import weights
from gradio_app.page import MESSAGES, page_data
from gradio_app.photo import PhotoError

failures = []
DATA = page_data()
root = Path(tempfile.mkdtemp())
measure.UPLOAD_ROOT = root / "uploads"
measure.OUT_DIR = root / "out"
measure.UPLOAD_ROOT.mkdir()
measure.OUT_DIR.mkdir()
calls = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def stub(result=None, error=None):
    def analyze(photo, surface=None):
        calls.append(surface)
        if error:
            raise error
        return result
    measure.models.analyze = analyze


def jpeg(name, folder=None, gps=False):
    path = (folder or measure.UPLOAD_ROOT) / name
    img = Image.new("RGB", (200, 200), (90, 90, 90))
    if gps:
        exif = Image.Exif()
        exif[0x8825] = {1: "S", 2: (7.0, 15.0, 0.0), 3: "E", 4: (112.0, 45.0, 0.0)}
        img.save(path, "JPEG", exif=exif)
    else:
        img.save(path, "JPEG")
    return str(path)


def act(state, data):
    return measure.act(state, data, {}, DATA)


stub(build(n_potholes=2))
html, state = act(dict(measure.START), {"type": "upload", "path": jpeg("IMG_0412.jpg")})
up = state.get("upload") or {}
check("an upload is measured and shown", up.get("state") == "measured" and state["id"] == up.get("id")
      and "Foto: IMG_0412.jpg" in html, str({k: up.get(k) for k in ("state", "id")}))
check("its ok holes start counted", state["used"] == [1, 2], str(state["used"]))
check("the shown photo and the lined copy are saved",
      Path(up.get("img", "")).is_file() and Path(up.get("drawn", "")).is_file())
check("the shown photo is the loaded one", Image.open(up["img"]).size == (200, 200))
check("the lined copy differs from the photo",
      Image.open(up["drawn"]).tobytes() != Image.open(up["img"]).tobytes())

before = len(calls)
html2, state2 = act(state, {"type": "surface", "value": "paving"})
html3, state3 = act(state2, {"type": "rate", "value": 600000})
check("surface and rate changes spend no analysis", len(calls) == before and "Tanpa biaya" in html2)
check("the upload stays on the page through those changes", state3.get("upload", {}).get("id") == up["id"])
_, reset = act(state3, {"type": "reset"})
check("Foto lain clears the upload", reset.get("upload") is None and reset["id"] is None)

outside = Path(tempfile.mkdtemp())
before = len(calls)
html, state = act(dict(measure.START), {"type": "upload", "path": jpeg("secret.jpg", outside)})
check("a path outside the upload folder is never read", len(calls) == before
      and state.get("error") == "unsupported_file" and "tidak bisa dibaca" in html)
html, state = act(dict(measure.START), {"type": "upload", "path": str(measure.UPLOAD_ROOT / ".." / "out" / "x.jpg")})
check("a path climbing out of the upload folder is refused", state.get("error") == "unsupported_file")
html, state = act(dict(measure.START), {"type": "upload"})
check("an upload with no path is refused", state.get("error") == "unsupported_file")

heic = measure.UPLOAD_ROOT / "IMG_0001.HEIC"
heic.write_bytes(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 64)
before = len(calls)
html, state = act(dict(measure.START), {"type": "upload", "path": str(heic)})
check("a HEIC gets the plain message and no analysis", len(calls) == before
      and state.get("error") == "unsupported_file" and 'class="drop"' in html)

stub(error=RuntimeError("ZeroGPU quota exceeded: 60s requested vs. 12s left"))
html, state = act(dict(measure.START), {"type": "upload", "path": jpeg("a.jpg")})
check("a GPU quota error says so", state.get("error") == "gpu_quota" and "Kuota GPU" in html)
stub(error=ValueError("boom"))
html, state = act(dict(measure.START), {"type": "upload", "path": jpeg("b.jpg")})
check("any other failure says so without blaming the photo", state.get("error") == "analysis_failed"
      and "Pengukuran gagal" in html and "boom" not in html)
stub(error=weights.WeightsMissing("No weights found at x.pt"))
html, state = act(dict(measure.START), {"type": "upload", "path": jpeg("w.jpg")})
check("missing weights say it is not the photo, and that the samples still open", state.get("error") == "model_missing"
      and "bukan karena fotonya" in html and "contoh" in html and "x.pt" not in html)
stub(error=zero.ZeroGPUQueueTimeout("No GPU was available after 60s"))
html, state = act(dict(measure.START), {"type": "upload", "path": jpeg("d.jpg")})
check("a busy server says it is not the photo", state.get("error") == "server_failed"
      and "bukan karena fotonya" in html and "No GPU" not in html)

stub(None)
html, state = act(dict(measure.START), {"type": "upload", "path": jpeg("c.jpg")})
check("a photo with no pothole says so", state["upload"]["state"] == "none" and "Tidak ada temuan" in html)

# Gradio answers an upload before it has finished moving the file into place (route_utils.py,
# move_uploaded_files_to_cache): on Windows whenever the same photo is sent twice.
stub(build())
whole = Path(jpeg("late.jpg", outside)).read_bytes()
for what, first in (("is not there yet", None), ("is half written", whole[:len(whole) // 2])):
    late = measure.UPLOAD_ROOT / f"late_{len(first or b'')}.jpg"
    if first:
        late.write_bytes(first)
    threading.Timer(0.25, late.write_bytes, [whole]).start()
    html, state = act(dict(measure.START), {"type": "upload", "path": str(late)})
    check(f"a photo that {what} is read once it is", state.get("error") is None, str(state.get("error")))

# The messages are the ones spaces 0.53.0 sends (zero/client.py, zero/wrappers/_wrappers.py). An
# error inside the GPU call arrives wrapped, with only its class name as the text.
def in_task(exc):
    return zero.ZeroGPUTaskException(type(exc).__name__, exc, "traceback")


KEYS = [
    ("unsupported_file", PhotoError("unsupported_file")),
    ("gpu_quota", RuntimeError("You have exceeded your GPU quota")),
    ("gpu_quota", zero.ZeroGPUQuotaExceeded("You have exceeded your free ZeroGPU quota (60s requested vs. 12s left)")),
    ("gpu_quota", zero.ZeroGPUQuotaExceeded("Space app has reached its GPU limit. Try re-running outside of examples")),
    ("gpu_quota", zero.ZeroGPUQuotaExceeded("You have exceeded your ZeroGPU runs limit")),
    ("server_failed", zero.ZeroGPUQueueTimeout("No GPU was available after 60s. Retry later")),
    ("server_failed", zero.ZeroGPUClientError("No GPU was available")),
    ("server_failed", zero.ZeroGPUTaskAborted("GPU task aborted while waiting for `analyze` task")),
    ("server_failed", RuntimeError("ZeroGPU API /schedule error: 500 (Internal Server Error)")),
    ("server_failed", httpx.ConnectError("Connection refused")),
    ("server_failed", torch.cuda.OutOfMemoryError("CUDA out of memory")),
    ("server_failed", MemoryError()),
    ("server_failed", in_task(torch.cuda.OutOfMemoryError("CUDA out of memory"))),
    ("model_missing", weights.WeightsMissing("No weights found")),
    ("model_missing", weights.WeightsDownloadFailed("Could not download x.pt")),
    ("analysis_failed", FileNotFoundError("upload gone")),
    ("analysis_failed", in_task(ValueError("boom"))),
    ("analysis_failed", KeyError("x")),
]
for key, exc in KEYS:
    got = measure.error_key(exc)
    check(f"{type(exc).__name__} \"{str(exc)[:45]}\" is {key}", got == key, got)
check("every key has its own sentence", {k for k, _ in KEYS} == set(MESSAGES), str(set(MESSAGES)))

# ── Original deletion, EXIF stripping, missing-file race and 24-hour pruning (C1) ──
seen_during_analyze = []


def spy_analyze(photo, surface=None):
    seen_during_analyze.append(gps_orig.exists())
    return build(n_potholes=2)


gps_orig = Path(jpeg("with_gps.jpg", gps=True))
check("fixture JPEG carries GPS EXIF", 0x8825 in Image.open(gps_orig).getexif())
measure.models.analyze = spy_analyze
html_gps, state_gps = act(dict(measure.START), {"type": "upload", "path": str(gps_orig)})
check("original upload is deleted right after it is read",
      not gps_orig.exists() and seen_during_analyze == [False], str(seen_during_analyze))
up_gps = state_gps.get("upload") or {}
saved_files = [Path(up_gps["img"]), Path(up_gps["drawn"])]
for h in up_gps.get("holes", []):
    if h.get("solid"):
        saved_files += [Path(h["solid"]["texture"]), Path(h["solid"]["height"])]
no_exif = all(not Image.open(p).getexif() and "exif" not in Image.open(p).info for p in saved_files)
check("saved copies carry no EXIF or GPS", no_exif and len(saved_files) >= 2, str(saved_files))

# Original is deleted on every failure inside UPLOAD_ROOT, never outside it.
stub(error=ValueError("boom"))
fail_orig = Path(jpeg("fail_del.jpg"))
act(dict(measure.START), {"type": "upload", "path": str(fail_orig)})
check("original upload is deleted even when analysis fails", not fail_orig.exists())

bad_orig = measure.UPLOAD_ROOT / "broken_del.jpg"
bad_orig.write_bytes(b"not a jpeg")
act(dict(measure.START), {"type": "upload", "path": str(bad_orig)})
check("unreadable upload inside upload folder is deleted", not bad_orig.exists())

heic_del = measure.UPLOAD_ROOT / "gone.heic"
heic_del.write_bytes(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 32)
act(dict(measure.START), {"type": "upload", "path": str(heic_del)})
check("HEIC upload inside upload folder is deleted", not heic_del.exists())

secret_file = Path(jpeg("keep_me.jpg", outside))
act(dict(measure.START), {"type": "upload", "path": str(secret_file)})
check("a file outside the upload folder is never deleted", secret_file.exists())

# Another visitor deleting a shared-hash file while we wait must ask to retry, not blame the file.
stub(build())
gone_path = measure.UPLOAD_ROOT / "deleted_by_other.jpg"
html_gone, state_gone = act(dict(measure.START), {"type": "upload", "path": str(gone_path)})
check("a missing upload ends on analysis_failed (coba lagi), not unsupported_file",
      state_gone.get("error") == "analysis_failed" and "Coba lagi" in html_gone and "tidak bisa dibaca" not in html_gone,
      f"{state_gone.get('error')} | {html_gone[:120]}")

# Gradio's own upload_file_set cleanup must not fail when an uploaded file is already gone.
fake_blocks = types.SimpleNamespace(blocks={}, temp_file_sets=[{str(gps_orig), str(gone_path)}])
try:
    delete_files_created_by_app(fake_blocks, age=None)
    gradio_ok = True
except Exception as exc:  # noqa: BLE001
    gradio_ok = str(exc)
check("Gradio's cleanup ignores already-deleted uploads", gradio_ok is True, str(gradio_ok))

# OUT_DIR pruning: copies older than 24 h are removed before saving a new one; newer copies stay.
old_copy = measure.OUT_DIR / "old_copy.jpg"
fresh_copy = measure.OUT_DIR / "fresh_copy.jpg"
old_copy.write_bytes(b"old")
fresh_copy.write_bytes(b"fresh")
now = time.time()
os.utime(old_copy, (now - 24 * 3600 - 60, now - 24 * 3600 - 60))
os.utime(fresh_copy, (now - 23 * 3600, now - 23 * 3600))
act(dict(measure.START), {"type": "upload", "path": jpeg("prune_trigger.jpg")})
check("OUT_DIR copies older than 24 hours are deleted before saving a new one", not old_copy.exists())
check("OUT_DIR copies under 24 hours stay intact", fresh_copy.exists())

# Drop zone states the retention behaviour under the size line.
start_html, _ = act(dict(measure.START), {"type": "reset"})
check("drop zone tells visitors original is deleted and copies are cleared after 24 h",
      "Foto asli dihapus setelah dibaca." in start_html and "Salinan tanpa data lokasi" in start_html
      and "24\u00a0jam" in start_html, start_html)

# ── Single source for server_failed and 120 s upload timeout (C2) ──
root_dir = Path(__file__).resolve().parent.parent
view_js = (root_dir / "gradio_app" / "view.js").read_text(encoding="utf-8")
check("page passes server_failed sentence on .ws-root",
      f'data-server-err="{MESSAGES["server_failed"]}"' in start_html)
check("view.js does not duplicate the server_failed sentence",
      MESSAGES["server_failed"] not in view_js and "serverErr" in view_js)
check("view.js sets a 120 s upload timeout", "120000" in view_js or "120_000" in view_js)

sys.exit(1 if failures else 0)
