"""Verification test: what one browser action does to the page's state, and what the page gives
view.js to work with.

Found by the 2026-12-19 audit: quick clicks were dropped and left the checkboxes opposite to
the total, a second failed upload left the page on "Mengukur foto…", the user's own rate went
back to the default on every photo, and cost changes were silent to a screen reader.

Run: python tests/test_page_actions.py
"""
import re
import sys
import tempfile
from pathlib import Path

from pipeline_stubs import build, focal_for_distance, scene
from gradio_app import measure
from gradio_app.page import START, apply_action, page, page_data
from gradio_app.photo import Photo
from gradio_app.result_view import to_view

failures = []
DATA = page_data()


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def sample(result, sid):
    image, _, _ = scene(1)
    return dict(to_view(result, Photo(image, focal_for_distance(1.0), "road.jpg"), "Uji"), id=sid, img="x.jpg")


three = build(n_potholes=3)
SAMPLES = {"three": sample(three, "three"), "one": sample(build(), "one")}
state = apply_action(dict(START), {"type": "sample", "id": "three"}, SAMPLES)

# The checkbox sends where it ended up, so a repeated or late action cannot invert a hole.
off = {"type": "toggle", "n": 2, "on": False}
once = apply_action(state, off, SAMPLES)
check("unticking a hole takes it out", once["used"] == [1, 3], str(once["used"]))
check("the same action twice ends the same", apply_action(once, off, SAMPLES)["used"] == [1, 3])
back = apply_action(once, {"type": "toggle", "n": 2, "on": True}, SAMPLES)
check("ticking it again puts it back", sorted(back["used"]) == [1, 2, 3], str(back["used"]))
check("a toggle that does not say on or off is ignored", apply_action(state, {"type": "toggle", "n": 2}, SAMPLES) == state)

# ── A typed depth ────────────────────────────────────────────────────────────────────────


def typed(start, value, n=1):
    return apply_action(start, {"type": "depth", "n": n, "value": value}, SAMPLES)


for value, want in (("4,5", 4.5), ("4.5", 4.5), (4.5, 4.5), (" 12 ", 12.0), ("0,1", 0.1), ("50", 50.0)):
    check(f"depth {value!r} is taken as {want} cm", typed(state, value)["depths"] == {1: want}, str(typed(state, value)["depths"]))
for value in ("0", "0,0", "50,1", "120", "-3", "4,55", "1e1", "nan", "inf", "abc", None, True, [4], {"a": 1}, "٤"):
    check(f"depth {value!r} is refused", typed(state, value) == state, str(typed(state, value)["depths"]))
check("a depth for a hole that is not there is refused", typed(state, "4", n=9) == state and typed(state, "4", n="x") == state)
filled = typed(typed(state, "4,5"), "3", n=2)
check("each hole keeps its own depth", filled["depths"] == {1: 4.5, 2: 3.0}, str(filled["depths"]))
check("an emptied field takes the depth back", typed(filled, "")["depths"] == {2: 3.0})
check("unticking a hole keeps its depth", apply_action(filled, off, SAMPLES)["depths"] == filled["depths"])
check("the next photo starts without depths", apply_action(filled, {"type": "sample", "id": "one"}, SAMPLES)["depths"] == {}
      and apply_action(filled, {"type": "reset"}, SAMPLES)["depths"] == {})
rough = dict(SAMPLES["three"], rated=False)
check("a photo with only rough areas takes no depth",
      apply_action(state, {"type": "depth", "n": 1, "value": "4"}, {"three": rough}) == state)

check("an id that is not text is ignored", apply_action(state, {"type": "sample", "id": [1]}, SAMPLES) == state)

rated = apply_action(state, {"type": "rate", "value": 777000}, SAMPLES)
check("the user's rate stays for the next sample", apply_action(rated, {"type": "sample", "id": "one"}, SAMPLES)["rate"] == 777000)
check("the user's rate stays after Foto lain", apply_action(rated, {"type": "reset"}, SAMPLES)["rate"] == 777000)
check("the surface starts over with each photo", apply_action(
    apply_action(state, {"type": "surface", "value": "paving"}, SAMPLES), {"type": "sample", "id": "one"}, SAMPLES)["surface"] == "asphalt")


def url(rel):
    return "/files/" + rel


# Uploads, with the analysis stubbed to fail: nothing here needs weights.
measure.UPLOAD_ROOT = Path(tempfile.mkdtemp())
bad = measure.UPLOAD_ROOT / "a.jpg"
bad.write_bytes(b"not a photo")
action = {"type": "upload", "path": str(bad)}
html1, s1 = measure.act(dict(measure.START, rate=777000), dict(action, seq=1), {}, DATA)
# Each browser upload writes a fresh copy (measure.upload deletes the original once read).
bad.write_bytes(b"not a photo")
html2, s2 = measure.act(s1, dict(action, seq=2), {}, DATA)
check("a second failed upload gives a different page, so Gradio draws it", html1 != html2 and "tidak bisa dibaca" in html2)
check("a failed upload keeps the user's rate", s1["rate"] == 777000 and s2["rate"] == 777000)


# view.js sends the next action only once the page carries the last one's number: Gradio's
# client now and then drops an answer that arrives while another is under way.
for seq, want in ((7, '"7"'), ("<b>", '"0"'), (None, '"0"'), (-3, '"0"')):
    echoed, _ = measure.act(dict(state), {"type": "toggle", "n": 2, "on": False, "seq": seq}, SAMPLES, DATA)
    check(f"the page carries the number of the action it answers ({seq!r})", f"data-seq={want}" in echoed)
ignored, _ = measure.act(dict(state), {"type": "nope", "seq": 9}, SAMPLES, DATA)
check("even an ignored action is answered, so the next one is not held up", 'data-seq="9"' in ignored)


def status(html):
    found = re.search(r'<p class="sr" role="status">([^<]*)</p>', html)
    return found.group(1) if found else None


full, less = page(state, SAMPLES, DATA, url), page(once, SAMPLES, DATA, url)
check("a cost change reaches a screen reader", status(full) and "Rp" in status(full) and status(full) != status(less),
      f"{status(full)!r} / {status(less)!r}")
check("the result has a heading", re.search(r'<h1 class="big" id="big" tabindex="-1">', full) is not None)
check("the photo is named by what it shows", 'aria-label="Foto jalan, 3 lubang ditandai"' in full)

import app  # noqa: E402  (after the stubs: it only builds the page, no model is loaded)
import gradio as gr  # noqa: E402

fn, upload_fn = list(app.demo.fns.values())[:2]
check("a measurement has its own queue, so it holds up nobody's clicks", fn.concurrency_id != upload_fn.concurrency_id
      and upload_fn.concurrency_limit == 1, f"{fn.concurrency_id} {upload_fn.concurrency_id} {upload_fn.concurrency_limit}")
check("quick clicks queue instead of being dropped", fn.trigger_mode == "multiple", str(fn.trigger_mode))
check("queued clicks run one at a time, in order", fn.concurrency_limit in (1, "default"), str(fn.concurrency_limit))
check("the head script declares Indonesian on the document",
      "document.documentElement.lang = 'id'" in app.FORCE_LIGHT, app.FORCE_LIGHT)

# Uploads belong on ws.measure, never on the click queue ws.act, without breaking `latest` or `.failure`.
upload_calls = []
real_upload = measure.upload


def spy_upload(path, rate=None):
    upload_calls.append(path)
    return dict(measure.START, rate=rate, error="unsupported_file")


measure.upload = spy_upload
try:
    evt = gr.EventData(None, {"type": "upload", "path": str(bad), "seq": 1})
    _, after_act = fn.fn(dict(measure.START), [0], evt)
    check("an upload sent to ws.act is refused without running upload",
          not upload_calls and after_act.get("error") is None and after_act.get("seq") == 1,
          f"calls={upload_calls}, state={after_act}")
    _, after_measure = upload_fn.fn(dict(measure.START), [0], gr.EventData(None, {"type": "upload", "path": str(bad), "seq": 2}))
    check("an upload sent to ws.measure runs upload",
          upload_calls == [str(bad)] and after_measure.get("seq") == 2,
          f"calls={upload_calls}, state={after_measure}")
    late_html, late_state = upload_fn.fn(dict(measure.START), [5], gr.EventData(None, {"type": "upload", "path": str(bad), "seq": 3}))
    check("a late upload answer still skips when a newer action already ran",
          late_html == gr.skip() and late_state == gr.skip(), f"{late_html!r} {late_state!r}")
finally:
    measure.upload = real_upload

fail_js = [getattr(d, "js", "") or "" for d in app.demo.fns.values()]
check("ws.measure keeps its failure handler for infrasight-fail",
      any("infrasight-fail" in js for js in fail_js), str(fail_js))

sys.exit(1 if failures else 0)
