"""Verification test: the numbers and lines drawn on the photo.

Found by the 2026-12-19 audit: the discs scaled with the photo's width only, so they shrank on
square and portrait photos; a refused photo drew its marks in the colour of measured holes; and
the disc's place was worked out twice, once for the page and once for the downloaded copy.

Run: python tests/test_photo_marks.py
"""
import json
import re
import sys
from pathlib import Path

import cv2

from pipeline_stubs import build, focal_for_distance, scene
from gradio_app.page import page_data
from gradio_app.photo import Photo
from gradio_app.result_view import discs, points, to_view
from gradio_app.view import View

failures = []
DATA = page_data()


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def square(n, x, y, side):
    x, y, side = int(x), int(y), int(side)
    return dict(n=n, d=f"M{x} {y}L{x + side} {y}L{x + side} {y + side}L{x} {y + side}Z")


def on_screen(width, height, stage=(1048, 580)):
    """The disc's radius in CSS px once the photo fits the photo column at 1536 x 740."""
    _, _, r = discs(dict(box=[0, 0, width, height], holes=[square(1, width / 2, height / 2, 50)]))[1]
    return r * min(stage[0] / width, stage[1] / height)


sizes = {shape: on_screen(*shape) for shape in ((1280, 960), (960, 960), (960, 1280), (1280, 720))}
check("a disc reads the same size on every photo shape", max(sizes.values()) - min(sizes.values()) < 1.5
      and min(sizes.values()) > 11.5, str(sizes))
cx, cy, r = discs(dict(box=[0, 0, 1280, 960], holes=[square(1, 300, 300, 200)]))[1]
check("a disc sits up and left of its hole, not on it", cx < 300 and cy < 300 and (300 - cx) ** 2 + (300 - cy) ** 2 < (2 * r) ** 2)
cx, cy, r = discs(dict(box=[0, 0, 1280, 960], holes=[square(1, 0, 0, 500)]))[1]
check("a disc at the edge stays inside the photo", cx >= r and cy >= r)


def gap(place, d):
    """Clear space between a disc and an outline; 0 when it touches or covers it."""
    x, y, r = place
    return max(0.0, -cv2.pointPolygonTest(points(d), (float(x), float(y)), True) - r)


# Found by the independent audit on the real samples: a disc on the next hole's line, and a hole
# whose nearest number was another hole's.
index = json.loads((Path(__file__).parent.parent / "gradio_app" / "samples" / "index.json").read_text(encoding="utf-8"))
wrong, covering = [], []
for s in index:
    marks, places = s["holes"] + s.get("found", []), discs(s)
    for m in marks:
        near = min(places, key=lambda n: gap(places[n], m["d"]))
        if near != m["n"]:
            wrong.append((s["id"], m["n"], near))
        covering += [(s["id"], m["n"], o["n"]) for o in marks if o is not m and gap(places[m["n"]], o["d"]) == 0]
check("the number nearest each hole is its own", not wrong, str(wrong))
check("no number covers another hole", not covering, str(covering))


def photo(result):
    image, _, _ = scene(1)
    s = dict(to_view(result, Photo(image, focal_for_distance(1.0), "a.jpg"), "a"), id="s", img="x.jpg")
    return View(DATA, s, "asphalt", DATA["rate"], [h["n"] for h in s["holes"]]).photo(lambda rel: rel)


far_page = View(DATA, dict(to_view(build(focal=focal_for_distance(2.0)), Photo(scene(1)[0], focal_for_distance(1.0), "a.jpg"), "a"), id="s", img="x.jpg"),
                "asphalt", DATA["rate"], []).result()
far, ok, none = photo(build(focal=focal_for_distance(2.0))), photo(build()), photo(None)
check("a refused photo's marks are not drawn as measured holes", '<g class="found">' in far and 'class="hole"' not in far
      and "putus-putus" in far_page)
check("a refused photo's marks have a dark edge", 'class="hole-case"' in far)
check("no lines means no switch for them", 'data-ui="lines"' not in none and 'data-ui="lines"' in ok)
check("the photo tells the page its shape", re.search(r'<figure class="photo" style="--ar:1(\.0+)?"', ok) is not None, ok[:80])

sys.exit(1 if failures else 0)
