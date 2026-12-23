"""Verification test: an analysis becomes the page data the approved desktop view reads.

The keys match what gradio_app/view.py reads for the workspace page, less every figure
that needs a depth (tests/test_no_photo_depth.py). A water note never comes from the pipeline; one
written for a sample always says it was noted by hand.

Run: python tests/test_result_view.py
"""
import json
import re
import sys

from pipeline_stubs import build, focal_for_distance, road_plane_stubbed, scene
from gradio_app.photo import Photo
from gradio_app.result_view import to_view

failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def photo(focal=None):
    image, _, _ = scene(1)
    return Photo(rgb=image, focal_35mm=focal, name="road.jpg")


def inside(d, box):
    x, y, w, h = box
    nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", d)]
    return all(x <= px <= x + w and y <= py <= y + h for px, py in zip(nums[::2], nums[1::2]))


two = build(n_potholes=2)
v = to_view(two, photo(focal_for_distance(1.0)), "Dua lubang")
check("a measured photo is in the measured state", v["state"] == "measured" and v["rated"])
check("two holes in, two holes out, numbered from 1", [h["n"] for h in v["holes"]] == [1, 2])
r0, h0 = two.potholes[0].repair, v["holes"][0]
check("patch sides and area come from the repair advice", (h0["len"], h0["wid"], h0["m2"]) ==
      (r0.patch_length_cm, r0.patch_width_cm, r0.patch_area_m2), str(h0))
check("the diameter is the equal-area circle's, in mm", abs(h0["dia"] - 112.8) < 0.1, str(h0["dia"]))
check("the sheet is drawn by its outline", inside(v["ref"]["d"], v["box"]) and set(v["ref"]) == {"d"}, str(v["ref"]))
check("a photo with lens data says so", v["exif"] is True and abs(v["focal"] - focal_for_distance(1.0)) < 1e-9)
check("counted pixels are not the road plane", v["corners"] is False)
check("the box is the whole photo", v["box"] == [0, 0, 200, 200], str(v["box"]))
check("every outline stays inside the photo", all(inside(h["d"], v["box"]) for h in v["holes"]))

far = to_view(build(focal=focal_for_distance(2.0)), photo(), "Jauh")
check("a far photo is refused with its distance and its sheet",
      far["state"] == "refused" and abs(far["dist"] - 2.0) < 0.02 and far["ref"]
      and not far["rated"] and "2.0 m" in far["reason"], str({k: far.get(k) for k in ("state", "dist", "reason")}))
check("a refused photo still shows where the holes are",
      len(far["found"]) == 1 and far["found"][0]["n"] == 1 and inside(far["found"][0]["d"], far["box"]))

bare = to_view(build(n_potholes=2, with_reference=False), photo(), "Tanpa acuan")
check("no reference is refused with no distance", bare["state"] == "refused" and bare["dist"] is None
      and bare.get("ref") is None and len(bare["found"]) == 2)

empty = to_view(None, photo(), "Kosong")
check("no pothole is the none state", empty["state"] == "none" and empty["holes"] == []
      and not empty["rated"] and empty["box"] == [0, 0, 200, 200])

with road_plane_stubbed():
    planed = build(focal=focal_for_distance(2.0))
pv = to_view(planed, photo(), "Bidang jalan")
check("past the tested distance a road-plane result is measured but not rated",
      pv["state"] == "measured" and not pv["rated"] and pv["corners"] is True)

plain = json.dumps(to_view(two, photo(), "Dua lubang"), ensure_ascii=False).lower()
check("the pipeline never writes a water note", "air" not in plain and "water" not in plain)
noted = to_view(two, photo(), "Berair", note="Lubang berisi air")
check("a sample's own note says it was noted by hand", noted["note"] == "Lubang berisi air (dicatat manual)")
check("no note means none", v.get("note") is None)

sys.exit(1 if failures else 0)
