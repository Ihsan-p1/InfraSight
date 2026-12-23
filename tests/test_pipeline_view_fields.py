"""Verification test: the result keeps what the workspace's details panel shows.

- area_source: the details panel says whether areas were laid on the road under the A4 sheet
  or card, or counted in pixels against the reference.

Run: python tests/test_pipeline_view_fields.py
"""
import sys

from pipeline_stubs import build, road_plane_stubbed

failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


with road_plane_stubbed():
    planed = build()
check("a road plane is named", planed.area_source == "road_plane", repr(planed.area_source))
counted = build()
check("counted pixels are named", counted.area_source == "pixels", repr(counted.area_source))
unscaled = build(with_reference=False)
check("an unscaled result names no source", unscaled.area_source is None, repr(unscaled.area_source))

sys.exit(1 if failures else 0)
