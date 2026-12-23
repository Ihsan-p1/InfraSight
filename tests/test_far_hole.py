"""Guard: the 1.5 m limit holds for each hole, not only for the A4 sheet.

Class and cost stop at 1.5 m because areas are off by more beyond it. Until 2026-12-23 only the
sheet's distance was checked: in one held-out photo the sheet lay 0.97 m away and two of the three
holes 1.87 and 3.53 m, and those two made Rp 310.121 of the Rp 458.664 shown. A hole past the
limit now keeps its rough area and gets no class, no cost and no place in the total.

The distance is read off the road plane. A photo without one (areas counted in pixels) still
goes by the sheet alone.

Run: python tests/test_far_hole.py
"""
import copy
import re
import sys

import numpy as np

from pipeline_stubs import IMAGE_SIZE, build, focal_for_distance, road_plane_stubbed
from gradio_app.page import START, apply_action, page, page_data
from gradio_app.photo import Photo
from gradio_app.result_view import to_view
from gradio_app.view import View
from gradio_app.fmt import nf
from src.core.road_plane import RoadPlane, distance_m

DATA = page_data()
RATE = DATA["rate"]
failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


# ── The distance itself, against a road whose geometry is known ───────────────
down = RoadPlane(np.array([0.0, 0.0, 1.0]), 1.0, 100.0, 100.0, 100.0)  # 1 m above, looking straight down
centre, aside = np.zeros((200, 200), np.uint8), np.zeros((200, 200), np.uint8)
centre[95:106, 95:106] = 1
aside[95:106, 170:181] = 1  # 75 px right at 100 px focal: 0.75 m along the road, 1.25 m from the camera
check("straight below is the camera's height", abs(distance_m(down, centre) - 1.0) < 0.01, str(distance_m(down, centre)))
check("0.75 m to the side is 1.25 m away", abs(distance_m(down, aside) - 1.25) < 0.01, str(distance_m(down, aside)))

# ── From the pipeline to the page data ────────────────────────────────────────
photo = Photo(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8), focal_for_distance(1.0), "x.jpg")
with road_plane_stubbed():
    result = build(n_potholes=3)
check("every hole carries its distance", all(0.9 < p.distance_m < 1.5 for p in result.potholes), str([p.distance_m for p in result.potholes]))
check("no road plane, no distance", build().potholes[0].distance_m is None)
near = to_view(result, photo, "Tiga lubang")
check("holes within the limit are not far", near["rated"] and not any(h["far"] for h in near["holes"]))
result.potholes[0].distance_m, result.potholes[2].distance_m = 1.87, 1.52
mixed = to_view(result, photo, "Tiga lubang")
check("a hole past the limit is far though the sheet is near", mixed["rated"] and [h["far"] for h in mixed["holes"]] == [True, False, True])
mixed.update(id="mix", img="x.jpg", thumb=None, drawn=None, source=None, measured="2026-12-23")
unrated = to_view(result, photo, "Jauh", max_distance_m=0.5)
check("a photo that is far as a whole keeps its own rule", not unrated["rated"] and not any(h["far"] for h in unrated["holes"]))


def view(s, used=(1, 2, 3), depths=None, surface="asphalt"):
    return View(DATA, s, surface, RATE, list(used), depths)


def text(markup):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", markup).replace("\u00a0", " "))


# ── What the user sees ────────────────────────────────────────────────────────
v = view(mixed, depths={1: 5.0, 2: 5.0})
m2 = mixed["holes"][1]["m2"]
check("only the near hole is priced", abs(v.total() - m2 * RATE) < 1e-6 and v.cost(mixed["holes"][0]) is None)
check("the headline counts one hole", "tambal 1 lubang" in v.headline()[1], v.headline()[1])
check("a depth typed for a far hole gives no class", v.sev(mixed["holes"][0]) is None and v.sev(mixed["holes"][1]) is not None)
rows = re.findall(r'<tr data-n="(\d)".*?</tr>', v.table(), re.S)
row1 = re.search(r'<tr data-n="1".*?</tr>', v.table(), re.S).group(0)
check("its row stays, with a rough area and the reason", rows == ["1", "2", "3"] and "≈" in row1 and "terlalu jauh, sekitar 1,9 m" in text(row1), text(row1))
check("its row has nothing to tick or fill in", "<input" not in row1, row1)
row3 = text(re.search(r'<tr data-n="3".*?</tr>', v.table(), re.S).group(0))
check("1,52 m is not described as the limit itself", "sedikit di atas 1,5 m" in row3, row3)
note = text(v.note())
check("the note names the holes and says what to do", "Lubang 1 dan 3 lebih dari 1,5 m dari kamera." in note and "Foto ulang" in note, note)
check("and the usual note is still there", f"meleset sekitar {nf(DATA['metrics']['area']['med'])}" in note, note)
check("no note of the kind on a near photo", "dari kamera" not in text(view(near | {"id": "n"}).note()))
check("the depth hint goes once every near hole has a depth", view(mixed, depths={2: 5.0}).depth_hint() == "" and view(mixed).depth_hint() != "")
check("the photo draws it as not counted", v.photo(lambda rel: rel).count('class="hole out"') == 2)
details = text(re.search(r'<section class="hole-detail" data-n="1".*?</section>', v.drawer(), re.S).group(0))
check("its details give the rough area, no patch and no cost", "Luas kasar" in details and "Tambalan" not in details and "Rp" not in details
      and "terlalu jauh" in details, details)
line = v.csv().splitlines()[1].split(";")
check("its CSV row has the area, the reason and no cost", line[4:6] == ["1", "tidak"] and line[6] and line[9] == "terlalu jauh" and line[11] == "" and line[13:] == ["", "", ""], str(line))
check("the price note leaves it out", "Tambalan 1," not in text(v.price_body()) and "Tambalan 2," in text(v.price_body()))
solid = copy.deepcopy(mixed)
for h in solid["holes"]:
    h["solid"] = dict(texture="t.jpg", height="h.png", w=10, d=10)
drawn = re.search(r'data-holes="(.*?)"', view(solid).photo(lambda rel: rel))
check("the 3D view leaves it out", drawn is not None and drawn.group(1).count("texture") == 1, drawn and drawn.group(1)[:200])

alone = copy.deepcopy(mixed)
for h in alone["holes"]:
    h.update(far=True, dist=2.0)
big, cap = view(alone).headline()
check("with every hole too far the headline says so, not 'tick a hole'", big == "Tanpa biaya" and "1,5" in cap and "Centang" not in cap, f"{big} {cap}")
check("and there is no price note", "Dari mana harga" not in view(alone).result() and "Kelas t" not in view(alone).result())

state = apply_action(dict(START, id="mix", used=[1, 2, 3]), {"type": "toggle", "n": 1, "on": True}, {"mix": mixed})
check("a browser cannot tick it into the total", f"{round(m2 * RATE):,}".replace(",", ".") in text(page(state, {"mix": mixed}, DATA, lambda rel: rel)))

sys.exit(1 if failures else 0)
