"""Verification test: the workspace page built from page data.

The page is what the owner approved (abc_desktop.html, then the Gradio spike). These checks
hold what a live photo can bring that the mockup's samples never did: no reference at all,
a card, a hostile file name; and the user's own input arriving from the
browser.

Run: python tests/test_view.py
"""
import copy
import re
import sys

import yaml

from pipeline_stubs import build, focal_for_distance, road_plane_stubbed, scene
from gradio_app.page import CONFIG, START, apply_action, method_page, page, page_data
from gradio_app.photo import Photo
from gradio_app.result_view import to_view
from gradio_app.fmt import idr as rp_text, nf
from gradio_app.view import View

failures = []
DATA = page_data()


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def sample(result, sid, name="Uji", **extra):
    image, _, _ = scene(1)
    s = to_view(result, Photo(image, focal_for_distance(1.0), "road.jpg"), name)
    return dict(s, id=sid, img="x.jpg", **extra)


def url(rel):
    return "/files/" + rel


three = build(n_potholes=3)
s3 = sample(three, "three")
SAMPLES = {"three": s3}

state = apply_action(dict(START), {"type": "sample", "id": "three"}, SAMPLES)
check("a sample starts with its holes counted", state["used"] == [1, 2, 3], str(state["used"]))
state = apply_action(state, {"type": "toggle", "n": 2, "on": False}, SAMPLES)
rate = state["rate"] or DATA["rate"]  # START leaves the rate to the configured one
v = View(DATA, s3, state["surface"], rate, state["used"])
want = sum(h["m2"] * rate for h in s3["holes"] if h["n"] in state["used"])
check("the total is the sum of the counted holes only", abs(v.total() - want) < 1e-6 and v.total() > 0,
      f"{v.total()} vs {want}")
html = page(state, SAMPLES, DATA, url)
big = re.search(r'id="big"[^>]*>([^<]*)<', html).group(1)
check("the headline is the rupiah of the counted holes", big.replace(" ", " ") ==
      "Rp " + f"{round(want):,}".replace(",", "."), big)

state = apply_action(state, {"type": "depth", "n": 1, "value": "4"}, SAMPLES)
paving = apply_action(state, {"type": "surface", "value": "paving"}, SAMPLES)
ph = page(paving, SAMPLES, DATA, url)
check("a non-asphalt surface shows no cost and no class", "Tanpa biaya" in ph and not re.search(r'class="sev [A-Z]', ph))

junk = [{"type": "nope"}, {"type": "toggle", "n": 99, "on": True}, {"type": "toggle", "n": "x", "on": True}, {"type": "toggle"},
        {"type": "toggle", "n": 1, "on": "no"},
        {"type": "rate", "value": "abc"}, {"type": "rate", "value": 0}, {"type": "rate", "value": 20_000_000},
        {"type": "rate"}, {"type": "surface", "value": "gravel"}, {"type": "sample", "id": "missing"},
        {"type": "sample"}, {}, None, "text"]
raised, changed = [], []
for action in junk:
    try:
        after = apply_action(copy.deepcopy(state), action, SAMPLES)
        if after != state:
            changed.append(action)
    except Exception as exc:  # noqa: BLE001
        raised.append((action, exc))
check("bad input from the browser never raises", not raised, str(raised))
check("bad input from the browser changes nothing", not changed, str(changed))
check("a good rate is taken", apply_action(state, {"type": "rate", "value": "600000"}, SAMPLES)["rate"] == 600000)

hostile = dict(s3, id="evil", name='<script>alert(1)</script>')
hp = page(dict(state, id="evil"), {"evil": hostile}, DATA, url)
check("a file name reaches the page as text", "<script>alert" not in hp and "&lt;script&gt;" in hp)
csv = View(DATA, dict(s3, name='=HYPERLINK("x")'), "asphalt", DATA["rate"], [1]).csv()
check("a file name that looks like a formula is defused in the CSV", "'=HYPERLINK" in csv
      and '"=HYPERLINK' not in csv, csv.splitlines()[1][:80])

start = page(dict(START), SAMPLES, DATA, url)
check("the drop zone names the formats that load", "JPG atau PNG" in start and "HEIC" not in start)
check("the file picker does not offer HEIC", "heic" not in re.search(r'<input id="photo"[^>]*>', start).group(0))

bare = sample(build(n_potholes=2, with_reference=False), "bare")
try:
    bp = page(dict(START, id="bare"), {"bare": bare}, DATA, url)
    check("a photo with no reference says so", "Tidak diukur" in bp and "Kertas A4 tidak ditemukan" in bp)
except Exception as exc:  # noqa: BLE001
    check("a photo with no reference says so", False, repr(exc))

sheet = sample(build(), "sheet")
sp = page(dict(START, id="sheet", used=[1]), {"sheet": sheet}, DATA, url)
check("the legend names the sheet", "Kertas A4, skala" in sp)
named = [w for w in ("koin", "kartu") if w in (sp + bp).lower()]
check("no page speaks of coins or cards, which the app does not read", not named, str(named))

upload = sample(build(), "up", name="IMG_0412.jpg")
up = page(dict(START, id="up", used=[1]), {"up": upload}, DATA, url)
check("an uploaded photo is not called a sample", "Contoh:" not in up and "IMG_0412.jpg" in up)

named = page(dict(START), {"m": dict(s3, id="m", thumb="t.jpg", name="Empat tanda, 4,1 m")}, DATA, url)
check("a sample name keeps its number and unit together", "4,1 m" in named and "4,1 m" not in named)
for sid, res in (("far2", build(focal=focal_for_distance(2.0))), ("none2", None), ("ok2", build())):
    sp = page(dict(START, id=sid, used=[1]), {sid: sample(res, sid)}, DATA, url)
    check(f"one Foto lain button on the {sid} page", sp.count('data-act="reset"') == 1, str(sp.count('data-act="reset"')))
start_html = page(dict(START), SAMPLES, DATA, url)
check("a number and its unit never break apart", not re.search(r"\d m[.,< ]", start_html + bp + page(
    dict(START, id="far3"), {"far3": sample(build(focal=focal_for_distance(2.0)), "far3")}, DATA, url)))

# CC BY needs the author, source and licence wherever a sample photo is shown, not only in
# the details panel, which exists for measured photos only.
SRC = dict(file="Pothole_16.JPG", owner="saras-project", project="pothole_dataset-t60ki",
           url="https://universe.roboflow.com/saras-project/pothole_dataset-t60ki")
for sid, res in (("far", build(focal=focal_for_distance(2.0))), ("plain", None), ("ok", build())):
    sp = page(dict(START, id=sid, used=[1]), {sid: sample(res, sid, source=SRC)}, DATA, url)
    check(f"a {sid} sample credits its photo once", sp.count("saras-project</") + sp.count("oleh saras-project") == 1
          and "CC BY 4.0" in sp and SRC["url"] in sp, sid)

# ── Rincian (owner, 2026-12-17: the ten-row table made people not want to read) ─────────
# One hole at a time: the verdict first (class, repair, cost), then figures as tiles, no table.


def sections(html):
    return re.findall(r'<section class="hole-detail"[^>]*data-n="(\d+)"([^>]*)>(.*?)</section>', html, re.S)


three_d = View(DATA, s3, "asphalt", DATA["rate"], [1, 2], {1: 4.0}).drawer()
secs = sections(three_d)
check("each hole gets its own block", [n for n, _, _ in secs] == ["1", "2", "3"], str([n for n, _, _ in secs]))
check("only the first hole shows at first", [("hidden" in attrs) for _, attrs, _ in secs] == [False, True, True])
check("a switcher names every hole", len(re.findall(r'data-ui="hole"', three_d)) == 3)
check("the details are no longer a table", "<table" not in three_d)
first = secs[0][2]
check("a hole's block opens with its class, repair and cost",
      first.index('class="sev') < first.index("P5") < first.index("Rp") < first.index("Luas"), first[:200])
one_d = View(DATA, sample(build(), "one"), "asphalt", DATA["rate"], [1]).drawer()
check("a single hole needs no switcher", 'data-ui="hole"' not in one_d and len(sections(one_d)) == 1)
paving_d = sections(View(DATA, s3, "paving", DATA["rate"], [1, 2]).drawer())[0][2]
check("a hole off asphalt has no class or cost", "di luar cakupan" in paving_d and "Rp" not in paving_d)
bare_d = secs[1][2]
check("a hole with no depth keeps its cost, and says what is missing", "Rp" in bare_d and "belum ada kelas" in bare_d
      and "Isi dalamnya" in bare_d and "Volume" not in bare_d and "P5" not in bare_d, bare_d[:200])
with road_plane_stubbed():
    far_r = build(focal=focal_for_distance(2.0))
far_d = View(DATA, sample(far_r, "farm"), "asphalt", DATA["rate"], [1]).drawer()
check("an unrated photo shows rough area and no rate field", "Luas kasar" in far_d and "rate-in" not in far_d)

# ── "Dari mana harga ini?" (same owner note: dense text in a narrow scrolling popover) ──
# A side panel like Rincian, the sum first, every fact of the approved price note kept.
pv = View(DATA, s3, "asphalt", DATA["rate"], [1, 2])
price = pv.price_body()
facts = ["PPN", "overlay", "HPS", DATA["rateInfo"]["item"], DATA["rateInfo"]["reg"],
         nf(DATA["metrics"]["area"]["med"], 1), "Hanya jalan aspal", "Tepi tambahan", "satu kabupaten"]
check("the price note keeps every fact", all(f in price for f in facts), str([f for f in facts if f not in price]))
check("the price note opens with the sum and each hole's cost",
      price.index(rp_text(pv.total())) < price.index("Sumber tarif") and all(rp_text(pv.cost(h)) in price for h in pv.shown()))
full = page(dict(state, rate=None), SAMPLES, DATA, url)
check("the price note is a side panel, not a popover",
      'data-drawer="price"' in full and 'data-pop="price"' not in full and 'data-drawer="detail"' in full)

# ── Config values match what the page states ──────────────────────────────────
cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
cfg_rate = cfg["repair"]["rate_per_m2_idr"]
cfg_limit = cfg["volumetric"]["max_camera_distance_m"]
method_html = method_page(DATA)
check("the configured rate is the Rp 512.000 SHSPK Gresik rate the page states",
      cfg_rate == 512000 and DATA["rate"] == 512000 and rp_text(512000) in price,
      f"config={cfg_rate}, page={DATA['rate']}")
limit_text = f"{nf(cfg_limit, 1)}\u00a0m"
check("the configured 1.5 m distance limit matches the limit the page states",
      cfg_limit == 1.5 and f"Dari lebih {limit_text}" in method_html and f"sampai {limit_text}" in method_html,
      f"config={cfg_limit}")

sys.exit(1 if failures else 0)
