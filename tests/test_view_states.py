"""Verification test: what the page says is true in every state, not only on the samples.

Found by the 2026-12-19 wording audit: an unreadable hole was headlined "Rp 0", a class was
credited to Tabel 3 where the table has none, the price note described the Gresik rate after
the user typed their own, and the distance notes said things the code does not do.

Run: python tests/test_view_states.py
"""
import copy
import re
import sys

from pipeline_stubs import build, focal_for_distance, scene
from gradio_app.page import method_page, page_data
from gradio_app.photo import Photo
from gradio_app.result_view import to_view
from gradio_app.view import View

failures = []
DATA = page_data()
RATE = DATA["rate"]


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def sample(result, **extra):
    image, _, _ = scene(1)
    return dict(to_view(result, Photo(image, focal_for_distance(1.0), "road.jpg"), "IMG_1.jpg"),
                id="s", img="x.jpg", **extra)


def a4(holes=1, **hole):
    """A rated A4 photo; `hole` overrides figures of its first hole."""
    s = copy.deepcopy(sample(build(n_potholes=holes)))
    s.update(corners=True)
    s["holes"][0].update(hole)
    return s


def view(s, used=None, surface="asphalt", rate=RATE, deep=4.0):
    """Every hole `deep` cm deep by ruler, or {n: cm}, or None where nobody measured."""
    depths = deep if isinstance(deep, dict) else {} if deep is None else {h["n"]: deep for h in s["holes"]}
    return View(DATA, s, surface, rate, [h["n"] for h in s["holes"]] if used is None else used, depths)


def text(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).replace("\u00a0", " ")


# ── Nothing to count is not "Rp 0" ────────────────────────────────────────────
# ── No ruler, no class ───────────────────────────────────────────────────────
bare = view(a4(holes=2), deep=None)
words = text(bare.result() + bare.drawer())
check("without a depth there is a cost but no class, method or volume", "Rp" in bare.headline()[0] and not re.search(r'class="sev (Rendah|Sedang|Tinggi)', bare.result() + bare.drawer())
      and "liter" not in words and "P5" not in words and "Aspal dingin" not in words, words[:300])
check("the page says to measure it", "Ukur titik terdalam dengan penggaris" in words)
check("the CSV leaves them empty", bare.csv().splitlines()[1].split(";")[7:11] == ["", "", "", ""], bare.csv().splitlines()[1])
check("every hole has its own depth field", re.findall(r'data-depth="(\d)"', bare.table()) == ["1", "2"])
part = view(a4(holes=2), deep={1: 6.0})
check("a class for one hole of two is not called the worst of the photo", "Kelas terberat" not in part.result() and 'class="sev' in part.table())
check("a depth deeper than half the width asks about the unit", "bukan mm" in view(a4(), deep=40.0).table() and "bukan mm" not in view(a4(), deep=4.0).table())
check("the typed depth is in the field, in the print and in the CSV", 'value="4,0"' in view(a4()).table()
      and '<span class="print-only">4,0</span>' in view(a4()).table() and ";4,0;0,2;" in view(a4()).csv(), view(a4()).csv().splitlines()[1])
check("a screen reader hears the class", "Kelas" in view(a4()).spoken() and "Kelas" not in bare.spoken())
none_ticked = view(a4(holes=2), used=[])
r = text(none_ticked.result())
check("no hole ticked asks for one, not Rp 0", "Rp 0" not in r and "Pilih lubang dulu" in r, r[:160])

# ── The class names its real source ───────────────────────────────────────────
wide = view(a4(dia=788.0, area=4877.0)).drawer()
check("a hole over 75 cm cites the clause that rates it", "9.15.2 b" in wide and "Tabel 3;" not in wide)
check("and says how many holes it counts as", "dihitung sebagai 1,0 lubang" in text(wide), text(wide)[:300])
check("the CSV carries that number, 1 for an ordinary hole, none without a class",
      [view(a4(**k), deep=d).csv().splitlines()[1].split(";")[-1] for k, d in
       (({"dia": 1596.0, "area": 20000.0}, 4.0), ({}, 4.0), ({}, None), ({}, 0.9))] == ["4,0", "1,0", "", ""],
      view(a4(dia=1596.0, area=20000.0)).csv().splitlines()[1])
check("every CSV row has as many cells as the header", {len(x.split(";")) for x in view(a4(holes=2)).csv().split("\n\n")[0].splitlines()} == {16})
check("an ordinary hole is not told it counts as one", "dihitung sebagai" not in text(view(a4()).drawer()))
small = view(a4(), deep=0.9)
check("a hole under the table has no invented class", "kecil" not in text(small.result() + small.drawer()).lower().replace("terkecil", "")
      and "bawah batas" in text(small.result()), text(small.result())[:200])
check("levelling says it is priced as patching", "P6" in small.price_body() and "P6" not in view(a4()).price_body())

# ── The user's own rate is not Gresik's ───────────────────────────────────────
own = view(a4(), rate=400000)
check("the price note says what the Gresik list covers is Gresik's", own.price_body().count("(tarif bawaan Gresik)") == 2)
check("the default rate needs no such label", "(tarif bawaan Gresik)" not in view(a4()).price_body())
check("the CSV does not claim what the user's rate covers", "AC-WC" not in own.csv() and "AC-WC" in view(a4()).csv())

# ── References ────────────────────────────────────────────────────────────────
rough = view(dict(a4(), rated=False, corners=False))
check("a rough result says what to do next", "dengan keempat sudut kertas terlihat jelas" in text(rough.result()))
check("a rough result takes no depth", "data-depth" not in rough.table() and "Dalam" not in text(rough.result() + rough.drawer()))

# ── Distance and detection ────────────────────────────────────────────────────
far = view(sample(build(focal=focal_for_distance(2.0))))
check("a far refusal gives both reasons", "Kemiringan jalan juga tidak terbaca" in far.note() and "Batasnya" not in far.note())
empty = text(view(sample(None)).result())
check("finding nothing is said as the model's result", "Model tidak menemukan lubang" in empty and "Tidak ada lubang" not in empty, empty)
bare = text(view(sample(build(with_reference=False))).result())
check("a missing sheet is said as not found", "Kertas A4 tidak ditemukan" in bare)
check("marks are called holes everywhere", "tanda" not in text(far.result() + rough.result()).replace("tandanya", ""))
check("the method page owns up to false marks", "24 tanda" in method_page(DATA))
check("and says why it reads no depth from the photo", "Kenapa dalamnya tidak dibaca dari foto" in method_page(DATA) and "10,6" in method_page(DATA))

# ── Figures ───────────────────────────────────────────────────────────────────
v = view(a4())
check("the volume says how it was worked out, and that it is rough", "× dalam × 0,58" in text(v.drawer()) and "≈ 0,2 liter" in text(v.drawer())
      and "0,58" in v.csv(), text(v.drawer())[:400])
check("the patch area reads the same in both panels",
      set(re.findall(r"0,\d{3,}", text(v.drawer()))) == set(re.findall(r"0,\d{3,}", text(v.price_body()))),
      f"{re.findall(r'0,[0-9]{3,}', text(v.drawer()))} {re.findall(r'0,[0-9]{3,}', text(v.price_body()))}")
check("the sum says it was worked out before rounding", "sebelum dibulatkan" in v.price_body())
check("a rectangle is not called a square", not re.search(r"persegi(?! panjang)", v.price_body() + v.csv() + method_page(DATA)))
big = a4(holes=2)
big.update(rated=False)
big["holes"][0]["area"], big["holes"][1]["area"] = 8030.0, 4880.0
foot = text(re.search(r"<tfoot>.*</tfoot>", view(big).table()).group(0))
check("a total keeps its rows' unit", "12.910 cm²" in foot, foot)
check("one counted hole is not the worst of several", "terberat" not in view(a4()).result()
      and "terberat" in view(a4(holes=2)).result())

# ── Report ────────────────────────────────────────────────────────────────────
two = view(a4(holes=2)).drawer()
check("the printed details name each hole", re.findall(r'<h3 class="print-only">(Lubang \d)</h3>', two) == ["Lubang 1", "Lubang 2"])

# ── Which part is which (owner, 2026-12-19: no dividers, so the details were hard to read) ──
box = re.search(r'<div class="hole-box">(.*?)</div><!-- /hole-box -->(.*)', two, re.S)
check("what belongs to one hole sits in its own frame", box is not None
      and "Ukuran lubang 1" in box.group(1) and "Tambalan lubang 2" in box.group(1))
check("the rate and the measuring sit outside it, named for the whole photo", box is not None
      and "Tarif untuk semua lubang" in box.group(2) and "Pengukuran foto" in box.group(2))
single = view(a4()).drawer()
check("one hole needs no number or 'semua'", "Ukuran lubang<" in single and "semua lubang" not in single)

many = a4()
many["holes"] = [dict(copy.deepcopy(many["holes"][0]), n=i) for i in range(1, 9)]
tabs = re.findall(r'<button type="button" data-ui="hole"[^>]*aria-label="(Lubang \d)">(\d)</button>', view(many).drawer())
check("past six holes the tabs carry the number, named in full for a screen reader", len(tabs) == 8, str(tabs))

check("the printed report names the surface the person chose",
      '<p class="print-only">Permukaan jalan: Paving</p>' in view(a4(), surface="paving").result())

# ── Independent audit, 2026-12-19: a first-time reader and a code reviewer ───────────────
paved = text(view(a4(holes=2), used=[], surface="paving").result())
check("paving says why there is no cost even with nothing ticked", "Tanpa biaya" in paved and "Pilih lubang" not in paved, paved[:120])
for surf in ("concrete", "paving"):
    hint = text(view(a4(), surface=surf, deep=None).depth_hint())
    check(f"{surf} depth hint promises volume, not a class",
          hint.strip() == "Dalam tidak terbaca dari foto. Ukur titik terdalam dengan penggaris, lalu isi kolom Dalam untuk mendapat volume.",
          hint)
check("asphalt depth hint still promises class and volume",
      "untuk mendapat kelas dan volume." in text(view(a4(), surface="asphalt", deep=None).depth_hint()))
check("the price note says the area is the patch's", "Tambalan 1, 0,0100 m²" in text(view(a4()).price_body()), text(view(a4()).price_body())[:200])
check("the filling is marked as outside the price", "tidak masuk biaya" in view(a4()).drawer())
check("the class says what it is made from", "titik terdalam dan garis tengah" in view(a4()).drawer())
for who, v in (("paving", view(a4(), surface="paving")),):
    check(f"{who} shows no rate, which prices nothing there", "rate-in" not in v.drawer() and "Biaya =" not in v.drawer())
    check(f"{who} has no price explanation in the CSV", "Tarif" not in v.csv() and "RAB" in v.csv(), v.csv().splitlines()[-1])
check("an unticked photo keeps its rate field", "rate-in" in view(a4(), used=[]).drawer())
for metres, want in ((1.52, "sedikit di atas 1,5 m"), (1.6, "sekitar 1,6 m")):
    edge = a4()
    edge.update(rated=False, dist=metres)
    check(f"{metres} m is not described as the limit itself", want in text(view(edge).note()) and "sekitar 1,5 m." not in text(view(edge).note()), text(view(edge).note()))
check("the total names its size in both units past 1 m²", "12.910 cm² (1,29 m²)" in foot, foot)
out = view(a4(holes=2), used=[1]).photo(lambda rel: rel)
check("the legend explains a hole that is not counted", "Tidak dihitung" in out and "Tidak dihitung" not in view(a4(holes=2)).photo(lambda rel: rel))

# ── 3D view (2026-12-20) ─────────────────────────────────────────────────────────────────
def with_3d(s):
    for h in s["holes"]:
        h["solid"] = dict(texture=f"t{h['n']}.jpg", height=f"h{h['n']}.png", w=40.0, d=30.0 + h["n"])
    return s


solid = view(with_3d(a4(holes=2))).photo(lambda rel: "/files/" + rel)
check("a photo drawn to scale offers Foto and 3D", 'data-v="photo" aria-pressed="true">Foto<' in solid and ">3D<" in solid)
check("its files are served addresses", "/files/t1.jpg" in solid and "/files/h2.png" in solid)
check("the 3D view says what is estimated", "Lekuk dasarnya perkiraan" in solid)
check("and where its depth is from", "dalamnya dari penggaris Anda" in solid and "terdalam 4,0" in solid.replace("\u00a0", " "))
guess = view(with_3d(a4(holes=2)), deep={1: 4.0}).photo(lambda rel: rel)
check("a hole nobody measured is drawn as an example, with no figure", "dalam belum diukur" in guess and "dalamnya contoh" in guess
      and "</i>terdalam</span>" in guess)
check("no surface, no 3D switch", ">3D<" not in view(a4(holes=2)).photo(lambda rel: rel))
rough = with_3d(a4(holes=2))
rough["rated"] = False
check("a rough result offers no 3D", ">3D<" not in view(rough).photo(lambda rel: rel))
one_used = view(with_3d(a4(holes=2)), used=[1], deep={1: 4.0}).photo(lambda rel: rel)
check("3D offers only counted holes and drops the switcher when one stays",
      "t1.jpg" in one_used and "t2.jpg" not in one_used and 'data-ui="solid-hole"' not in one_used
      and 'data-span="40.0"' in one_used and "</i>4,0" in one_used.replace("\u00a0", " "),
      one_used[:300])
none_used = view(with_3d(a4(holes=2)), used=[]).photo(lambda rel: rel)
check("with no hole counted, no 3D view is offered", ">3D<" not in none_used and 'class="solid"' not in none_used)

sys.exit(1 if failures else 0)
