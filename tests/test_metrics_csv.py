"""Guard: the figures in metrics.json, the method page, docs/ACCURACY.md and README match docs/evaluation/*.csv.

`scripts/evaluate_area.py` produces `docs/evaluation/a4_area.csv` and `marks.csv` from the
held-out test photos through the shipped pipeline. This test checks that the committed CSV carries no local
paths or private references, that `gradio_app/metrics.json` equals the summary computed from
that CSV, and that `gradio_app/page.py` shows the same figures and assumption note.

Run: python tests/test_metrics_csv.py
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from gradio_app.page import method_page, page_data  # noqa: E402
from scripts.evaluate_area import summarize_marks, summarize_rows  # noqa: E402

CSV_PATH = ROOT / "docs" / "evaluation" / "a4_area.csv"
METRICS_PATH = ROOT / "gradio_app" / "metrics.json"
ASSUMPTION_NOTE = (
    "Garis tangan itu memakai anggapan lensa dan kemiringan yang sama dengan aplikasi, "
    "jadi salah di sana tidak terlihat di angka ini."
)

failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


check("the committed evaluation CSV exists", CSV_PATH.is_file(), str(CSV_PATH))
raw = CSV_PATH.read_text(encoding="utf-8")
raw += CSV_PATH.with_name("marks.csv").read_text(encoding="utf-8")
check(
    "neither table carries a local path",
    not re.search(r"[A-Za-z]:\\|/Users/|/home/|data/processed|/|\\", raw, re.I),
)

with CSV_PATH.open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
check("the CSV has per-hole rows", len(rows) > 0, str(len(rows)))
check("photo names in the CSV have no directory separators", all("/" not in r["photo"] and "\\" not in r["photo"] for r in rows))

got = summarize_rows(rows)
metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
area = metrics["area"]
ref = metrics["ref"]
found = metrics["found"]

check("area.n matches the CSV", area.get("n") == got["area_n"], f"{area.get('n')} vs {got['area_n']}")
check("area.photos matches the CSV", area.get("photos") == got["area_photos"], f"{area.get('photos')} vs {got['area_photos']}")
check("area.med matches the CSV", area.get("med") == got["area_med"], f"{area.get('med')} vs {got['area_med']}")
check("area.p90 matches the CSV", area.get("p90") == got["area_p90"], f"{area.get('p90')} vs {got['area_p90']}")
check("area.near matches the CSV", area.get("near") == got["near_med"], f"{area.get('near')} vs {got['near_med']}")
check("area.nearN matches the CSV", area.get("nearN") == got["near_n"], f"{area.get('nearN')} vs {got['near_n']}")
check(
    "area.nearPhotos matches the CSV",
    area.get("nearPhotos") == got["near_photos"],
    f"{area.get('nearPhotos')} vs {got['near_photos']}",
)
check("ref.a4 matches the CSV", ref.get("a4") == got["ref_med"], f"{ref.get('a4')} vs {got['ref_med']}")
check("ref.a4n matches distinct photos in the CSV", ref.get("a4n") == got["ref_total"], f"{ref.get('a4n')} vs {got['ref_total']}")
check("found.a4hit matches the CSV", found.get("a4hit") == got["a4_hit"], f"{found.get('a4hit')} vs {got['a4_hit']}")
check("found.a4 matches the CSV", found.get("a4") == got["a4_total"], f"{found.get('a4')} vs {got['a4_total']}")

with (CSV_PATH.with_name("marks.csv")).open(encoding="utf-8", newline="") as f:
    marks = summarize_marks(list(csv.DictReader(f)))
a4, rgbd = marks["a4"], marks["pothrgbd"]
check("both evaluation tables count the same A4 holes", (a4["found"], a4["holes"]) == (got["a4_hit"], got["a4_total"]), str(a4))
want = dict(hit=a4["found"] + rgbd["found"], total=a4["holes"] + rgbd["holes"], photos=a4["photos"] + rgbd["photos"], false=a4["false"] + rgbd["false"])
check("found and false marks match the table", {k: found[k] for k in want} == want, f"{found} vs {want}")
check("the outline figures match the table", metrics["outline"] == {"n": rgbd["found"], "med": rgbd["med"], "p90": rgbd["p90"]}, f"{metrics['outline']} vs {rgbd}")

html = method_page(page_data())
check(
    "the method page names both holes and photos beside the near figure",
    f"{got['near_n']} lubang di {got['near_photos']} foto" in html,
)
check("the method page counts distinct A4 photos for scale", f"{got['ref_total']} foto" in html)
other = found["other"]
check("the method page owns up to missed holes on an unfamiliar camera", f"{other['hit']} dari {other['total']}" in html and "lubang yang tidak ditandai tidak ikut dihitung" in html)
check("the method page includes the shared lens/tilt assumption sentence", ASSUMPTION_NOTE in html)

accuracy = (ROOT / "docs/ACCURACY.md").read_text(encoding="utf-8")
check(
    "ACCURACY.md quotes the same A4 overall area figures",
    f"median error {got['area_med']:.1f}%, 9 in 10 under {got['area_p90']}%, over {got['area_n']} holes ({got['area_photos']} distinct photos)"
    in accuracy,
)
check(
    "ACCURACY.md quotes the same A4 near area figure, holes and photos",
    f"{got['near_med']:.1f}% for the {got['near_n']} rated holes up to 1.5 m away ({got['near_photos']} photos)"
    in accuracy,
)
check(
    "ACCURACY.md quotes the same A4 scale error and distinct photo count",
    f"median error {got['ref_med']:.1f}% of the area, {got['ref_total']} distinct photos" in accuracy,
)
check(
    "ACCURACY.md quotes the same A4 holes-found count",
    f"{got['a4_hit']} of {got['a4_total']} ({got['photos']} distinct photos)" in accuracy,
)

check("ACCURACY.md quotes the same PothRGBD and false-mark counts",
      f"{rgbd['found']} of {rgbd['holes']} ({rgbd['photos']} photos), {rgbd['false']} false marks" in accuracy
      and f"with {a4['false']} marks that match no labelled hole" in accuracy
      and f"median error {rgbd['med']}% of its area, 9 in 10 under {rgbd['p90']}%" in accuracy)
check("ACCURACY.md quotes the same figures for another person's photos",
      f"{other['hit']} of {other['total']} ({other['photos']} photos)" in accuracy)

readme = (ROOT / "README.md").read_text(encoding="utf-8")
check("the README's one accuracy figure is the measured one", f"off by a median {got['area_med']:.0f}% against" in readme)
check("the README says how many holes that figure stands on, and how many were missed",
      f"For the {got['area_n']} it measured" in readme and f"missed {got['a4_total'] - got['a4_hit']} of {got['a4_total']}" in readme)
unrated = [float(r["area_err_pct"]) for r in rows if r["area_err_pct"] and r["rated"] == "0"]
check("ACCURACY.md gives the error of the holes the app does not price",
      f"{np.median(unrated):.1f}% for the other {len(unrated)}" in accuracy, f"{np.median(unrated):.1f} {len(unrated)}")
check("ACCURACY.md says the drawn outlines share the app's lens and tilt", "A mistake there does not show" in accuracy)
check("the README and ACCURACY.md say how many holes an unfamiliar phone misses",
      f"missed about {round(10 - 10 * other['hit'] / other['total'])} holes in 10" in readme
      and f"misses about {round(10 - 10 * other['hit'] / other['total'])} holes in 10" in accuracy)

sys.exit(1 if failures else 0)
