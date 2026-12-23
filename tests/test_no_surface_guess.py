"""Guard: the road surface is the person's choice, and no guess of it comes back unnoticed.

Until 2026-12-23 a small classifier printed "Tebakan otomatis" under the choice. On 323 asphalt
holes in A4 photos the guess on the page was wrong for 53.9 %; always saying asphalt is wrong for
none of them, and on the classifier's own validation photos it was right 40 times of 44 against
37. It had learned concrete and paving from 7 photos each. A new one has to beat "asphalt" on
held-out photos of all three surfaces before it gets a place here.

The price holds for asphalt only and the choice starts there, so the line under the cost says so.

Run: python tests/test_no_surface_guess.py
"""
import inspect
import json
import re
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import yaml

from pipeline_stubs import IMAGE_SIZE, build, focal_for_distance
from gradio_app.page import START, method_page, page, page_data
from gradio_app.photo import Photo
from gradio_app.result_view import to_view
from src.pipeline import Pipeline, PotholeResult

ROOT = Path(__file__).parent.parent
DATA = page_data()
failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


taken = list(inspect.signature(Pipeline.__init__).parameters)[1:]
check("the pipeline takes no surface model", taken == ["segmenter", "depth_estimator", "config", "reference_detector"], str(taken))
kept = [f.name for f in fields(PotholeResult)]
check("a hole carries no guess", [k for k in kept if "surface" in k or "confidence" in k or "classif" in k] == ["surface_type"], str(kept))

tracked = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
live = [f for f in tracked if f.endswith((".py", ".yaml", ".js")) and f != "tests/test_no_surface_guess.py"
        and not f.startswith("scripts/archive/") and (ROOT / f).is_file()]
bad = [f for f in live if re.search(r"material_?classifier|hintConf", (ROOT / f).read_text(encoding="utf-8"), re.I)]
check("no live code names the classifier", not bad, str(bad))
models = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))["models"]
check("the config fetches no weight for it", "material" not in models, str(list(models)))
samples = json.loads((ROOT / "gradio_app" / "samples" / "index.json").read_text(encoding="utf-8"))
bad = [s["id"] for s in samples for h in s["holes"] if "hint" in h or "hintConf" in h]
check("the stored samples hold no guess", not bad, str(bad))

focal = focal_for_distance(1.0)
hole = to_view(build(n_potholes=2), Photo(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8), focal, "x.jpg"), "Dua lubang", max_distance_m=1.5)
hole.update(id="two", img="two.jpg", thumb=None, drawn=None, measured="2026-12-23", source=None)


def shown(surface, used=(1, 2)):
    return page(dict(START, id="two", used=list(used), surface=surface), {"two": hole}, DATA, lambda rel: rel)


asphalt, paving = shown("asphalt"), shown("paving")
check("the person still chooses from three surfaces", all(f'name="surf" value="{k}"' in asphalt for k in ("asphalt", "concrete", "paving")))
check("no guess is printed beside the choice", "Tebakan otomatis" not in asphalt + paving)
check("the line under the cost says which road it is for", "biaya tambal 2 lubang di jalan aspal, bukan RAB" in asphalt)
check("its number stays with the word it counts", "tambal 2\u00a0lubang di jalan aspal" in asphalt)
check("and so does the line a screen reader hears", asphalt.count("lubang di jalan aspal, bukan RAB") == 2, str(asphalt.count("di jalan aspal, bukan RAB")))
check("another surface shows no cost and no such line", "Tanpa biaya" in paving and "di jalan aspal, bukan RAB" not in paving)
check("the method page quotes no error rate for a guess", "Tebakan permukaan" not in method_page(DATA) and "misread" not in DATA["metrics"])

sys.exit(1 if failures else 0)
