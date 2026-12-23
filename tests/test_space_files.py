"""Guard: the repository is the Gradio app, and its Space files follow Hugging Face's rules.

Streamlit was retired on 2026-12-20 with the pages only it served (history, damage map, 3D
view, its own PDF). What this holds, without building a Space:

- no tracked code imports Streamlit, Folium, SQLAlchemy, Plotly or fpdf, and no tracked file
  points at the old `webapp/`. docs/PRD.md describes the old version and says so; scripts/archive
  is history too.
- README.md's front matter asks for the Gradio SDK at the version the app is pinned to.
- requirements.txt pins a torch that ZeroGPU supports. The laptop runs 2.6.0, which it does not
  (huggingface.co/docs/hub/spaces-zerogpu, read 2026-12-20), so the two files differ on purpose,
  and in torch and torchvision only.
- the licence is AGPL-3.0 everywhere it is named, because the YOLO weights are.
- the app turns server-side rendering off itself: Gradio otherwise follows GRADIO_SSR_MODE, which
  the host can set, and every check of the page so far ran without it.
- nothing in the repository or the config still needs the deleted modules.

Run: python tests/test_space_files.py
"""
import re
import runpy
import subprocess
import sys
from pathlib import Path

import gradio
import yaml

ROOT = Path(__file__).parent.parent
ZEROGPU_TORCH = {"2.8.0": "0.23.0"}  # supported torch -> its torchvision (PyPI requires_dist)
ZEROGPU_PYTHON = ("3.10.13", "3.12.12")
RETIRED = ("streamlit", "streamlit_folium", "folium", "sqlalchemy", "plotly", "fpdf")
failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def pins(name):
    path = ROOT / name
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    return {n.lower().replace("_", "-"): v for n, v in re.findall(r"^([A-Za-z0-9_.-]+)==(\S+)", text, re.M)}


tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
tracked = [f for f in tracked if f and (ROOT / f).is_file()]
live = [f for f in tracked if not f.startswith("scripts/archive/") and f != "docs/PRD.md" and f != "tests/test_space_files.py"]
text = {f: (ROOT / f).read_text(encoding="utf-8") for f in live if f.endswith((".py", ".md", ".txt", ".yaml", ".js", ".css"))}

imports = re.compile(rf"^\s*(?:import|from)\s+({'|'.join(RETIRED)})\b", re.M)
bad = [f for f, t in text.items() if f.endswith(".py") and imports.search(t)]
check("no code imports what only Streamlit's pages used", not bad, str(bad))
bad = [f for f, t in text.items() if re.search(r"webapp/|streamlit run|history_manager|report_generator|mesh_engine", t)]
check("no file points at the old app or its modules", not bad, str(bad))
check("the old app and its container are gone", not [f for f in tracked if f.startswith("webapp/") or f in ("Dockerfile", ".dockerignore")])
check("the owner's local analysis history stays out of git", "data/infrasight.db" in (ROOT / ".gitignore").read_text(encoding="utf-8"))

space, local = pins("requirements.txt"), pins("requirements-local.txt")
bad = sorted(n for n in {**space, **local} if n.replace("-", "_") in RETIRED)
check("no requirements file installs them", not bad, str(bad))

front = yaml.safe_load((ROOT / "README.md").read_text(encoding="utf-8").split("---")[1])
check("the Space uses the Gradio SDK", front.get("sdk") == "gradio", str(front))
check("at the version the app is pinned to", str(front.get("sdk_version")) == local.get("gradio") == space.get("gradio"),
      f"{front.get('sdk_version')} {local.get('gradio')} {space.get('gradio')}")
check("on a Python that ZeroGPU supports", str(front.get("python_version")) in ZEROGPU_PYTHON, str(front.get("python_version")))
check("and starts this app", front.get("app_file") == "app.py" and (ROOT / "app.py").is_file(), str(front.get("app_file")))

check("torch is a version ZeroGPU supports", space.get("torch") in ZEROGPU_TORCH, str(space.get("torch")))
check("torchvision is the one built for it", space.get("torchvision") == ZEROGPU_TORCH.get(space.get("torch")), str(space.get("torchvision")))
differ = sorted(n for n in space if n in local and space[n] != local[n])
check("every other shared package is the version verified here", set(differ) <= {"torch", "torchvision"}, str(differ))
missing = sorted({"gradio", "spaces", "ultralytics", "transformers", "opencv-python", "numpy", "pyarrow",
                  "huggingface-hub", "pyyaml", "pillow"} - set(space))
check("the Space installs everything the app imports", not missing, str(missing))
packages = ROOT / "packages.txt"
pkg_list = packages.read_text().split() if packages.is_file() else []
# ultralytics pulls in opencv-python (the GUI build), which dynamically links libGL.so.1
# (libgl1) and libgthread-2.0.so.0 (libglib2.0-0) on minimal Debian Space images.
check("the Space installs libgl1 and libglib2.0-0, which opencv-python needs",
      {"libgl1", "libglib2.0-0"} <= set(pkg_list), str(pkg_list))

# The YOLO weights and ultralytics are AGPL-3.0, so the app that ships with them is too.
licence = (ROOT / "LICENSE").read_text(encoding="utf-8")
check("the licence is AGPL-3.0, whole", "GNU AFFERO GENERAL PUBLIC LICENSE" in licence and "13. Remote Network Interaction" in licence
      and "END OF TERMS AND CONDITIONS" in licence, licence[:60])
check("the Space names the same licence", front.get("license") == "agpl-3.0", str(front.get("license")))
check("the README counts the test scripts right", f"The {len(list((ROOT / 'tests').glob('test_*.py')))} test scripts" in text["README.md"])
check("the README says so too", "AGPL-3.0" in text["README.md"].split("---", 2)[2])
source = "https://github.com/Ihsan-p1/InfraSight"
check("visitors of the app can reach its source from the start page, as section 13 asks",
      source in text["gradio_app/page.py"].split("def method_page")[0].split("SOURCE = ")[1].splitlines()[0]
      and text["gradio_app/page.py"].count("{SOURCE}") >= 2)
training = (ROOT / "docs/TRAINING.md").read_text(encoding="utf-8")
sets = ("pothole_dataset-t60ki", "pothole_annotations-qgrp7", "pothole_dataset_annotations")
check("every CC BY photo set is linked where the README says", all(f"https://universe.roboflow.com/saras-project/{s})" in training for s in sets)
      and "https://creativecommons.org/licenses/by/4.0/" in training)
check("the README credits the screenshot's photo: author, licence, changes", all(
    w in text["README.md"] for w in ("saras-project", "https://creativecommons.org/licenses/by/4.0/", "outlines drawn on")))
check("the weights repo gets the same licence", "license: agpl-3.0" in text["docs/DEPLOY.md"])

launched = {}
gradio.Blocks.launch = lambda self, **options: launched.update(options)
sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
check("the app starts without server-side rendering, whatever the host sets", launched.get("ssr_mode") is False, str(launched.get("ssr_mode")))

hub = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))["models"]
names = [hub["yolo"]["hub_file"], hub["reference"]["hub_file"]]
deploy = text.get("docs/DEPLOY.md", "")
check("the deployment guide names every weight the config fetches", all(n in deploy for n in names), str([n for n in names if n not in deploy]))
check("the deployment guide uploads a clean git archive with hf upload instead of git push space",
      "git archive" in deploy and "hf upload" in deploy and "--repo-type space" in deploy
      and "git push space main" not in deploy and "gradio-rebuild" in deploy)

# Public files must not cite gitignored private notes or leak local user paths.
all_text = {
    f: (ROOT / f).read_text(encoding="utf-8")
    for f in tracked
    if f != "tests/test_space_files.py"
    and f.endswith((".py", ".md", ".txt", ".yaml", ".json", ".js", ".css", ".csv"))
}
private_note = re.compile(r"docs/handoff\.md|handoff-archive|handoff\s*§|mockup-src|\.superpowers|ponytail\b", re.I)
bad_notes = sorted(f for f, t in all_text.items() if private_note.search(t))
check("no tracked file cites private notes", not bad_notes, str(bad_notes))
local_path = re.compile(r"[A-Za-z]:\\Users\\|/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/", re.I)
bad_paths = sorted(f for f, t in all_text.items() if local_path.search(t))
check("no tracked file embeds a local home-folder path", not bad_paths, str(bad_paths))

sys.exit(1 if failures else 0)
