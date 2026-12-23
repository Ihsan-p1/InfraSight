"""Guard for the sample rule (owner, 2026-12-10): the app's sample photos are CC BY 4.0
Roboflow photos, each credited, and none is a PothRGBD or MIDV-500 image (their licences
do not allow showing them in the app).

- Every image in gradio_app/samples/ is named in CREDITS.md on a line that also carries a
  universe.roboflow.com source URL and "CC BY 4.0".
- Every sample in index.json has a source with such a URL.
- Every sample comes from a test split, so it shows what the model does on a photo it has not seen
  (two were training photos until 2026-12-23).
- Every image is used by a sample, so a dropped sample leaves no file behind.
- No sample image has the SHA-256 of any image under data/raw/pothrgbd/ or data/raw/midv500/.
  Only files of the same byte size are hashed. Skipped with a notice where those folders are
  absent, as on the Space.

Run: python tests/test_samples_guard.py
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
SAMPLES = ROOT / "gradio_app" / "samples"
IMAGE = {".jpg", ".jpeg", ".png"}
failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


credits = SAMPLES / "CREDITS.md"
check("CREDITS.md exists", credits.is_file(), str(credits))
lines = credits.read_text(encoding="utf-8").splitlines() if credits.is_file() else []
images = sorted(p for p in SAMPLES.glob("*") if p.suffix.lower() in IMAGE)
check("there are sample images", bool(images))
uncredited = [p.name for p in images
              if not any(p.name in line and "https://universe.roboflow.com/" in line and "CC BY 4.0" in line
                         for line in lines)]
check("every sample image is credited with its CC BY source", not uncredited, str(uncredited))

index = SAMPLES / "index.json"
samples = json.loads(index.read_text(encoding="utf-8")) if index.is_file() else []
check("index.json lists the samples", bool(samples))
bad = [s.get("id") for s in samples
       if not str((s.get("source") or {}).get("url", "")).startswith("https://universe.roboflow.com/")]
check("every sample names its Roboflow source", not bad, str(bad))
named = {s[k] for s in samples for k in ("img", "drawn", "thumb") if s.get(k)}
named |= {h["solid"][k] for s in samples for h in s["holes"] if h.get("solid") for k in ("texture", "height")}
missing = sorted(n for n in named if not (SAMPLES / n).is_file())
check("every file a sample names is there", not missing, str(missing))
builder = (ROOT / "scripts" / "build_samples.py").read_text(encoding="utf-8")
folders = re.findall(r'"(data/processed/[^"]+/)"', builder)
sources = re.findall(r'^    \("[a-z0-9-]+", "[^"]+", (.+?) \+', builder, re.M)
check("every sample photo is from a test split", bool(folders) and all(f.endswith("/images/test/") for f in folders)
      and len(sources) == len(samples) and set(sources) == {"A4_TEST"}, f"{folders} {sources}")

used = index.read_text(encoding="utf-8") if index.is_file() else ""
orphans = [p.name for p in images if f'"{p.name}"' not in used]
check("every sample image is used", not orphans, str(orphans))

forbidden = [ROOT / "data" / "raw" / "pothrgbd", ROOT / "data" / "raw" / "midv500"]
present = [f for f in forbidden if f.is_dir()]
if not present:
    print("NOTE the PothRGBD and MIDV-500 folders are absent; the hash check is skipped")
else:
    sizes = {p.stat().st_size: p for p in images}
    clashes = []
    for folder in present:
        for path in folder.rglob("*"):
            if path.suffix.lower() in IMAGE and path.stat().st_size in sizes:
                sample = sizes[path.stat().st_size]
                if sha(path) == sha(sample):
                    clashes.append((sample.name, str(path.relative_to(ROOT))))
    check("no sample is a PothRGBD or MIDV-500 image", not clashes, str(clashes))

sys.exit(1 if failures else 0)
