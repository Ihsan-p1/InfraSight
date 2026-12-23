"""Verification test: a weight comes from the Hub when it is not on disk.

The hosted Space ships no weights in its image. The Hub is stubbed, so nothing is
downloaded. The guard at the end keeps out the weights trained on stock photos.

Run: python tests/test_weights_hub.py
"""
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import weights  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    if not ok:
        failures.append(name)


import huggingface_hub  # noqa: E402

asked = []
huggingface_hub.hf_hub_download = lambda repo_id, filename: asked.append((repo_id, filename)) or "from-hub.pt"
here = "tests/test_weights_hub.py"  # any file that exists stands in for a weight on disk
got = weights.resolve_from_config({"weights_path": here, "hub_repo": "someone/weights", "hub_file": "x.pt"})
check("a weight on disk is used without asking the Hub", Path(got) == Path(__file__).resolve() and asked == [], f"{got} {asked}")
got = weights.resolve_from_config({"weights_path": "no/such/x.pt", "hub_repo": "someone/weights", "hub_file": "x.pt"})
check("one that is not on disk comes from the Hub", got == "from-hub.pt" and asked == [("someone/weights", "x.pt")], f"{got} {asked}")
try:
    weights.resolve(["no/such/weight.pt"])
    check("no weight on disk and no Hub repo stops the start", False, "no error")
except weights.WeightsMissing as exc:
    check("no weight on disk and no Hub repo stops the start", isinstance(exc, FileNotFoundError))


def offline(repo_id, filename):
    raise ConnectionError("no network")


huggingface_hub.hf_hub_download = offline
try:
    weights.resolve(["no/such/weight.pt"], "someone/weights", "x.pt")
    check("a failed download is told apart from a missing weight", False, "no error")
except weights.WeightsDownloadFailed as exc:
    check("a failed download is told apart from a missing weight", not isinstance(exc, FileNotFoundError))

models = yaml.safe_load((Path(__file__).parent.parent / "config" / "config.yaml")
                        .read_text(encoding="utf-8"))["models"]
repos = {name: models[name].get("hub_repo") for name in ("yolo", "reference")}
check("every weight points at the owner's Hub repo",
      set(repos.values()) == {"Ihsan-p1/infrasight-weights"}, str(repos))
files = (models["yolo"].get("hub_file"), models["reference"].get("hub_file"))
# Every earlier weight (pothole_det_multi_v1, pothole_seg, card_seg_v1 to v6) learned from photos with
# iStock, Adobe Stock, Getty or Fotolia marks, or from sets with an unclear licence.
check("the weights are the ones trained on photos with a clear licence",
      files == ("pothole_outline_v2.pt", "reference_seg_v7.pt"), str(files))
local = tuple(Path(models[name]["weights_path"]).name for name in ("yolo", "reference"))
check("the local weights and the Hub files are the same versions", local == files, f"{local} {files}")
keys = {name: sorted(models[name]) for name in ("yolo", "reference")}
check("no second or fallback weight is configured", not [k for v in keys.values() for k in v if "fallback" in k or "legacy" in k or "outline" in k], str(keys))

sys.exit(1 if failures else 0)
