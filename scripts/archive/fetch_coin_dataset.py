"""Download the pothole photos with coins from Roboflow Universe.

nguyen-nhut-nhut/yolo_v8_segmentation (CC BY 4.0) is the one public pothole set found
with a scale reference in frame: real top-down phone photos with coins and laser dots
beside the hole. It is used to put real coins, not pasted ones, into the reference
detector's training and test sets.

Roboflow needs a free account. Put its private API key in .env at the repo root
(gitignored) as ROBOFLOW_API_KEY=..., then:
    python scripts/fetch_coin_dataset.py            # lists versions and their classes
    python scripts/fetch_coin_dataset.py --version 16
"""
import argparse
import io
import os
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
PROJECT = "nguyen-nhut-nhut/yolo_v8_segmentation"
API = "https://api.roboflow.com"


def api_key() -> str:
    key = os.environ.get("ROBOFLOW_API_KEY")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("ROBOFLOW_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"')
    if not key:
        raise SystemExit("ROBOFLOW_API_KEY is not set. Add it to .env at the repo root.")
    return key


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", type=int, help="dataset version to download")
    parser.add_argument("--format", default="yolov8")
    parser.add_argument("--out", type=Path, default=ROOT / "data/raw/pothole_coin")
    args = parser.parse_args()
    # The key goes in a header, not the URL, so it stays out of logs and proxies.
    auth = {"Authorization": f"Bearer {api_key()}"}

    if args.version is None:
        info = requests.get(f"{API}/{PROJECT}", headers=auth, timeout=60)
        info.raise_for_status()
        for v in info.json().get("versions", []):
            print(v.get("id"), v.get("images"), v.get("classes") or v.get("splits"))
        return

    meta = requests.get(f"{API}/{PROJECT}/{args.version}/{args.format}",
                        headers=auth, timeout=120)
    meta.raise_for_status()
    link = meta.json()["export"]["link"]
    archive = requests.get(link, timeout=600)
    archive.raise_for_status()
    args.out.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(archive.content)).extractall(args.out)
    print(f"Extracted {len(archive.content) / 1e6:.0f} MB to {args.out}")


if __name__ == "__main__":
    main()
