"""Build the zero-shot card detector the app loads as its reference detector.

YOLO-World finds objects named in text, but turning that text into class embeddings
needs CLIP. ultralytics would pip-install its own CLIP fork at runtime for that. This
script computes the same embeddings once with the CLIP already reachable through
`transformers`, bakes them into the weights, and saves a file that runs with ultralytics
alone, so neither the app nor the container ever needs CLIP.

Run once, from the repo root:
    python scripts/build_card_detector.py
    python scripts/build_card_detector.py --prompts "credit card" "id card"

Downloads yolov8s-worldv2.pt (ultralytics) and openai/clip-vit-base-patch32 (Hugging
Face) on the first run.
"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ultralytics' WorldModel encodes text with CLIP ViT-B/32 and L2-normalises it
# (ultralytics/nn/text_model.py, CLIP.encode_text). The Hugging Face port of the same
# OpenAI checkpoint gives the same vectors.
CLIP_MODEL = "openai/clip-vit-base-patch32"
DEFAULT_OUT = ROOT / "models" / "weights" / "reference" / "card_world.pt"


def text_embeddings(prompts):
    from transformers import CLIPModel, CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(CLIP_MODEL)
    model = CLIPModel.from_pretrained(CLIP_MODEL).eval()
    tokens = tokenizer(prompts, padding=True, return_tensors="pt")
    with torch.no_grad():
        feats = model.get_text_features(**tokens)
    feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
    return feats.reshape(1, len(prompts), feats.shape[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="yolov8s-worldv2.pt")
    parser.add_argument("--prompts", nargs="+", default=["credit card"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    from ultralytics import YOLOWorld

    model = YOLOWorld(args.base)
    # What WorldModel.set_classes does, minus the CLIP it would install.
    model.model.txt_feats = text_embeddings(args.prompts)
    model.model.model[-1].nc = len(args.prompts)
    model.model.names = list(args.prompts)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.out))
    print(f"Saved {args.out} with classes {args.prompts}")


if __name__ == "__main__":
    main()
