"""Train the reference-card segmenter on the set made by scripts/make_card_dataset.py.

A small segmentation model, kept apart from the pothole model so that retraining one
never shifts the other. The best weights are copied to models/weights/reference/,
where config.yaml looks for them.

Run from the repo root, on a GPU:
    python scripts/train_card_detector.py
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/card_seg/data.yaml")
    parser.add_argument("--base", default="yolov8n-seg.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--out", type=Path,
                        default=ROOT / "models/weights/reference/card_seg.pt")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.base)
    result = model.train(
        data=str(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        patience=10, project=str(ROOT / "runs/card"), name="card_seg", exist_ok=True,
        # The card's aspect ratio is what tells it from a coin or litter; a vertical
        # flip keeps it, mosaic keeps it, but heavy shear would not.
        flipud=0.5, degrees=0, shear=0, workers=4,
    )
    best = Path(result.save_dir) / "weights" / "best.pt"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, args.out)
    print(f"Copied {best} to {args.out}")


if __name__ == "__main__":
    main()
