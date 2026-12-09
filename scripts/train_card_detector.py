"""Train the reference-card segmenter on the set made by scripts/make_card_dataset.py.

A small segmentation model, kept apart from the pothole model so that retraining one
never shifts the other. The best weights are copied to models/weights/reference/,
where config.yaml looks for them.

Also trains the pothole segmenter on scripts/make_pothole_seg_dataset.py's set:
    python scripts/train_card_detector.py --data data/processed/pothole_seg/data.yaml
        --base models/weights/pretrained/yolov8m-pothole-seg.pt --batch 8 --workers 2
        --run pothole/pothole_seg --out models/weights/pothole_seg/pothole_seg.pt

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
    parser.add_argument("--workers", type=int, default=4,
                        help="data loader processes; each holds RAM")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "models/weights/reference/card_seg.pt")
    parser.add_argument("--run", default="card/card_seg",
                        help="run folder under runs/; reused, so each run overwrites it")
    args = parser.parse_args()
    project, name = args.run.split("/")

    from ultralytics import YOLO

    model = YOLO(args.base)
    result = model.train(
        data=str(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        patience=10, project=str(ROOT / "runs" / project), name=name, exist_ok=True,
        # The card's aspect ratio is what tells it from a coin or litter; a vertical
        # flip keeps it, mosaic keeps it, but heavy shear would not.
        flipud=0.5, degrees=0, shear=0, workers=args.workers,
    )
    best = Path(result.save_dir) / "weights" / "best.pt"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, args.out)
    print(f"Copied {best} to {args.out}")


if __name__ == "__main__":
    main()
