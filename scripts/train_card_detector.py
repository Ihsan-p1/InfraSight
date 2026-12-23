"""Train one of the app's two segmenters; docs/TRAINING.md has the full command for each.

By default the reference detector, on the set made by scripts/add_a4_photos.py and
make_card_dataset.py. With --data and --base also the pothole outlines, on the set made by
scripts/make_pothole_seg_dataset.py. They are kept apart so that retraining one never shifts
the other. The best weights are copied to --out.

Run from the repo root, on a GPU:
    python scripts/train_card_detector.py
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/reference_seg/data.yaml")
    parser.add_argument("--base", default="yolov8n-seg.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4,
                        help="data loader processes; each holds RAM")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "models/weights/reference/reference_seg.pt")
    parser.add_argument("--run", default="card/card_seg",
                        help="run folder under runs/; reused, so each run overwrites it")
    args = parser.parse_args()
    project, name = args.run.split("/")

    from ultralytics import YOLO

    model = YOLO(args.base)
    result = model.train(
        data=str(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        patience=10, project=str(ROOT / "runs" / project), name=name, exist_ok=True,
        # A reference's sides are what tell it from litter; a vertical
        # flip keeps it, mosaic keeps it, but heavy shear would not.
        flipud=0.5, degrees=0, shear=0, workers=args.workers,
    )
    best = Path(result.save_dir) / "weights" / "best.pt"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, args.out)
    print(f"Copied {best} to {args.out}")


if __name__ == "__main__":
    main()
