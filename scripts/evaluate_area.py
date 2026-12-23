"""Evaluate the shipped pipeline on held-out test photos and write what the page quotes.

Runs `gradio_app.models.analyze` read-only over `data/processed/pothole_outline/images/test/a4_*`
and compares each matched pothole's measured area (cm^2) against the hand-drawn pothole
outline laid on the road plane built from the hand-drawn A4 sheet outline
(`data/processed/reference_seg/labels/test/a4_*.txt`) using the same focal length assumption.

The outlines are also scored on the held-out PothRGBD photos, which hold no sheet, and the marks
that match no labelled hole are counted on both; that goes to docs/evaluation/marks.csv, one
line per photo.

Matching and deduplication rules (kept from the project's original evaluation so new and
old figures remain comparable):
- Repeated photographs across Roboflow exports are clustered by 16x16 grayscale average
  hash (`cv2.INTER_AREA`, thresholded at the mean) at Hamming distance <= 20 bits; the
  primary rule keeps the first sorted file in each cluster.
- Labelled potholes are matched to predicted outlines greedy one-to-one on box IoU >= 0.5.

To show how sensitive the figures are to those choices, the script also prints the results
using mask IoU >= 0.5 and using the last (other) export label in each repeated-photo
cluster.

Run from the repo root (GPU, about a minute):
    python scripts/evaluate_area.py
"""
import argparse
import csv
import io
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gradio_app import models  # noqa: E402
from gradio_app.photo import load_photo  # noqa: E402
from src.core import road_plane as rp  # noqa: E402
from src.core.calibration import Calibrator  # noqa: E402

SHEET_CLASS = 1  # in data/processed/reference_seg

A4_AREA_CM2 = 623.7
AHASH_MAX_BITS = 20
IOU_THRESHOLD = 0.5
CSV_FIELDS = [
    "photo",
    "hole_index",
    "matched",
    "box_iou",
    "mask_iou",
    "photo_state",
    "area_source",
    "photo_dist_m",
    "hole_dist_m",
    "rated",
    "app_cm2",
    "label_cm2",
    "area_err_pct",
    "ref_found",
    "ref_area_err_pct",
]


def ahash(image_bgr: np.ndarray) -> np.ndarray:
    """16x16 grayscale average hash (256 booleans)."""
    gray = cv2.resize(
        cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY),
        (16, 16),
        interpolation=cv2.INTER_AREA,
    )
    return (gray > gray.mean()).flatten()


def cluster_photos(paths: list[Path], max_bits: int = AHASH_MAX_BITS) -> list[list[Path]]:
    """Group repeated photographs whose 16x16 average hashes differ in at most `max_bits`."""
    clusters: list[tuple[np.ndarray, list[Path]]] = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            continue
        h = ahash(image)
        match_idx = next(
            (i for i, (rep, _) in enumerate(clusters) if int(np.abs(rep ^ h).sum()) <= max_bits),
            None,
        )
        if match_idx is None:
            clusters.append((h, [path]))
        else:
            clusters[match_idx][1].append(path)
    return [group for _, group in clusters]


def polygon_masks(label_path: Path, class_id: int, height: int, width: int) -> list[np.ndarray]:
    """Read YOLO polygon labels for `class_id` as binary masks."""
    out = []
    if not label_path.exists():
        return out
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts and int(parts[0]) == class_id and len(parts) >= 7:
            pts = (np.array(parts[1:], dtype=float).reshape(-1, 2) * [width, height]).astype(np.int32)
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 1)
            if mask.any():
                out.append(mask)
    return out


def box_of(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.logical_or(a, b).sum())
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def match_greedy(
    gts: list[np.ndarray],
    preds: list[np.ndarray],
    use_mask: bool = False,
    threshold: float = IOU_THRESHOLD,
) -> dict[int, int]:
    """Greedy one-to-one match on box IoU (default) or mask IoU >= threshold."""
    if use_mask:
        pairs = sorted(
            ((mask_iou(g, p), i, j) for i, g in enumerate(gts) for j, p in enumerate(preds)),
            reverse=True,
        )
    else:
        gboxes = [box_of(g) for g in gts]
        pboxes = [box_of(p) for p in preds]
        pairs = sorted(
            (
                (box_iou(gboxes[i], pboxes[j]), i, j)
                for i in range(len(gts))
                for j in range(len(preds))
            ),
            reverse=True,
        )
    used_g, used_p, matched = set(), set(), {}
    for score, i, j in pairs:
        if score < threshold:
            break
        if i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
        matched[i] = j
    return matched


def evaluate_variant(
    selected: list[Path],
    cache: dict[Path, dict],
    max_distance_m: float,
    use_mask: bool = False,
) -> tuple[list[dict], dict]:
    """Score one selection of photos under box or mask IoU matching."""
    rows = []
    ref_found = 0
    ref_total = 0
    ref_errs = []

    for path in selected:
        item = cache[path]
        gts = item["gts"]
        sheet = item["sheet"]
        result = item["result"]
        ref_mask = item["ref_mask"]
        focal = item["focal"]
        h, w = item["shape"]

        ref_found_flag = ""
        ref_err_val = ""
        if sheet is not None:
            ref_total += 1
            if ref_mask is not None and ref_mask.any():
                ref_found += 1
                ref_found_flag = "1"
                err = abs(float(ref_mask.sum()) / float(sheet.sum()) - 1.0) * 100.0
                ref_errs.append(err)
                ref_err_val = f"{err:.2f}"
            else:
                ref_found_flag = "0"

        if not gts:
            continue

        preds = [m.astype(np.uint8) for m in (result.pothole_masks if result is not None else [])]
        matched = match_greedy(gts, preds, use_mask=use_mask)

        state = "none" if result is None else ("measured" if result.scaled else "refused")
        area_source = (result.area_source or "") if result is not None else ""
        photo_dist = result.camera_distance_m if result is not None else None
        photo_rated = bool(
            result is not None
            and result.scaled
            and result.reference_kind == "a4_paper"
            and photo_dist is not None
            and photo_dist <= max_distance_m
            and (result.area_source == "road_plane" or result.straight_down)
        )

        label_plane = None
        if (
            result is not None
            and result.scaled
            and result.reference_kind == "a4_paper"
            and sheet is not None
        ):
            label_plane = rp.plane_from_reference(sheet, "a4_paper", (h, w), focal)

        for idx, gt_mask in enumerate(gts):
            row = {
                "photo": path.name,
                "hole_index": idx + 1,
                "matched": 0,
                "box_iou": "",
                "mask_iou": "",
                "photo_state": state,
                "area_source": area_source,
                "photo_dist_m": f"{photo_dist:.3f}" if photo_dist is not None else "",
                "hole_dist_m": "",
                "rated": 0,
                "app_cm2": "",
                "label_cm2": "",
                "area_err_pct": "",
                "ref_found": ref_found_flag,
                "ref_area_err_pct": ref_err_val,
            }
            if idx in matched:
                pi = matched[idx]
                pred_mask = preds[pi]
                row["matched"] = 1
                row["box_iou"] = f"{box_iou(box_of(gt_mask), box_of(pred_mask)):.4f}"
                row["mask_iou"] = f"{mask_iou(gt_mask, pred_mask):.4f}"
                if result is not None and result.scaled and pi < len(result.potholes):
                    hole = result.potholes[pi]
                    hole_dist = hole.distance_m
                    hole_far = hole_dist is not None and hole_dist > max_distance_m
                    row["hole_dist_m"] = f"{hole_dist:.3f}" if hole_dist is not None else ""
                    row["rated"] = 1 if (photo_rated and not hole_far) else 0
                    row["app_cm2"] = f"{hole.area_cm2:.2f}"
                    if label_plane is not None and sheet is not None:
                        lab_cm2 = rp.area_cm2(label_plane, gt_mask, sheet, A4_AREA_CM2)
                        if lab_cm2:
                            err = abs(hole.area_cm2 / lab_cm2 - 1.0) * 100.0
                            row["label_cm2"] = f"{lab_cm2:.2f}"
                            row["area_err_pct"] = f"{err:.2f}"
            rows.append(row)

    summary = summarize_rows(rows, ref_found=ref_found, ref_total=ref_total, ref_errs=ref_errs)
    return rows, summary


def summarize_rows(
    rows: list[dict],
    ref_found: int | None = None,
    ref_total: int | None = None,
    ref_errs: list[float] | None = None,
) -> dict:
    """Compute the quoted A4 metrics directly from per-hole CSV rows."""
    a4_total = len(rows)
    a4_hit = sum(int(r["matched"]) for r in rows)
    a4_photos = len({r["photo"] for r in rows})

    measured = [r for r in rows if r["area_err_pct"] != ""]
    errs = np.array([float(r["area_err_pct"]) for r in measured], dtype=float)
    near = [r for r in measured if int(r["rated"]) == 1]
    near_errs = np.array([float(r["area_err_pct"]) for r in near], dtype=float)

    if ref_errs is None:
        seen = {}
        for r in rows:
            if r["ref_found"] != "" and r["photo"] not in seen:
                seen[r["photo"]] = (int(r["ref_found"]), r["ref_area_err_pct"])
        ref_total = len(seen)
        ref_found = sum(f for f, _ in seen.values())
        ref_errs = [float(e) for f, e in seen.values() if f == 1 and e != ""]

    return {
        "photos": a4_photos,
        "a4_total": a4_total,
        "a4_hit": a4_hit,
        "area_n": len(measured),
        "area_photos": len({r["photo"] for r in measured}),
        "area_med": round(float(np.median(errs)), 1) if len(errs) else None,
        "area_p90": round(float(np.percentile(errs, 90))) if len(errs) else None,
        "area_p90_exact": round(float(np.percentile(errs, 90)), 1) if len(errs) else None,
        "near_n": len(near),
        "near_photos": len({r["photo"] for r in near}),
        "near_med": round(float(np.median(near_errs)), 1) if len(near_errs) else None,
        "ref_found": ref_found,
        "ref_total": ref_total,
        "ref_med": round(float(np.median(ref_errs)), 1) if ref_errs else None,
        "ref_p90": round(float(np.percentile(ref_errs, 90))) if ref_errs else None,
    }


def mark_row(kind: str, path: Path, gts: list[np.ndarray], preds: list[np.ndarray]) -> dict:
    """Marks against labelled holes in one photo, and each found hole's outline error in %."""
    matched = match_greedy(gts, preds)
    errs = [abs(float(preds[j].sum()) / float(gts[i].sum()) - 1.0) * 100.0 for i, j in sorted(matched.items())]
    return {"set": kind, "photo": path.name, "holes": len(gts), "found": len(matched), "marks": len(preds),
            "outline_err_pct": " ".join(f"{e:.2f}" for e in errs)}


def summarize_marks(rows: list[dict]) -> dict:
    """Totals per set: photos, labelled holes, found, false marks, empty photos, outline error."""
    out = {}
    for kind in sorted({r["set"] for r in rows}):
        part = [r for r in rows if r["set"] == kind]
        errs = [float(e) for r in part for e in r["outline_err_pct"].split()]
        found, marks = sum(int(r["found"]) for r in part), sum(int(r["marks"]) for r in part)
        out[kind] = {"photos": len(part), "holes": sum(int(r["holes"]) for r in part), "found": found,
                     "false": marks - found, "empty": sum(int(r["marks"]) == 0 for r in part),
                     "med": round(float(np.median(errs)), 1), "p90": round(float(np.percentile(errs, 90)))}
    return out


def write_csv_lf(path: Path, rows: list[dict], fields: list[str] = CSV_FIELDS) -> None:
    """Write rows as UTF-8 CSV with LF line endings."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.getvalue().encode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pothole-dir", type=Path, default=ROOT / "data/processed/pothole_outline")
    parser.add_argument("--sheet-dir", type=Path, default=ROOT / "data/processed/reference_seg")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/evaluation/a4_area.csv")
    args = parser.parse_args()

    logging.disable(logging.CRITICAL)

    files = sorted((args.pothole_dir / "images/test").glob("a4_*.jpg"))
    if not files:
        sys.exit(f"No held-out A4 photos found under {args.pothole_dir / 'images/test'}")

    clusters = cluster_photos(files)
    first_pick = [group[0] for group in clusters]
    last_pick = [group[-1] for group in clusters]
    needed = sorted(set(first_pick) | set(last_pick))

    pipe = models.get_pipeline()
    max_distance_m = models.max_distance_m()
    cache = {}
    for path in needed:
        photo = load_photo(str(path))
        h, w = photo.rgb.shape[:2]
        result = models.analyze(photo, "asphalt")
        gts = polygon_masks(args.pothole_dir / "labels/test" / f"{path.stem}.txt", 0, h, w)
        sheets = polygon_masks(args.sheet_dir / "labels/test" / f"{path.stem}.txt", SHEET_CLASS, h, w)
        sheet = sheets[0] if sheets else None

        ref_mask = None
        if result is not None and result.reference_kind == "a4_paper" and result.reference_mask is not None:
            ref_mask = result.reference_mask
        elif sheet is not None and pipe.reference_detector is not None:
            det = pipe.reference_detector.detect(photo.rgb)
            if det is not None and det.class_name == "a4":
                ref_mask = det.mask

        cache[path] = {
            "shape": (h, w),
            "focal": photo.focal_35mm or Calibrator.DEFAULT_FOCAL_35MM,
            "result": result,
            "gts": gts,
            "sheet": sheet,
            "ref_mask": ref_mask,
        }

    primary_rows, primary = evaluate_variant(first_pick, cache, max_distance_m, use_mask=False)
    write_csv_lf(args.out, primary_rows)

    marks = [mark_row("a4", p, cache[p]["gts"], [] if cache[p]["result"] is None else
                      [m.astype(np.uint8) for m in cache[p]["result"].pothole_masks])
             for p in first_pick if cache[p]["gts"]]
    for path in sorted((args.pothole_dir / "images/test").glob("rgbd_*.jpg")):
        photo = load_photo(str(path))
        gts = polygon_masks(args.pothole_dir / "labels/test" / f"{path.stem}.txt", 0, *photo.rgb.shape[:2])
        marks.append(mark_row("pothrgbd", path, gts, [d.mask for d in pipe.segmenter.detect(photo.rgb)["detections"]]))
    marks_out = args.out.with_name("marks.csv")
    write_csv_lf(marks_out, marks, list(marks[0]))

    variants = [
        ("first photo, box IoU >= 0.5 (primary)", primary),
        ("first photo, mask IoU >= 0.5", evaluate_variant(first_pick, cache, max_distance_m, use_mask=True)[1]),
        ("other label, box IoU >= 0.5", evaluate_variant(last_pick, cache, max_distance_m, use_mask=False)[1]),
        ("other label, mask IoU >= 0.5", evaluate_variant(last_pick, cache, max_distance_m, use_mask=True)[1]),
    ]

    print(f"Held-out A4 files: {len(files)} -> {len(clusters)} distinct photos (16x16 ahash <= {AHASH_MAX_BITS} bits)")
    print(f"Wrote {len(primary_rows)} per-hole rows to {args.out.as_posix()}")
    print()
    for kind, t in summarize_marks(marks).items():
        print(f"Marks, {kind}: found {t['found']} of {t['holes']} holes in {t['photos']} photos, {t['false']} false marks, "
              f"{t['empty']} photos with none; outline off by median {t['med']}%, p90 {t['p90']}%")
    print()
    print("Primary rule (first photo per cluster, greedy 1-to-1 box IoU >= 0.5):")
    print(f"  found (A4): {primary['a4_hit']} of {primary['a4_total']} holes ({primary['photos']} photos)")
    print(f"  ref   (A4): {primary['ref_found']} of {primary['ref_total']} photos, median {primary['ref_med']:.1f}% (p90 {primary['ref_p90']}%)")
    print(
        f"  area (all): n={primary['area_n']} holes ({primary['area_photos']} photos), "
        f"median {primary['area_med']:.1f}%, p90 {primary['area_p90']}% (exact {primary['area_p90_exact']:.1f}%)"
    )
    print(
        f"  area (<= {max_distance_m:.1f} m, rated): n={primary['near_n']} holes "
        f"({primary['near_photos']} photos), median {primary['near_med']:.1f}%"
    )
    print()
    print("Sensitivity across matching rule and repeated-photo label:")
    for label, s in variants:
        print(
            f"  {label:40s} | found {s['a4_hit']:2d}/{s['a4_total']:2d} "
            f"| n={s['area_n']:2d} ({s['area_photos']:2d} ph) med {s['area_med']:4.1f}% p90 {s['area_p90_exact']:4.1f}% "
            f"| near n={s['near_n']:2d} ({s['near_photos']:2d} ph) med {s['near_med']:4.1f}%"
        )
    p90s = [s["area_p90_exact"] for _, s in variants if s["area_p90_exact"] is not None]
    meds = [s["area_med"] for _, s in variants if s["area_med"] is not None]
    print(f"  Range across these 4 rules: median {min(meds):.1f}% to {max(meds):.1f}%, p90 {min(p90s):.1f}% to {max(p90s):.1f}%")


if __name__ == "__main__":
    main()
