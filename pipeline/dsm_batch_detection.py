"""Batch DSM detection across a directory of 12-line radial OCT eye folders."""

import argparse
import csv
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dsm_detection import analyze_patient  # noqa: E402

CSV_FIELDS = [
    "eye_id",
    "status",
    "error",
    "is_dsm",
    "max_height_um",
    "n_positive",
    "n_gradable",
    "max_scan_idx",
    "max_base_width_um",
    "width_at_max_height_um",
    "dsm_orientation",
    "steepness_index",
]


def run_batch(
    input_dir,
    output_csv,
    seg_subdir="segmentation_unet",
    threshold_um=50.0,
    show_progress=True,
):
    """Run deterministic DSM analysis on every eye subdirectory containing contours."""
    data_dir = Path(input_dir).expanduser().resolve()
    out_csv = Path(output_csv).expanduser().resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {data_dir}")

    eye_dirs = sorted(d for d in data_dir.iterdir() if d.is_dir() and (d / seg_subdir).is_dir())
    rows = []

    for eye_dir in (tqdm(eye_dirs, desc="DSM Detection") if show_progress else eye_dirs):
        try:
            eye_r = analyze_patient(eye_dir, seg_subdir, threshold_um)["eye_level"]
            rows.append({
                "eye_id": eye_dir.name,
                "status": "ok",
                "error": "",
                "is_dsm": int(eye_r["is_dsm"]),
                "max_height_um": round(eye_r["max_height_um"], 1),
                "n_positive": eye_r["n_positive"],
                "n_gradable": eye_r["n_gradable"],
                "max_scan_idx": "" if eye_r["max_scan_idx"] is None else eye_r["max_scan_idx"],
                "max_base_width_um": round(eye_r["max_base_width_um"], 1),
                "width_at_max_height_um": round(eye_r["width_at_max_height_um"], 1),
                "dsm_orientation": eye_r["dsm_orientation"],
                "steepness_index": round(eye_r["steepness_index"], 4),
            })
        except Exception as exc:
            print(f"[ERROR] Failed on '{eye_dir.name}': {exc}", file=sys.stderr)
            rows.append({
                "eye_id": eye_dir.name,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                **{k: "" for k in CSV_FIELDS[3:]},
            })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Batch DSM detection for radial OCT eye directories")
    parser.add_argument("--input", "-i", required=True, help="Root directory containing one folder per eye")
    parser.add_argument("--output", "-o", default="dsm_detection_results.csv", help="Output CSV path")
    parser.add_argument("--seg-subdir", default="segmentation_unet", help="Contour JSON subdirectory")
    parser.add_argument("--threshold", type=float, default=50.0, help="Height threshold in µm (default: 50.0)")
    args = parser.parse_args()

    try:
        rows = run_batch(args.input, args.output, args.seg_subdir, args.threshold, show_progress=True)
    except FileNotFoundError as exc:
        parser.error(str(exc))

    ok_rows = [r for r in rows if r["status"] == "ok"]
    n_ok, n_err = len(ok_rows), len(rows) - len(ok_rows)
    n_pos = sum(1 for r in ok_rows if r["is_dsm"] == 1)
    if not rows:
        print(f"No eye directories containing '{args.seg_subdir}' were found.")
    elif n_ok == 0:
        print(f"Processed {len(rows)} eyes: 0 succeeded, {n_err} failed.")
    else:
        print(f"Completed: {n_ok}/{len(rows)} succeeded ({n_err} failed), {n_pos} DSM-positive ({n_pos / n_ok * 100:.1f}%).")


if __name__ == "__main__":
    main()
