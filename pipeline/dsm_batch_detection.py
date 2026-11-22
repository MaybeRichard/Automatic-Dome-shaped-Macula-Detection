"""Batch DSM detection over a directory of extracted radial OCT eye folders."""

import argparse
import csv
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dsm_detection import analyze_patient  # noqa: E402

CSV_FIELDS = [
    "patient_id",
    "eye",
    "folder",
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


def parse_folder_metadata(folder_name):
    """Best-effort extraction of patient_id and laterality from folder name."""
    parts = folder_name.split("_")
    patient_id = parts[0] if parts else folder_name
    upper_parts = {p.upper() for p in parts}
    if "OD" in upper_parts:
        eye = "OD"
    elif "OS" in upper_parts:
        eye = "OS"
    else:
        eye = "unknown"
    return patient_id, eye


def run_batch(
    input_dir,
    output_csv,
    seg_subdir="segmentation_unet",
    threshold_um=50.0,
    show_progress=True,
):
    """Run deterministic DSM detection across all matching eye subdirectories."""
    data_dir = Path(input_dir).expanduser().resolve()
    out_csv = Path(output_csv).expanduser().resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {data_dir}")

    patients = sorted(
        d for d in data_dir.iterdir() if d.is_dir() and (d / seg_subdir).is_dir()
    )

    rows = []
    iterator = tqdm(patients, desc="DSM Detection") if show_progress else patients
    for pdir in iterator:
        name = pdir.name
        patient_id, eye = parse_folder_metadata(name)

        try:
            results = analyze_patient(str(pdir), seg_subdir, threshold_um)
            eye_r = results["eye_level"]
            rows.append(
                {
                    "patient_id": patient_id,
                    "eye": eye,
                    "folder": name,
                    "status": "ok",
                    "error": "",
                    "is_dsm": int(eye_r["is_dsm"]),
                    "max_height_um": round(eye_r["max_height_um"], 1),
                    "n_positive": eye_r["n_positive"],
                    "n_gradable": eye_r["n_gradable"],
                    "max_scan_idx": (
                        "" if eye_r["max_scan_idx"] is None else eye_r["max_scan_idx"]
                    ),
                    "max_base_width_um": round(eye_r.get("max_base_width_um", 0.0), 1),
                    "width_at_max_height_um": round(
                        eye_r.get("width_at_max_height_um", 0.0), 1
                    ),
                    "dsm_orientation": eye_r.get("dsm_orientation", "none"),
                    "steepness_index": round(eye_r.get("steepness_index", 0.0), 4),
                }
            )
        except Exception as exc:
            print(f"[ERROR] Failed to process '{name}': {exc}", file=sys.stderr)
            rows.append(
                {
                    "patient_id": patient_id,
                    "eye": eye,
                    "folder": name,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "is_dsm": "",
                    "max_height_um": "",
                    "n_positive": "",
                    "n_gradable": "",
                    "max_scan_idx": "",
                    "max_base_width_um": "",
                    "width_at_max_height_um": "",
                    "dsm_orientation": "",
                    "steepness_index": "",
                }
            )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Batch DSM detection for extracted radial OCT eye directories"
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Directory containing one subdirectory per eye",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="dsm_detection_results.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--seg-subdir",
        default="segmentation_unet",
        help="Subdirectory containing scan_XXX_contours.json files",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=50.0,
        help="Eye-level dome-height threshold in micrometers (default: 50.0)",
    )
    args = parser.parse_args()

    try:
        rows = run_batch(
            args.input,
            args.output,
            seg_subdir=args.seg_subdir,
            threshold_um=args.threshold,
            show_progress=True,
        )
    except FileNotFoundError as exc:
        parser.error(str(exc))

    n_total = len(rows)
    ok_rows = [r for r in rows if r["status"] == "ok"]
    n_ok = len(ok_rows)
    n_err = n_total - n_ok
    n_pos = sum(1 for r in ok_rows if r["is_dsm"] == 1)

    if n_total == 0:
        print(f"No eye subdirectories containing '{args.seg_subdir}' were found.")
    elif n_ok == 0:
        print(f"Processed {n_total} eyes: 0 succeeded, {n_err} failed.")
    else:
        pct = (n_pos / n_ok) * 100.0
        print(
            f"Completed: {n_ok}/{n_total} succeeded ({n_err} failed), "
            f"{n_pos} DSM-positive ({pct:.1f}% of succeeded eyes)."
        )
    print(f"Saved: {Path(args.output).expanduser().resolve()}")


if __name__ == "__main__":
    main()
