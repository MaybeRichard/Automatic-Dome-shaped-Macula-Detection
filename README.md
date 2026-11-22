# Automatic Dome-shaped Macula Detection

This repository contains the deterministic dome-shaped macula (DSM) geometric measurement and eye-level aggregation implementation reported in:

*Interpretable Automated Detection and Measurement of Dome-Shaped Macula on Optical Coherence Tomography*.

The release intentionally contains the algorithmic DSM analysis only. It does not contain private SCALE-HM clinical data, segmentation-training data, model checkpoints, or manuscript-specific statistical scripts.

## What the algorithm does

For each OCT B-scan, the module consumes a one-dimensional RPE outer border (Bruch's membrane, `BM`) contour and:

1. applies contour quality-control checks (coverage, central gaps, discontinuities, and spikes), Savitzky-Golay smoothing, and linear detrending;
2. locates the central dome apex and flanking tangent-contact points using fixed deterministic rules;
3. maps the selected landmarks to physical coordinates using the lateral and axial sampling intervals;
4. computes dome height as the signed Euclidean perpendicular distance from the physical apex to the physical tangent-line baseline, together with the orthogonal projection foot and projected base width; and
5. aggregates 12 radial meridians at the eye level, classifying an eye as DSM-positive when any gradable meridian reaches the 50-µm threshold.

The eye-level steepness index is defined as the maximum dome height divided by the projected base width on the same meridian as that maximum height. The implementation is fully deterministic for a fixed contour and fixed sampling intervals.

## Input layout

`analyze_patient` and the CLI scripts assume a standard 12-meridian fovea-centered radial protocol ordered at `0°, 15°, ..., 165°` (`scan_000` through `scan_011`):

```text
eye_directory/
├── metadata.json                         # optional; provides x dimension and axial sampling
├── oct_scans/                            # optional; used for B-scan background overlays
│   ├── scan_000.png
│   ├── scan_001.png
│   └── ...
└── segmentation_unet/                    # configurable via --seg-subdir
    ├── scan_000_contours.json
    ├── scan_001_contours.json
    └── ...
```

Each contour JSON file must contain a `BM` array with one y-coordinate (in pixels) per B-scan column; non-positive or non-finite values are treated as missing. The upstream segmentation step is outside this repository and should be supplied by an independently validated segmentation workflow.

When `metadata.json` is present, `param_scan_04.x_dimension_mm` (full lateral scan width in millimeters) and `param_scan_04.z_resolution_um` (axial sampling interval in micrometers) are used to derive physical spacing, with lateral spacing computed as `x_dimension_mm * 1000 / len(BM)`. When metadata are absent, the implementation defaults to `8.789 µm` laterally and `2.609 µm` axially.

For single B-scans or non-12-meridian protocols, call `tangent_line_dsm(bm_px, z_res_um=..., x_res_um=...)` directly from `pipeline/dsm_detection.py`.

## Installation

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Single-eye analysis

```bash
python pipeline/dsm_detection.py \
  --input /path/to/eye_directory \
  --save-vis
```

Outputs are written to `{input}/dsm_analysis/` (or `--output-dir`):

- `dsm_results.json` — per-scan and eye-level measurements
- `summary_report.png` and `scan_XXX_analysis.png` (when `--save-vis` is passed) — physical-coordinate overlays showing the RPE outer border, tangent-line baseline, contact points, apex, and perpendicular height line

Use `--seg-subdir` to specify an alternative contour directory name, and `--threshold` (default `50.0` µm) for threshold sensitivity analyses:

```bash
python pipeline/dsm_detection.py \
  --input /path/to/eye_directory \
  --seg-subdir my_contours \
  --threshold 50 \
  --save-vis
```

## Batch analysis

```bash
python pipeline/dsm_batch_detection.py \
  --input /path/to/extracted_eyes \
  --output dsm_detection_results.csv
```

The output CSV includes `status` (`ok` or `error`) and `error` columns so processing failures are recorded explicitly rather than misclassified as negative eyes, alongside `is_dsm`, `max_height_um`, `n_positive`, `n_gradable`, `max_scan_idx`, `max_base_width_um`, `width_at_max_height_um`, `dsm_orientation`, and `steepness_index`.

## Tests

```bash
pytest
```

## Scope and data availability

The clinical OCT data analyzed in the manuscript are governed by institutional agreements and are not redistributed. This repository provides the deterministic geometric measurement and eye-level aggregation code only.

## License

MIT. See [LICENSE](LICENSE). The license applies to the code in this repository and does not grant rights to any clinical data or third-party datasets.
