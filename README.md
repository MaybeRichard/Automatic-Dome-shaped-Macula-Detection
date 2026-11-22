# Automatic Dome-shaped Macula Detection

This repository contains the deterministic DSM geometry and eye-level aggregation implementation reported in:

*Interpretable Automated Detection and Measurement of Dome-Shaped Macula on Optical Coherence Tomography*.

The release intentionally contains the algorithmic DSM analysis only. It does not contain private SCALE-HM data, segmentation-training data, model checkpoints, or manuscript-specific statistical-analysis scripts.

## What the algorithm does

For each radial OCT B-scan, the pipeline consumes a one-dimensional BM/RPE-outer-border contour and:

1. smooths the contour and applies the fixed deterministic apex and tangent-contact rules;
2. maps the selected points to physical coordinates using the lateral and axial sampling intervals;
3. computes dome height as the signed Euclidean perpendicular distance from the apex to the tangent-line baseline;
4. reports the projected baseline width and per-scan measurements; and
5. classifies an eye as DSM-positive when any gradable meridian reaches the 50-μm height threshold.

The eye-level steepness index is the maximum height divided by the projected width on the same meridian as that maximum height. The implementation is deterministic for a fixed contour and fixed sampling intervals.

## Input layout

The single-eye detector expects an extracted eye directory with this structure:

```text
eye_directory/
├── metadata.json                         # optional; provides x dimension and axial sampling
├── oct_scans/
│   ├── scan_000.png
│   ├── scan_001.png
│   └── ...
└── segmentation_unet/
    ├── scan_000_contours.json
    ├── scan_001_contours.json
    └── ...
```

Each contour JSON file must contain a `BM` array with one y-coordinate per B-scan column. The upstream segmentation step is not part of this repository and can be supplied by an institution-specific or separately validated segmentation workflow.

When available, `metadata.json` should provide `param_scan_04.x_dimension_mm`
(the full lateral scan width in millimeters) and
`param_scan_04.z_resolution_um` (the axial sampling interval in micrometers).
The lateral sampling interval is derived from the full scan width and the
number of contour columns. If metadata are absent, the implementation uses the
study defaults of 8.789 μm laterally and 2.609 μm axially.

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

The command writes `dsm_results_v6.json` and, with `--save-vis`, physical-coordinate overlays to `dsm_analysis_v6/`.

The default eye-level threshold is 50 μm. A different threshold can be supplied explicitly for sensitivity analyses:

```bash
python pipeline/dsm_detection.py \
  --input /path/to/eye_directory \
  --threshold 50 \
  --save-vis
```

## Batch analysis

```bash
python pipeline/dsm_batch_detection.py \
  --input /path/to/extracted_eyes \
  --output dsm_detection_results.csv
```

Use `--seg-subdir` when the contour directory has a different name. The output CSV contains the maximum height, maximum projected width, same-meridian steepness index, orientation category, and eye-level DSM classification.

## Scope and data availability

The clinical OCT data used in the manuscript are not redistributed. This repository provides the deterministic geometry and aggregation code only. Users must supply their own appropriately validated contour extraction step and physical sampling metadata.

## License

MIT. The license applies to the code in this repository and does not grant rights to any clinical data or third-party datasets.
