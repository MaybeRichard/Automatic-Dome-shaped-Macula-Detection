# Automatic Dome-shaped Macula Detection

Deterministic geometric measurement and eye-level aggregation code accompanying:

*Interpretable Automated Detection and Measurement of Dome-Shaped Macula on Optical Coherence Tomography*.

This repository provides the deterministic DSM geometry module only. Private SCALE-HM clinical data, model checkpoints, and upstream segmentation-training materials are not redistributed.

## Method overview

Each OCT B-scan is analyzed from its one-dimensional RPE outer border (`BM`) contour in four deterministic steps matching the manuscript:

1. **Contour quality control & smoothing** (`check_contour_quality`, `smooth_contour`) — excludes scans with insufficient coverage, large central gaps, or severe segmentation discontinuities, then applies a cubic Savitzky-Golay filter.
2. **Landmark selection** (`select_apex_and_baseline`) — detrends global tilt to locate the central dome apex and fits a flanking tangent-line baseline.
3. **Physical-coordinate dome height** (`physical_perpendicular_geometry`) — maps pixel landmarks `(x, y)` to physical coordinates `(s_x * x, s_z * y)` and computes the signed Euclidean perpendicular distance from apex to baseline plus the orthogonal projection foot.
4. **Eye-level radial aggregation** (`analyze_patient`) — aggregates 12 fovea-centered meridians (`0°, 15°, ..., 165°`), classifying an eye as DSM-positive when any gradable meridian reaches `50 µm`, and reporting maximum dome height, maximum projected base width, same-meridian steepness index (`H / W` on the maximum-height meridian), and meridional orientation (`horizontal`, `vertical`, `bidirectional`, or `oblique`).

## Input structure

```text
eye_directory/
├── metadata.json                # optional; param_scan_04.x_dimension_mm & z_resolution_um
├── oct_scans/                   # optional; B-scan PNGs for overlay visualization
│   └── scan_000.png ... scan_011.png
└── segmentation_unet/           # configurable via --seg-subdir
    └── scan_000_contours.json ... scan_011_contours.json
```

Each contour JSON contains a `BM` list of y-coordinates (pixels, one per B-scan column). If `metadata.json` is omitted, study defaults (`8.789 µm` lateral, `2.609 µm` axial) are used. For single B-scans or other scan protocols, call `tangent_line_dsm(bm_px, z_res_um=..., x_res_um=...)` directly.

## Usage

```bash
pip install -r requirements.txt

# Single eye (writes dsm_results.json and optional overlays to dsm_analysis/)
python pipeline/dsm_detection.py --input /path/to/eye_directory --save-vis

# Batch directory (records processing failures explicitly via status/error columns)
python pipeline/dsm_batch_detection.py --input /path/to/eyes_root --output dsm_results.csv

# Unit tests
pytest
```

## License

MIT. See [LICENSE](LICENSE).
