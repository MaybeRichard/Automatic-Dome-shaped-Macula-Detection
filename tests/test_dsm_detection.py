"""Unit tests for the deterministic DSM geometry and aggregation pipeline."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "pipeline"))

import dsm_detection  # noqa: E402
from dsm_batch_detection import run_batch  # noqa: E402
from dsm_detection import (  # noqa: E402
    analyze_patient,
    physical_perpendicular_geometry,
    tangent_line_dsm,
    visualize_patient,
)


def _known_dome(n=401, amplitude_px=100.0):
    x = np.arange(n, dtype=float)
    return 300.0 - amplitude_px * np.maximum(0.0, 1.0 - ((x - 200.0) / 120.0) ** 2)


def test_physical_perpendicular_geometry_horizontal_and_anisotropic():
    horiz = physical_perpendicular_geometry((50, 100), (0, 200), (100, 200), 8.0, 2.0)
    assert horiz["height_um"] == pytest.approx(200.0)
    assert horiz["foot_x_px"] == pytest.approx(50.0)
    assert horiz["foot_y_px"] == pytest.approx(200.0)

    apex = (20.0, 40.0)
    left, right = (-30.0, 100.0), (70.0, 160.0)
    tilted = physical_perpendicular_geometry(apex, left, right, 2.0, 5.0)
    fx, fy = tilted["foot_x_px"], tilted["foot_y_px"]
    assert (
        (apex[0] - fx) * 2.0 * (right[0] - left[0]) * 2.0
        + (apex[1] - fy) * 5.0 * (right[1] - left[1]) * 5.0
    ) == pytest.approx(0.0, abs=1e-9)
    assert tilted["height_um"] == pytest.approx(249.6150883)


def test_physical_perpendicular_geometry_validation():
    for spacing in ((0, 2), (-1, 2), (np.inf, 2), (8, np.nan)):
        with pytest.raises(ValueError):
            physical_perpendicular_geometry((50, 100), (0, 200), (100, 200), *spacing)
    with pytest.raises(ValueError):
        physical_perpendicular_geometry((1, 1), (0, 2), (0, 2), 8, 2)
    with pytest.raises(ValueError):
        physical_perpendicular_geometry((50, 100), (100, 200), (0, 200), 8, 2)


def test_tangent_line_dsm_is_deterministic():
    curve = _known_dome()
    res1 = tangent_line_dsm(curve, z_res_um=2.0, x_res_um=8.0, threshold_um=50.0)
    res2 = tangent_line_dsm(curve, z_res_um=2.0, x_res_um=8.0, threshold_um=50.0)
    assert res1 == res2
    assert res1["gradable"] is True
    assert res1["positive"] is True
    assert res1["height_um"] > 150.0


def test_eye_level_si_uses_same_meridian_width(tmp_path, monkeypatch):
    seg = tmp_path / "custom_seg"
    seg.mkdir()
    for i in range(12):
        (seg / f"scan_{i:03d}_contours.json").write_text(json.dumps({"BM": [float(i + 1)]}), encoding="utf-8")

    def fake_tangent(bm, **kwargs):
        scan_idx = int(bm[0]) - 1
        height, width = {0: (70.0, 100.0), 1: (80.0, 200.0), 2: (0.0, 1000.0)}.get(scan_idx, (0.0, 100.0))
        return {
            "height_um": height, "base_width_um": width,
            "foot_x_px": None, "foot_y_px": None, "apex_idx": None, "apex_y": None,
            "base_left_idx": None, "base_right_idx": None, "base_left_y": None,
            "base_right_y": None, "baseline_y": None,
            "positive": height >= 50.0, "gradable": True, "skip_reason": None,
        }

    monkeypatch.setattr(dsm_detection, "tangent_line_dsm", fake_tangent)
    eye = analyze_patient(tmp_path, seg_subdir="custom_seg")["eye_level"]
    assert eye["is_dsm"] is True
    assert eye["max_scan_idx"] == 1
    assert eye["max_width_scan_idx"] == 2
    assert eye["width_at_max_height_um"] == pytest.approx(200.0)
    assert eye["steepness_index"] == pytest.approx(0.4)


def test_visualize_patient_respects_custom_seg_subdir_without_images(tmp_path):
    seg = tmp_path / "alt_contours"
    seg.mkdir()
    (tmp_path / "metadata.json").write_text(
        json.dumps({"param_scan_04": {"z_resolution_um": 2.0, "x_dimension_mm": 3.208}}),
        encoding="utf-8",
    )
    (seg / "scan_006_contours.json").write_text(json.dumps({"BM": _known_dome().tolist()}), encoding="utf-8")

    results = analyze_patient(tmp_path, seg_subdir="alt_contours")
    assert results["eye_level"]["is_dsm"] is True
    assert results["eye_level"]["dsm_orientation"] == "horizontal"

    out_dir = tmp_path / "vis_out"
    visualize_patient(results, tmp_path, out_dir)
    assert (out_dir / "summary_report.png").exists()
    assert (out_dir / "scan_006_analysis.png").exists()


def test_batch_records_errors_explicitly_and_handles_empty_dir(tmp_path):
    empty_in = tmp_path / "empty"
    empty_in.mkdir()
    empty_csv = tmp_path / "empty.csv"
    assert run_batch(empty_in, empty_csv, show_progress=False) == []
    with open(empty_csv, encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert "status" in header and "error" in header and "eye_id" in header

    cohort = tmp_path / "cohort"
    ok_eye = cohort / "eye_01"
    (ok_eye / "segmentation_unet").mkdir(parents=True)
    (ok_eye / "segmentation_unet" / "scan_006_contours.json").write_text(
        json.dumps({"BM": _known_dome().tolist()}), encoding="utf-8"
    )
    bad_eye = cohort / "eye_02"
    (bad_eye / "segmentation_unet").mkdir(parents=True)
    (bad_eye / "segmentation_unet" / "scan_000_contours.json").write_text("{bad json", encoding="utf-8")

    rows = run_batch(cohort, tmp_path / "batch.csv", show_progress=False)
    by_id = {r["eye_id"]: r for r in rows}
    assert by_id["eye_01"]["status"] == "ok" and by_id["eye_01"]["is_dsm"] == 1
    assert by_id["eye_02"]["status"] == "error" and by_id["eye_02"]["is_dsm"] == ""
