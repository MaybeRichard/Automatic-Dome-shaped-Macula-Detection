"""Deterministic geometric detection and measurement of dome-shaped macula (DSM).

Consumes one-dimensional RPE outer border (Bruch's membrane) contours from a
12-meridian radial OCT acquisition, maps selected apex and tangent-contact
landmarks to physical coordinates, computes signed perpendicular dome height,
and aggregates eye-level morphological features across meridians.
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

SCAN_ANGLES = {i: i * 15 for i in range(12)}
DEFAULT_X_RES_UM = 8.789
DEFAULT_Z_RES_UM = 2.609


def _to_serializable(obj):
    """Recursively convert NumPy scalars/arrays to native JSON-safe types."""
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# ─── Core geometric algorithm ─────────────────────────────────────────────


def physical_perpendicular_geometry(
    apex_px,
    left_px,
    right_px,
    x_res_um,
    z_res_um,
):
    """Return signed physical dome height (µm) and orthogonal projection foot.

    Coordinates use image convention ``(column, row)``, with rows increasing
    downward. Baseline endpoints must be ordered left to right. An apex above
    the baseline (smaller row coordinate) yields a positive height.
    """
    spacing = np.asarray([x_res_um, z_res_um], dtype=float)
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError("Pixel sampling intervals must be finite and positive.")

    points = np.asarray([apex_px, left_px, right_px], dtype=float)
    if points.shape != (3, 2) or not np.all(np.isfinite(points)):
        raise ValueError("Apex and baseline endpoints must be finite 2D points.")

    apex, left, right = points * spacing
    direction = right - left
    length_sq = float(np.dot(direction, direction))
    if length_sq == 0:
        raise ValueError("Baseline endpoints must be distinct.")
    if direction[0] <= 0:
        raise ValueError("Baseline endpoints must be ordered left to right.")

    t = float(np.dot(apex - left, direction) / length_sq)
    foot_um = left + t * direction
    height_um = (
        direction[0] * (left[1] - apex[1])
        - direction[1] * (left[0] - apex[0])
    ) / np.sqrt(length_sq)
    foot_px = foot_um / spacing
    return {
        "height_um": float(height_um),
        "foot_x_px": float(foot_px[0]),
        "foot_y_px": float(foot_px[1]),
    }


def tangent_line_dsm(
    bm_px,
    z_res_um=DEFAULT_Z_RES_UM,
    x_res_um=DEFAULT_X_RES_UM,
    center_range_um=750,
    min_gap_px=20,
    threshold_um=50.0,
):
    """Run deterministic single-scan DSM detection and geometric measurement.

    Parameters
    ----------
    bm_px : array-like
        1D array of RPE outer border (BM) y-coordinates in pixels, one per
        B-scan column. Non-positive or non-finite entries are treated as
        missing.
    z_res_um : float
        Axial sampling interval in micrometers per pixel.
    x_res_um : float
        Lateral sampling interval in micrometers per pixel.
    center_range_um : float
        Half-width (µm) of the central window used for apex localization.
    min_gap_px : int
        Minimum horizontal separation (pixels) between baseline contact points.
    threshold_um : float
        Diagnostic dome-height cutoff (µm) for scan-level positivity.

    Returns
    -------
    dict
        Per-scan measurement and quality-control dictionary.
    """
    n = len(bm_px)
    bm = np.array(bm_px, dtype=float)
    valid = np.isfinite(bm) & (bm > 0)

    result = {
        "height_um": 0.0,
        "foot_x_px": None,
        "foot_y_px": None,
        "apex_idx": None,
        "apex_y": None,
        "base_left_idx": None,
        "base_right_idx": None,
        "base_left_y": None,
        "base_right_y": None,
        "baseline_y": None,
        "base_width_um": 0.0,
        "positive": False,
        "gradable": True,
        "skip_reason": None,
    }

    n_valid = np.sum(valid)
    if n_valid < n * 0.3:
        result["gradable"] = False
        result["skip_reason"] = "low_coverage"
        return result

    # Check for large contour gaps in the central region.
    gap_threshold_px = int(50 / x_res_um)
    max_gap = 0
    in_gap = False
    gap_start = 0
    center = n // 2
    cr_px = int(center_range_um / x_res_um)
    for i in range(max(0, center - cr_px * 2), min(n, center + cr_px * 2)):
        if not valid[i]:
            if not in_gap:
                gap_start = i
                in_gap = True
        else:
            if in_gap:
                gap_len = i - gap_start
                max_gap = max(max_gap, gap_len)
                in_gap = False

    if max_gap > gap_threshold_px * 3:
        result["gradable"] = False
        result["skip_reason"] = "large_gap"
        return result

    # Contour quality control based on coverage, discontinuities, and spikes.
    bm_valid_vals = bm[valid]
    valid_positions = np.where(valid)[0]

    if n_valid < n * 0.6:
        result["gradable"] = False
        result["skip_reason"] = "low_bm_coverage"
        return result

    if len(bm_valid_vals) > 10:
        all_diffs = np.abs(np.diff(bm_valid_vals))
        pos_diffs = np.diff(valid_positions)

        nearby_mask = pos_diffs <= 10
        nearby_diffs = all_diffs[nearby_mask] if np.any(nearby_mask) else all_diffs

        if len(nearby_diffs) > 0:
            max_jump = np.max(nearby_diffs)
            n_large = np.sum(nearby_diffs > 30)

            if max_jump > 100:
                result["gradable"] = False
                result["skip_reason"] = "large_jump"
                return result

            if n_large > 3:
                result["gradable"] = False
                result["skip_reason"] = "noisy_segmentation"
                return result

        if np.max(all_diffs) > 150:
            result["gradable"] = False
            result["skip_reason"] = "extreme_discontinuity"
            return result

        spike_threshold = 40
        spike_window = 30
        for i in range(len(all_diffs)):
            if all_diffs[i] < spike_threshold:
                continue
            sign_i = 1 if bm_valid_vals[i + 1] > bm_valid_vals[i] else -1
            for j in range(i + 1, min(i + spike_window, len(all_diffs))):
                if all_diffs[j] < spike_threshold:
                    continue
                sign_j = 1 if bm_valid_vals[j + 1] > bm_valid_vals[j] else -1
                if sign_i != sign_j:
                    result["gradable"] = False
                    result["skip_reason"] = "segmentation_spike"
                    return result

    # Smooth contour with a Savitzky-Golay filter.
    bm_smooth = bm.copy()
    bm_smooth[~valid] = np.nan
    valid_idx = np.where(valid)[0]
    if len(valid_idx) > 30:
        bm_temp = np.interp(np.arange(n), valid_idx, bm[valid_idx])
        win = min(25, n // 2 * 2 - 1)
        bm_temp = savgol_filter(bm_temp, max(5, win), 3) if win >= 5 else bm_temp
        bm_smooth = bm_temp.copy()
        bm_smooth[~valid] = np.nan

    # Central search region.
    sl, sr = max(0, center - cr_px), min(n, center + cr_px)
    edge_margin = int(100 / x_res_um)

    # Remove linear global tilt before localizing the central apex.
    valid_for_trend = np.isfinite(bm_smooth)
    x_arr = np.arange(n)
    if np.sum(valid_for_trend) > 20:
        trend_coeffs = np.polyfit(
            x_arr[valid_for_trend],
            bm_smooth[valid_for_trend],
            1,
        )
        trend_line = np.polyval(trend_coeffs, x_arr)
        bm_detrended = bm_smooth - trend_line
    else:
        bm_detrended = bm_smooth.copy()

    central_dt = bm_detrended[sl:sr].copy()
    central_dt_valid = np.isfinite(central_dt)
    if not np.any(central_dt_valid):
        result["skip_reason"] = "no_valid_center"
        return result
    central_dt[~central_dt_valid] = np.inf
    apex_local = np.argmin(central_dt)
    apex_idx = sl + apex_local
    apex_y = bm_smooth[apex_idx]
    if not np.isfinite(apex_y):
        result["skip_reason"] = "apex_is_nan"
        return result

    # Verify bilateral descent around the detrended apex.
    detrend_apex_y = bm_detrended[apex_idx]
    left_region = bm_detrended[edge_margin:apex_idx]
    right_region = bm_detrended[apex_idx : n - edge_margin]

    left_valid_r = left_region[np.isfinite(left_region)]
    right_valid_r = right_region[np.isfinite(right_region)]

    if len(left_valid_r) < min_gap_px or len(right_valid_r) < min_gap_px:
        result["skip_reason"] = "too_narrow"
        return result

    left_descent = np.max(left_valid_r) - detrend_apex_y
    right_descent = np.max(right_valid_r) - detrend_apex_y

    min_descent_px = 3
    if left_descent < min_descent_px or right_descent < min_descent_px:
        result["skip_reason"] = "no_valley"
        return result

    # Deterministic discrete-angle search for flanking tangent-contact points.
    best_height = 0
    best_left = None
    best_right = None
    best_left_y = None
    best_right_y = None

    angles = np.arange(-20, 21, 1)

    for angle_deg in angles:
        slope = np.tan(np.radians(angle_deg))
        critical_y0 = bm_smooth - (x_arr - center) * slope
        critical_y0[~np.isfinite(bm_smooth)] = -np.inf

        sorted_idx = np.argsort(-critical_y0)
        touch1 = sorted_idx[0]
        if not np.isfinite(critical_y0[touch1]):
            continue
        touch1_side = "left" if touch1 < apex_idx else "right"

        if touch1 < edge_margin or touch1 > n - edge_margin:
            continue

        for k in range(1, min(len(sorted_idx), 200)):
            touch2 = sorted_idx[k]
            if not np.isfinite(critical_y0[touch2]):
                continue
            touch2_side = "left" if touch2 < apex_idx else "right"

            if touch1_side == touch2_side:
                continue
            if abs(touch2 - touch1) < min_gap_px:
                continue
            if touch2 < edge_margin or touch2 > n - edge_margin:
                continue

            left_t = min(touch1, touch2)
            right_t = max(touch1, touch2)
            if not (left_t < apex_idx < right_t):
                continue

            y0 = critical_y0[touch2]
            line_at_apex = y0 + (apex_idx - center) * slope
            h_px = line_at_apex - apex_y

            if h_px > best_height:
                best_height = h_px
                best_left = int(left_t)
                best_right = int(right_t)
                best_left_y = float(y0 + (left_t - center) * slope)
                best_right_y = float(y0 + (right_t - center) * slope)
            break

    if best_left is None:
        result["skip_reason"] = "no_baseline"
        return result

    # Reject candidate baselines anchored near raw contour discontinuities.
    base_check_radius = 20
    jump_at_base_threshold = 25
    for bidx in (best_left, best_right):
        local_start = max(0, bidx - base_check_radius)
        local_end = min(n, bidx + base_check_radius + 1)
        local_raw = bm[local_start:local_end]
        local_valid = local_raw[np.isfinite(local_raw) & (local_raw > 0)]
        if len(local_valid) > 3:
            local_jumps = np.abs(np.diff(local_valid))
            if np.max(local_jumps) > jump_at_base_threshold:
                result["skip_reason"] = "jump_near_base"
                return result

    # Reject candidate baselines anchored too close to the scan edges.
    min_base_margin = max(edge_margin * 4, int(n * 0.08))
    if best_left < min_base_margin or best_right > n - min_base_margin:
        result["skip_reason"] = "base_at_edge"
        return result

    lx, ly = best_left, best_left_y
    rx, ry = best_right, best_right_y
    dx, dy = rx - lx, ry - ly
    ll = np.sqrt(dx**2 + dy**2)
    if ll < 1e-6:
        return result

    physical = physical_perpendicular_geometry(
        (apex_idx, apex_y),
        (lx, ly),
        (rx, ry),
        x_res_um,
        z_res_um,
    )
    height_um = physical["height_um"]

    t_apex = (apex_idx - lx) / (rx - lx) if (rx - lx) != 0 else 0
    baseline_y_at_apex = ly + t_apex * (ry - ly)

    projected_width_px = abs(int(best_right) - int(best_left))
    projected_width_um = projected_width_px * x_res_um

    result.update(
        {
            "height_um": float(height_um),
            "foot_x_px": physical["foot_x_px"],
            "foot_y_px": physical["foot_y_px"],
            "apex_idx": int(apex_idx),
            "apex_y": float(apex_y),
            "base_left_idx": int(best_left),
            "base_right_idx": int(best_right),
            "base_left_y": float(best_left_y),
            "base_right_y": float(best_right_y),
            "baseline_y": float(baseline_y_at_apex),
            "base_width_um": float(projected_width_um),
            "positive": height_um >= threshold_um,
        }
    )
    return result


# ─── Eye-level aggregation ────────────────────────────────────────────────


def analyze_patient(
    patient_dir,
    seg_subdir="segmentation_unet",
    threshold_um=50.0,
):
    """Analyze a 12-meridian radial OCT directory (0°, 15°, ..., 165°)."""
    patient_dir = Path(patient_dir)
    seg_dir = patient_dir / seg_subdir

    z_res, x_res = DEFAULT_Z_RES_UM, DEFAULT_X_RES_UM
    spacing_source = {"x": "default", "z": "default"}
    meta_path = patient_dir / "metadata.json"
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        if isinstance(meta, dict) and isinstance(meta.get("param_scan_04"), dict):
            p2 = meta["param_scan_04"]
            z_candidate = p2.get("z_resolution_um")
            if isinstance(z_candidate, (int, float)) and np.isfinite(z_candidate) and z_candidate > 0:
                z_res = float(z_candidate)
                spacing_source["z"] = "metadata.param_scan_04.z_resolution_um"

            x_dim = p2.get("x_dimension_mm", 0)
            if isinstance(x_dim, (int, float)) and np.isfinite(x_dim) and x_dim > 0:
                for i in range(12):
                    cp = seg_dir / f"scan_{i:03d}_contours.json"
                    if cp.exists():
                        with open(cp, encoding="utf-8") as f2:
                            d = json.load(f2)
                        bm_vals = d.get("BM")
                        if isinstance(bm_vals, list) and len(bm_vals) > 0:
                            x_res = (float(x_dim) * 1000.0) / len(bm_vals)
                            spacing_source["x"] = (
                                "metadata.param_scan_04.x_dimension_mm / BM columns"
                            )
                            break

    scan_results = []
    for i in range(12):
        cp = seg_dir / f"scan_{i:03d}_contours.json"
        if not cp.exists():
            scan_results.append(
                {
                    "scan_idx": i,
                    "angle_deg": SCAN_ANGLES.get(i, i * 15),
                    "gradable": False,
                    "height_um": 0.0,
                    "base_width_um": 0.0,
                    "positive": False,
                    "skip_reason": "missing_contour",
                }
            )
            continue
        with open(cp, encoding="utf-8") as f:
            contours = json.load(f)
        bm = contours.get("BM", [])
        if not bm:
            scan_results.append(
                {
                    "scan_idx": i,
                    "angle_deg": SCAN_ANGLES.get(i, i * 15),
                    "gradable": False,
                    "height_um": 0.0,
                    "base_width_um": 0.0,
                    "positive": False,
                    "skip_reason": "empty_contour",
                }
            )
            continue

        sr = tangent_line_dsm(
            bm,
            z_res_um=z_res,
            x_res_um=x_res,
            threshold_um=threshold_um,
        )
        sr["scan_idx"] = i
        sr["angle_deg"] = SCAN_ANGLES.get(i, i * 15)
        scan_results.append(sr)

    gradable = [s for s in scan_results if s.get("gradable", False)]
    positive = [s for s in gradable if s.get("positive", False)]
    heights = [s["height_um"] for s in gradable if s["height_um"] > 0]

    max_h = max(heights) if heights else 0.0
    max_idx = None
    if heights:
        for s in scan_results:
            if s.get("height_um", 0) == max_h:
                max_idx = s["scan_idx"]
                break

    # Any gradable meridian reaching the height threshold makes the eye DSM-positive.
    is_dsm = len(positive) > 0

    max_width = 0.0
    max_width_scan = None
    width_at_max_height = 0.0
    dsm_orientation = "none"
    steepness_index = 0.0

    if is_dsm:
        for s in scan_results:
            w = s.get("base_width_um", 0.0)
            if w > max_width:
                max_width = w
                max_width_scan = s["scan_idx"]

        if max_idx is not None:
            max_height_scan = next(
                (s for s in scan_results if s.get("scan_idx") == max_idx),
                None,
            )
            if max_height_scan is not None:
                width_at_max_height = max_height_scan.get("base_width_um", 0.0)

        # Near-horizontal B-scans: 0°, 15°, 165° (indices 0, 1, 11).
        # Near-vertical B-scans: 75°, 90°, 105° (indices 5, 6, 7).
        # A dome seen on a near-vertical B-scan corresponds to a horizontal ridge.
        horizontal_bscans = {0, 1, 11}
        vertical_bscans = {5, 6, 7}
        h_bscan_pos = any(
            s.get("positive")
            for s in scan_results
            if s["scan_idx"] in horizontal_bscans
        )
        v_bscan_pos = any(
            s.get("positive")
            for s in scan_results
            if s["scan_idx"] in vertical_bscans
        )
        if h_bscan_pos and v_bscan_pos:
            dsm_orientation = "bidirectional"
        elif v_bscan_pos:
            dsm_orientation = "horizontal"
        elif h_bscan_pos:
            dsm_orientation = "vertical"
        else:
            dsm_orientation = "oblique"

        if width_at_max_height > 0:
            steepness_index = max_h / width_at_max_height

    eye = {
        "is_dsm": is_dsm,
        "max_height_um": float(max_h),
        "max_scan_idx": max_idx,
        "n_positive": len(positive),
        "n_gradable": len(gradable),
        "max_base_width_um": float(max_width),
        "max_width_scan_idx": max_width_scan,
        "width_at_max_height_um": float(width_at_max_height),
        "si_width_scan_idx": max_idx,
        "dsm_orientation": dsm_orientation,
        "steepness_index": float(steepness_index),
    }

    return {
        "patient_dir": str(patient_dir),
        "params": {
            "z_res_um": z_res,
            "x_res_um": x_res,
            "threshold_um": threshold_um,
            "spacing_source": spacing_source,
            "seg_subdir": seg_subdir,
            "height_definition": "physical perpendicular distance to tangent baseline",
            "si_definition": "maximum height divided by projected width on the maximum-height meridian",
            "eye_level_rule": "any gradable meridian reaching threshold",
        },
        "scan_results": scan_results,
        "eye_level": eye,
    }


# ─── Visualization ────────────────────────────────────────────────────────


def _plot_scan_overlay(
    ax,
    sr,
    patient_dir,
    seg_subdir,
    x_res,
    z_res,
    detailed=False,
):
    """Render a single B-scan (if present) with contour and geometric overlay."""
    from PIL import Image

    si = sr["scan_idx"]
    scan_path = patient_dir / "oct_scans" / f"scan_{si:03d}.png"
    cp = patient_dir / seg_subdir / f"scan_{si:03d}_contours.json"

    bm = np.array([], dtype=float)
    if cp.exists():
        with open(cp, encoding="utf-8") as f:
            contours = json.load(f)
        bm = np.array(contours.get("BM", []), dtype=float)

    img = None
    if scan_path.exists():
        img = np.array(Image.open(scan_path))
        height_px, width_px = img.shape[:2]
        if len(bm) > 0 and width_px != len(bm):
            warnings.warn(
                f"Scan {si:03d}: image width ({width_px} px) does not match "
                f"BM contour length ({len(bm)} columns); overlay alignment may be inaccurate.",
                stacklevel=2,
            )
        ax.imshow(
            img,
            cmap="gray",
            extent=[0, width_px * x_res, height_px * z_res, 0],
            aspect="equal",
        )
    else:
        ax.set_facecolor("#111111")
        ax.set_aspect("equal", adjustable="box")

    if len(bm) > 0:
        valid = np.isfinite(bm) & (bm > 0)
        if np.any(valid):
            ax.plot(
                np.arange(len(bm))[valid] * x_res,
                bm[valid] * z_res,
                color="#00d4ff",
                lw=1.1 if detailed else 0.7,
                alpha=0.9 if detailed else 0.8,
                label="RPE outer border" if detailed else None,
            )

    if (
        sr.get("apex_idx") is not None
        and sr.get("apex_y") is not None
        and sr.get("baseline_y") is not None
    ):
        apex_x_um = float(sr["apex_idx"]) * x_res
        apex_y_um = float(sr["apex_y"]) * z_res
        ax.plot(
            apex_x_um,
            apex_y_um,
            "o",
            color="#e53935",
            ms=6 if detailed else 3,
            zorder=10,
            label="Apex" if detailed else None,
        )

        imgw = len(bm) if len(bm) else (img.shape[1] if img is not None else 1024)
        bli = sr.get("base_left_idx", 0)
        bri = sr.get("base_right_idx", imgw - 1)
        bly = sr.get("base_left_y", sr["baseline_y"])
        bry = sr.get("base_right_y", sr["baseline_y"])
        dx = bri - bli
        dy = bry - bly
        if dx != 0:
            slope = dy / dx
            y_at_0 = bly + (0 - bli) * slope
            y_at_end = bly + (imgw - 1 - bli) * slope
        else:
            y_at_0 = bly
            y_at_end = bry

        ax.plot(
            [0, (imgw - 1) * x_res],
            [y_at_0 * z_res, y_at_end * z_res],
            "--" if detailed else "-",
            color="#ff9800",
            lw=1.2 if detailed else 0.8,
            alpha=0.9 if detailed else 0.7,
            label="Tangent baseline" if detailed else None,
        )

        foot_x = sr.get("foot_x_px")
        foot_y = sr.get("foot_y_px")
        if foot_x is not None and foot_y is not None:
            ax.plot(
                [apex_x_um, float(foot_x) * x_res],
                [apex_y_um, float(foot_y) * z_res],
                "-",
                color="#e53935",
                lw=1.6 if detailed else 1.0,
                zorder=9,
                label="Perpendicular height" if detailed else None,
            )

        ax.plot(
            float(bli) * x_res,
            float(bly) * z_res,
            "^",
            color="#ff9800",
            ms=6 if detailed else 2.5,
            label="Baseline contacts" if detailed else None,
        )
        ax.plot(
            float(bri) * x_res,
            float(bry) * z_res,
            "^",
            color="#ff9800",
            ms=6 if detailed else 2.5,
        )

    if img is None:
        ax.invert_yaxis()


def visualize_patient(results, patient_dir, output_dir):
    """Generate an eye-level summary figure and per-scan overlay PNGs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    patient_dir = Path(patient_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    eye = results["eye_level"]
    scans = results["scan_results"]
    params = results.get("params", {})
    seg_subdir = params.get("seg_subdir", "segmentation_unet")
    x_res = float(params.get("x_res_um", DEFAULT_X_RES_UM))
    z_res = float(params.get("z_res_um", DEFAULT_Z_RES_UM))
    threshold = float(params.get("threshold_um", 50.0))

    # Summary report figure.
    fig = plt.figure(figsize=(18, 13))
    gs_top = fig.add_gridspec(
        3,
        4,
        left=0.03,
        right=0.97,
        top=0.93,
        bottom=0.40,
        hspace=0.35,
        wspace=0.08,
    )
    for i, sr in enumerate(scans):
        ax = fig.add_subplot(gs_top[i // 4, i % 4])
        _plot_scan_overlay(
            ax,
            sr,
            patient_dir,
            seg_subdir,
            x_res,
            z_res,
            detailed=False,
        )
        h = sr.get("height_um", 0.0)
        title_color = (
            "#c62828" if sr.get("positive") else ("#e65100" if h >= 40 else "#222222")
        )
        ax.set_title(
            f'{sr.get("angle_deg", i * 15)}° S{i}: {h:.0f} µm',
            fontsize=8,
            color=title_color,
            fontweight="bold",
        )
        ax.set_xticks([])
        ax.set_yticks([])

    ax_bar = fig.add_axes([0.08, 0.05, 0.85, 0.28])
    heights = [s.get("height_um", 0.0) for s in scans]
    colors = [
        "#e53935" if s.get("positive") else ("#fb8c00" if s.get("height_um", 0.0) >= 40 else "steelblue")
        for s in scans
    ]
    labels = [f"{s.get('angle_deg', i * 15)}°\nS{i}" for i, s in enumerate(scans)]
    ax_bar.bar(range(len(scans)), heights, color=colors)
    ax_bar.set_xticks(range(len(scans)))
    ax_bar.set_xticklabels(labels, fontsize=7)
    ax_bar.set_ylabel("DSM Height (µm)", fontsize=10)
    ax_bar.set_xlabel("Scan Index (Meridian)", fontsize=10)
    ax_bar.axhline(
        threshold,
        color="#c62828",
        ls="--",
        lw=1.5,
        label=f"Threshold ({threshold:g} µm)",
    )
    ax_bar.axhline(
        40,
        color="#fb8c00",
        ls="--",
        lw=1,
        alpha=0.7,
        label="Borderline (40 µm)",
    )
    ax_bar.legend(fontsize=8, loc="upper right")

    status = "DSM POSITIVE" if eye["is_dsm"] else "NEGATIVE"
    status_color = "#c62828" if eye["is_dsm"] else "#2e7d32"
    fig.suptitle(
        f"Automated DSM Detection (Tangent-Line Method): {status}\n"
        f'Max Height: {eye["max_height_um"]:.1f} µm (Scan {eye["max_scan_idx"]}) | '
        f'Positive Meridians: {eye["n_positive"]}/{eye["n_gradable"]}',
        fontsize=13,
        fontweight="bold",
        color=status_color,
        y=0.99,
    )

    fig.savefig(output_dir / "summary_report.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Per-scan detailed visualizations.
    for sr in scans:
        si = sr["scan_idx"]
        fig, ax = plt.subplots(figsize=(12, 6))
        _plot_scan_overlay(
            ax,
            sr,
            patient_dir,
            seg_subdir,
            x_res,
            z_res,
            detailed=True,
        )
        h = sr.get("height_um", 0.0)
        scan_status = "POSITIVE" if sr.get("positive") else "NEGATIVE"
        ax.set_title(
            f'Scan {si} ({sr.get("angle_deg", si * 15)}°) | {scan_status} | Height: {h:.1f} µm',
            fontsize=13,
            fontweight="bold",
            color="#c62828" if sr.get("positive") else "#2e7d32",
        )
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="lower right", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

        fig.savefig(output_dir / f"scan_{si:03d}_analysis.png", dpi=100, bbox_inches="tight")
        plt.close(fig)


# ─── CLI ──────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Deterministic single-eye DSM detection and measurement (tangent-line method)"
    )
    parser.add_argument("--input", "-i", required=True, help="Eye directory path")
    parser.add_argument(
        "--seg-subdir",
        type=str,
        default="segmentation_unet",
        help="Subdirectory containing scan_XXX_contours.json files",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=50.0,
        help="Diagnostic dome-height threshold in micrometers (default: 50.0)",
    )
    parser.add_argument(
        "--save-vis",
        action="store_true",
        help="Save summary_report.png and per-scan overlay PNGs",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: {input}/dsm_analysis)",
    )
    args = parser.parse_args()

    patient_dir = Path(args.input)
    results = analyze_patient(str(patient_dir), args.seg_subdir, args.threshold)
    eye = results["eye_level"]

    out = Path(args.output_dir) if args.output_dir else patient_dir / "dsm_analysis"
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "dsm_results.json", "w", encoding="utf-8") as f:
        json.dump(_to_serializable(results), f, indent=2)

    if args.save_vis:
        visualize_patient(results, patient_dir, out)

    print(f"\n{'=' * 60}")
    print("Automated DSM Detection (Tangent-Line Method)")
    print(f"{'=' * 60}")
    print(f"Eye: {patient_dir.name}")
    print(f"Status: {'DSM POSITIVE' if eye['is_dsm'] else 'NEGATIVE'}")
    print(f"Max Height: {eye['max_height_um']:.1f} µm (Scan {eye['max_scan_idx']})")
    print(f"Positive Meridians: {eye['n_positive']}/{eye['n_gradable']}")
    print(f"{'=' * 60}")
    for sr in results["scan_results"]:
        h = sr.get("height_um", 0.0)
        flag = "[DSM]" if sr.get("positive") else ""
        skip = f'  ({sr["skip_reason"]})' if sr.get("skip_reason") else ""
        print(f"  Scan {sr['scan_idx']:2d} ({sr.get('angle_deg', 0):3d}°): {h:7.1f} µm {flag}{skip}")

    return results


if __name__ == "__main__":
    main()
