"""Deterministic geometric detection and measurement of dome-shaped macula (DSM).

Implements the geometric stage described in:
"Interpretable Automated Detection and Measurement of Dome-Shaped Macula
on Optical Coherence Tomography."

Pipeline steps per B-scan:
  1. Contour quality control (`check_contour_quality`)
  2. Savitzky-Golay smoothing (`smooth_contour`)
  3. Deterministic apex and tangent-baseline selection (`select_apex_and_baseline`)
  4. Physical-coordinate perpendicular height (`physical_perpendicular_geometry`)
Eye-level aggregation (`analyze_patient`) summarizes all 12 radial meridians
(0°, 15°, ..., 165°), classifying an eye as DSM-positive when any gradable
meridian reaches the 50-µm height threshold.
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

# Fixed contour quality-control parameters
MIN_INITIAL_COVERAGE = 0.30
MIN_FULL_COVERAGE = 0.60
MAX_NEARBY_JUMP_PX = 100.0
LARGE_JUMP_PX = 30.0
MAX_LARGE_JUMPS = 3
MAX_GLOBAL_JUMP_PX = 150.0
SPIKE_JUMP_PX = 40.0
SPIKE_WINDOW = 30

# Fixed deterministic landmark-selection parameters
MIN_VALLEY_DESCENT_PX = 3.0
TANGENT_SEARCH_DEGREES = np.arange(-20, 21, 1)
TANGENT_CANDIDATE_LIMIT = 200
BASE_SMOOTH_RADIUS_PX = 20
MAX_BASE_JUMP_PX = 25.0


def _to_serializable(obj):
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


# ─── Step 1: Contour quality control ──────────────────────────────────────


def check_contour_quality(bm, valid, x_res_um, center_range_um):
    """Return skip reason string if contour fails quality control, else None."""
    n = len(bm)
    n_valid = int(np.sum(valid))
    if n_valid < n * MIN_INITIAL_COVERAGE:
        return "low_coverage"

    # Central gap check
    center = n // 2
    cr_px = int(center_range_um / x_res_um)
    gap_limit_px = int(50 / x_res_um) * 3
    max_gap, in_gap, gap_start = 0, False, 0
    for i in range(max(0, center - cr_px * 2), min(n, center + cr_px * 2)):
        if not valid[i]:
            if not in_gap:
                gap_start, in_gap = i, True
        elif in_gap:
            max_gap = max(max_gap, i - gap_start)
            in_gap = False
    if max_gap > gap_limit_px:
        return "large_gap"

    if n_valid < n * MIN_FULL_COVERAGE:
        return "low_bm_coverage"

    vals = bm[valid]
    if len(vals) > 10:
        all_diffs = np.abs(np.diff(vals))
        pos_diffs = np.diff(np.where(valid)[0])
        nearby = all_diffs[pos_diffs <= 10] if np.any(pos_diffs <= 10) else all_diffs
        if len(nearby) > 0:
            if np.max(nearby) > MAX_NEARBY_JUMP_PX:
                return "large_jump"
            if np.sum(nearby > LARGE_JUMP_PX) > MAX_LARGE_JUMPS:
                return "noisy_segmentation"
        if np.max(all_diffs) > MAX_GLOBAL_JUMP_PX:
            return "extreme_discontinuity"
        for i in range(len(all_diffs)):
            if all_diffs[i] < SPIKE_JUMP_PX:
                continue
            sign_i = 1 if vals[i + 1] > vals[i] else -1
            for j in range(i + 1, min(i + SPIKE_WINDOW, len(all_diffs))):
                if all_diffs[j] < SPIKE_JUMP_PX:
                    continue
                sign_j = 1 if vals[j + 1] > vals[j] else -1
                if sign_i != sign_j:
                    return "segmentation_spike"
    return None


# ─── Step 2: Savitzky-Golay smoothing ─────────────────────────────────────


def smooth_contour(bm, valid):
    """Apply cubic Savitzky-Golay smoothing across valid contour columns."""
    n = len(bm)
    out = bm.copy()
    out[~valid] = np.nan
    valid_idx = np.where(valid)[0]
    if len(valid_idx) > 30:
        interp = np.interp(np.arange(n), valid_idx, bm[valid_idx])
        win = min(25, n // 2 * 2 - 1)
        out = savgol_filter(interp, max(5, win), 3) if win >= 5 else interp
        out = out.copy()
        out[~valid] = np.nan
    return out


# ─── Step 3: Deterministic apex & tangent-baseline selection ──────────────


def select_apex_and_baseline(bm_raw, bm_smooth, x_res_um, center_range_um, min_gap_px):
    """Locate central dome apex and flanking tangent-baseline contact points."""
    n = len(bm_smooth)
    center = n // 2
    cr_px = int(center_range_um / x_res_um)
    sl, sr = max(0, center - cr_px), min(n, center + cr_px)
    edge_margin = int(100 / x_res_um)

    # Linear detrending to localize central apex independent of global tilt
    x_arr = np.arange(n)
    finite = np.isfinite(bm_smooth)
    if np.sum(finite) > 20:
        trend = np.polyval(np.polyfit(x_arr[finite], bm_smooth[finite], 1), x_arr)
        bm_detrended = bm_smooth - trend
    else:
        bm_detrended = bm_smooth.copy()

    central_dt = bm_detrended[sl:sr].copy()
    if not np.any(np.isfinite(central_dt)):
        return None, "no_valid_center"
    central_dt[~np.isfinite(central_dt)] = np.inf
    apex_idx = int(sl + np.argmin(central_dt))
    apex_y = float(bm_smooth[apex_idx])
    if not np.isfinite(apex_y):
        return None, "apex_is_nan"

    # Bilateral convexity / descent check
    detrend_apex_y = bm_detrended[apex_idx]
    left_vals = bm_detrended[edge_margin:apex_idx]
    right_vals = bm_detrended[apex_idx : n - edge_margin]
    left_vals = left_vals[np.isfinite(left_vals)]
    right_vals = right_vals[np.isfinite(right_vals)]
    if len(left_vals) < min_gap_px or len(right_vals) < min_gap_px:
        return None, "too_narrow"
    if (
        np.max(left_vals) - detrend_apex_y < MIN_VALLEY_DESCENT_PX
        or np.max(right_vals) - detrend_apex_y < MIN_VALLEY_DESCENT_PX
    ):
        return None, "no_valley"

    # Discrete-angle tangent baseline search across flanking sides of the apex
    best = None
    best_h = 0.0
    for angle_deg in TANGENT_SEARCH_DEGREES:
        slope = np.tan(np.radians(angle_deg))
        crit_y0 = bm_smooth - (x_arr - center) * slope
        crit_y0[~finite] = -np.inf
        order = np.argsort(-crit_y0)

        t1 = int(order[0])
        if not np.isfinite(crit_y0[t1]) or t1 < edge_margin or t1 > n - edge_margin:
            continue
        side1 = "left" if t1 < apex_idx else "right"

        for k in range(1, min(len(order), TANGENT_CANDIDATE_LIMIT)):
            t2 = int(order[k])
            if not np.isfinite(crit_y0[t2]):
                continue
            if ("left" if t2 < apex_idx else "right") == side1:
                continue
            if abs(t2 - t1) < min_gap_px or t2 < edge_margin or t2 > n - edge_margin:
                continue
            left_t, right_t = (t1, t2) if t1 < t2 else (t2, t1)
            if not (left_t < apex_idx < right_t):
                continue

            y0 = crit_y0[t2]
            h_px = (y0 + (apex_idx - center) * slope) - apex_y
            if h_px > best_h:
                best_h = h_px
                best = (
                    left_t,
                    right_t,
                    float(y0 + (left_t - center) * slope),
                    float(y0 + (right_t - center) * slope),
                )
            break

    if best is None:
        return None, "no_baseline"

    left_idx, right_idx, left_y, right_y = best

    # Reject baselines anchored on local raw discontinuities or near scan edges
    for bidx in (left_idx, right_idx):
        local = bm_raw[max(0, bidx - BASE_SMOOTH_RADIUS_PX) : min(n, bidx + BASE_SMOOTH_RADIUS_PX + 1)]
        local = local[np.isfinite(local) & (local > 0)]
        if len(local) > 3 and np.max(np.abs(np.diff(local))) > MAX_BASE_JUMP_PX:
            return None, "jump_near_base"

    min_base_margin = max(edge_margin * 4, int(n * 0.08))
    if left_idx < min_base_margin or right_idx > n - min_base_margin:
        return None, "base_at_edge"

    return {
        "apex_idx": apex_idx,
        "apex_y": apex_y,
        "base_left_idx": left_idx,
        "base_right_idx": right_idx,
        "base_left_y": left_y,
        "base_right_y": right_y,
    }, None


# ─── Step 4: Physical-coordinate perpendicular geometry ───────────────────


def physical_perpendicular_geometry(apex_px, left_px, right_px, x_res_um, z_res_um):
    """Compute signed physical perpendicular dome height (µm) and foot point.

    Maps image points p=(x, y) to physical coordinates (s_x * x, s_z * y) and
    evaluates:
        h = [(R_x - L_x)(L_y - A_y) - (R_y - L_y)(L_x - A_x)]
            / sqrt((R_x - L_x)^2 + (R_y - L_y)^2)
    Positive values indicate an apex above the baseline in image coordinates.
    """
    spacing = np.asarray([x_res_um, z_res_um], dtype=float)
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError("Pixel sampling intervals must be finite and positive.")

    pts = np.asarray([apex_px, left_px, right_px], dtype=float)
    if pts.shape != (3, 2) or not np.all(np.isfinite(pts)):
        raise ValueError("Apex and baseline endpoints must be finite 2D points.")

    apex, left, right = pts * spacing
    direction = right - left
    length_sq = float(np.dot(direction, direction))
    if length_sq == 0:
        raise ValueError("Baseline endpoints must be distinct.")
    if direction[0] <= 0:
        raise ValueError("Baseline endpoints must be ordered left to right.")

    t = float(np.dot(apex - left, direction) / length_sq)
    foot_um = left + t * direction
    height_um = (
        direction[0] * (left[1] - apex[1]) - direction[1] * (left[0] - apex[0])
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
    """Run deterministic single-scan DSM detection and physical height measurement."""
    bm = np.array(bm_px, dtype=float)
    valid = np.isfinite(bm) & (bm > 0)

    result = {
        "height_um": 0.0,
        "base_width_um": 0.0,
        "foot_x_px": None,
        "foot_y_px": None,
        "apex_idx": None,
        "apex_y": None,
        "base_left_idx": None,
        "base_right_idx": None,
        "base_left_y": None,
        "base_right_y": None,
        "baseline_y": None,
        "positive": False,
        "gradable": True,
        "skip_reason": None,
    }

    qc_fail = check_contour_quality(bm, valid, x_res_um, center_range_um)
    if qc_fail is not None:
        result["gradable"] = False
        result["skip_reason"] = qc_fail
        return result

    bm_smooth = smooth_contour(bm, valid)
    landmarks, skip_reason = select_apex_and_baseline(
        bm, bm_smooth, x_res_um, center_range_um, min_gap_px
    )
    if landmarks is None:
        result["skip_reason"] = skip_reason
        return result

    lx, ly = landmarks["base_left_idx"], landmarks["base_left_y"]
    rx, ry = landmarks["base_right_idx"], landmarks["base_right_y"]
    if np.hypot(rx - lx, ry - ly) < 1e-6:
        return result

    physical = physical_perpendicular_geometry(
        (landmarks["apex_idx"], landmarks["apex_y"]),
        (lx, ly),
        (rx, ry),
        x_res_um,
        z_res_um,
    )
    t_apex = (landmarks["apex_idx"] - lx) / (rx - lx) if rx != lx else 0.0
    result.update(
        {
            **landmarks,
            "height_um": physical["height_um"],
            "foot_x_px": physical["foot_x_px"],
            "foot_y_px": physical["foot_y_px"],
            "baseline_y": float(ly + t_apex * (ry - ly)),
            "base_width_um": float(abs(rx - lx) * x_res_um),
            "positive": physical["height_um"] >= threshold_um,
        }
    )
    return result


# ─── Step 5: Eye-level 12-meridian aggregation ────────────────────────────


def classify_orientation(scan_results):
    """Classify meridional DSM pattern (horizontal, vertical, bidirectional, oblique)."""
    near_horizontal = {0, 1, 11}  # 0°, 15°, 165° B-scans -> vertical ridge
    near_vertical = {5, 6, 7}     # 75°, 90°, 105° B-scans -> horizontal ridge
    h_bscan_pos = any(s.get("positive") for s in scan_results if s["scan_idx"] in near_horizontal)
    v_bscan_pos = any(s.get("positive") for s in scan_results if s["scan_idx"] in near_vertical)
    if h_bscan_pos and v_bscan_pos:
        return "bidirectional"
    if v_bscan_pos:
        return "horizontal"
    if h_bscan_pos:
        return "vertical"
    return "oblique"


def _read_spacing(patient_dir, seg_dir):
    z_res, x_res = DEFAULT_Z_RES_UM, DEFAULT_X_RES_UM
    source = {"x": "default", "z": "default"}
    meta_path = patient_dir / "metadata.json"
    if not meta_path.exists():
        return x_res, z_res, source

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    p4 = meta.get("param_scan_04") if isinstance(meta, dict) else None
    if not isinstance(p4, dict):
        return x_res, z_res, source

    z_val = p4.get("z_resolution_um")
    if isinstance(z_val, (int, float)) and np.isfinite(z_val) and z_val > 0:
        z_res = float(z_val)
        source["z"] = "metadata.param_scan_04.z_resolution_um"

    x_dim = p4.get("x_dimension_mm", 0)
    if isinstance(x_dim, (int, float)) and np.isfinite(x_dim) and x_dim > 0:
        for i in range(12):
            cp = seg_dir / f"scan_{i:03d}_contours.json"
            if cp.exists():
                bm = json.loads(cp.read_text(encoding="utf-8")).get("BM")
                if isinstance(bm, list) and len(bm) > 0:
                    x_res = (float(x_dim) * 1000.0) / len(bm)
                    source["x"] = "metadata.param_scan_04.x_dimension_mm / BM columns"
                    break
    return x_res, z_res, source


def analyze_patient(patient_dir, seg_subdir="segmentation_unet", threshold_um=50.0):
    """Run deterministic DSM analysis across a 12-line radial OCT directory."""
    patient_dir = Path(patient_dir)
    seg_dir = patient_dir / seg_subdir
    x_res, z_res, spacing_source = _read_spacing(patient_dir, seg_dir)

    scan_results = []
    for i in range(12):
        cp = seg_dir / f"scan_{i:03d}_contours.json"
        if not cp.exists():
            scan_results.append({
                "scan_idx": i, "angle_deg": SCAN_ANGLES[i], "gradable": False,
                "height_um": 0.0, "base_width_um": 0.0, "positive": False,
                "skip_reason": "missing_contour",
            })
            continue
        bm = json.loads(cp.read_text(encoding="utf-8")).get("BM", [])
        if not bm:
            scan_results.append({
                "scan_idx": i, "angle_deg": SCAN_ANGLES[i], "gradable": False,
                "height_um": 0.0, "base_width_um": 0.0, "positive": False,
                "skip_reason": "empty_contour",
            })
            continue
        sr = tangent_line_dsm(bm, z_res_um=z_res, x_res_um=x_res, threshold_um=threshold_um)
        sr["scan_idx"] = i
        sr["angle_deg"] = SCAN_ANGLES[i]
        scan_results.append(sr)

    gradable = [s for s in scan_results if s.get("gradable", False)]
    positive = [s for s in gradable if s.get("positive", False)]
    heights = [s["height_um"] for s in gradable if s["height_um"] > 0]

    max_h = max(heights) if heights else 0.0
    max_idx = next((s["scan_idx"] for s in scan_results if s.get("height_um", 0.0) == max_h), None) if heights else None
    is_dsm = len(positive) > 0

    max_width, max_width_scan, width_at_max_h = 0.0, None, 0.0
    orientation, steepness = "none", 0.0
    if is_dsm:
        for s in scan_results:
            if s.get("base_width_um", 0.0) > max_width:
                max_width = s["base_width_um"]
                max_width_scan = s["scan_idx"]
        if max_idx is not None:
            width_at_max_h = scan_results[max_idx].get("base_width_um", 0.0)
        orientation = classify_orientation(scan_results)
        if width_at_max_h > 0:
            steepness = max_h / width_at_max_h

    return {
        "patient_dir": str(patient_dir),
        "params": {
            "z_res_um": z_res,
            "x_res_um": x_res,
            "threshold_um": threshold_um,
            "spacing_source": spacing_source,
            "seg_subdir": seg_subdir,
        },
        "scan_results": scan_results,
        "eye_level": {
            "is_dsm": is_dsm,
            "max_height_um": float(max_h),
            "max_scan_idx": max_idx,
            "n_positive": len(positive),
            "n_gradable": len(gradable),
            "max_base_width_um": float(max_width),
            "max_width_scan_idx": max_width_scan,
            "width_at_max_height_um": float(width_at_max_h),
            "si_width_scan_idx": max_idx,
            "dsm_orientation": orientation,
            "steepness_index": float(steepness),
        },
    }


# ─── Step 6: Interpretability overlay visualization ───────────────────────


def _draw_overlay(ax, sr, patient_dir, seg_subdir, x_res, z_res, detailed=False):
    from PIL import Image

    si = sr["scan_idx"]
    scan_path = patient_dir / "oct_scans" / f"scan_{si:03d}.png"
    cp = patient_dir / seg_subdir / f"scan_{si:03d}_contours.json"
    bm = np.array(json.loads(cp.read_text(encoding="utf-8")).get("BM", []), dtype=float) if cp.exists() else np.array([])

    img = None
    if scan_path.exists():
        img = np.array(Image.open(scan_path))
        h_px, w_px = img.shape[:2]
        if len(bm) > 0 and w_px != len(bm):
            warnings.warn(f"Scan {si:03d}: image width ({w_px}) differs from contour length ({len(bm)}).", stacklevel=2)
        ax.imshow(img, cmap="gray", extent=[0, w_px * x_res, h_px * z_res, 0], aspect="equal")
    else:
        ax.set_facecolor("#111111")
        ax.set_aspect("equal", adjustable="box")

    if len(bm) > 0:
        v = np.isfinite(bm) & (bm > 0)
        if np.any(v):
            ax.plot(np.arange(len(bm))[v] * x_res, bm[v] * z_res, color="#00d4ff",
                    lw=1.1 if detailed else 0.7, label="RPE outer border" if detailed else None)

    if sr.get("apex_idx") is not None and sr.get("baseline_y") is not None:
        ax_um, ay_um = float(sr["apex_idx"]) * x_res, float(sr["apex_y"]) * z_res
        imgw = len(bm) if len(bm) else (img.shape[1] if img is not None else 1024)
        bli, bri = sr["base_left_idx"], sr["base_right_idx"]
        bly, bry = sr["base_left_y"], sr["base_right_y"]
        slope = (bry - bly) / (bri - bli) if bri != bli else 0.0
        y0, y1 = bly - bli * slope, bly + (imgw - 1 - bli) * slope

        ax.plot([0, (imgw - 1) * x_res], [y0 * z_res, y1 * z_res], "--" if detailed else "-",
                color="#ff9800", lw=1.2 if detailed else 0.8, label="Tangent baseline" if detailed else None)
        ax.plot([bli * x_res, bri * x_res], [bly * z_res, bry * z_res], "^",
                color="#ff9800", ms=6 if detailed else 2.5, label="Baseline contacts" if detailed else None)
        if sr.get("foot_x_px") is not None:
            ax.plot([ax_um, float(sr["foot_x_px"]) * x_res], [ay_um, float(sr["foot_y_px"]) * z_res], "-",
                    color="#e53935", lw=1.6 if detailed else 1.0, zorder=9, label="Perpendicular height" if detailed else None)
        ax.plot(ax_um, ay_um, "o", color="#e53935", ms=6 if detailed else 3, zorder=10,
                label="Apex" if detailed else None)

    if img is None:
        ax.invert_yaxis()


def visualize_patient(results, patient_dir, output_dir):
    """Save 12-meridian summary report and per-scan geometric overlays."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    patient_dir, output_dir = Path(patient_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    eye, scans, params = results["eye_level"], results["scan_results"], results["params"]
    seg_subdir = params.get("seg_subdir", "segmentation_unet")
    x_res, z_res = float(params["x_res_um"]), float(params["z_res_um"])
    threshold = float(params["threshold_um"])

    # 12-meridian summary report
    fig = plt.figure(figsize=(18, 13))
    gs = fig.add_gridspec(3, 4, left=0.03, right=0.97, top=0.93, bottom=0.40, hspace=0.35, wspace=0.08)
    for i, sr in enumerate(scans):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        _draw_overlay(ax, sr, patient_dir, seg_subdir, x_res, z_res, detailed=False)
        ax.set_title(f"{sr['angle_deg']}° S{i}: {sr['height_um']:.0f} µm",
                     fontsize=8, fontweight="bold", color="#c62828" if sr["positive"] else "#222222")
        ax.set_xticks([]); ax.set_yticks([])

    ax_bar = fig.add_axes([0.08, 0.05, 0.85, 0.28])
    ax_bar.bar(range(len(scans)), [s["height_um"] for s in scans],
               color=["#e53935" if s["positive"] else "steelblue" for s in scans])
    ax_bar.axhline(threshold, color="#c62828", ls="--", lw=1.5, label=f"Threshold ({threshold:g} µm)")
    ax_bar.set_xticks(range(len(scans)))
    ax_bar.set_xticklabels([f"{s['angle_deg']}°\nS{s['scan_idx']}" for s in scans], fontsize=7)
    ax_bar.set_ylabel("Dome Height (µm)")
    ax_bar.set_xlabel("Radial Meridian")
    ax_bar.legend(fontsize=8, loc="upper right")

    status = "DSM POSITIVE" if eye["is_dsm"] else "NEGATIVE"
    fig.suptitle(
        f"Automated DSM Measurement: {status}\n"
        f"Max Height: {eye['max_height_um']:.1f} µm (Scan {eye['max_scan_idx']}) | "
        f"Positive Meridians: {eye['n_positive']}/{eye['n_gradable']}",
        fontsize=13, fontweight="bold", color="#c62828" if eye["is_dsm"] else "#2e7d32", y=0.99,
    )
    fig.savefig(output_dir / "summary_report.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Per-scan detailed overlays
    for sr in scans:
        fig, ax = plt.subplots(figsize=(12, 6))
        _draw_overlay(ax, sr, patient_dir, seg_subdir, x_res, z_res, detailed=True)
        ax.set_title(
            f"Scan {sr['scan_idx']} ({sr['angle_deg']}°) | {'POSITIVE' if sr['positive'] else 'NEGATIVE'} | "
            f"Height: {sr['height_um']:.1f} µm",
            fontsize=13, fontweight="bold", color="#c62828" if sr["positive"] else "#2e7d32",
        )
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower right", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        fig.savefig(output_dir / f"scan_{sr['scan_idx']:03d}_analysis.png", dpi=100, bbox_inches="tight")
        plt.close(fig)


# ─── CLI ──────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Deterministic single-eye DSM detection and measurement")
    parser.add_argument("--input", "-i", required=True, help="Eye directory path")
    parser.add_argument("--seg-subdir", default="segmentation_unet", help="Contour JSON subdirectory")
    parser.add_argument("--threshold", type=float, default=50.0, help="Height threshold in µm (default: 50.0)")
    parser.add_argument("--save-vis", action="store_true", help="Save interpretable overlay PNGs")
    parser.add_argument("--output-dir", default=None, help="Output directory (default: {input}/dsm_analysis)")
    args = parser.parse_args()

    patient_dir = Path(args.input)
    results = analyze_patient(patient_dir, args.seg_subdir, args.threshold)
    eye = results["eye_level"]

    out = Path(args.output_dir) if args.output_dir else patient_dir / "dsm_analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dsm_results.json").write_text(json.dumps(_to_serializable(results), indent=2), encoding="utf-8")

    if args.save_vis:
        visualize_patient(results, patient_dir, out)

    print(f"Eye: {patient_dir.name} | Status: {'DSM POSITIVE' if eye['is_dsm'] else 'NEGATIVE'} | "
          f"Max Height: {eye['max_height_um']:.1f} µm ({eye['n_positive']}/{eye['n_gradable']} meridians)")
    return results


if __name__ == "__main__":
    main()
