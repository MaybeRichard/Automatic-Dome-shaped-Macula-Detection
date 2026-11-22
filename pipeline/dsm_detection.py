# DSM检测 V6 — 切线法与物理坐标中的正交高度
# 保留 V5 的确定性选点与质量控制规则，使用横向和轴向采样间距计算物理高度。
# 眼级 DSM 规则为：任一可分析经线的高度达到 50 µm 即判定阳性。
# SI 定义为最大高度所在经线的高度除以同一经线的 projected base width。

import argparse
import json
import os
import numpy as np
from pathlib import Path
from scipy.signal import savgol_filter
from typing import Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCAN_ANGLES = {i: i * 15 for i in range(12)}


# ─── 核心算法 ────────────────────────────────────────────────────────────

def physical_perpendicular_geometry(apex_px, left_px, right_px,
                                    x_res_um, z_res_um):
    """Return signed physical height and orthogonal projection foot."""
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
        'height_um': float(height_um),
        'foot_x_px': float(foot_px[0]),
        'foot_y_px': float(foot_px[1]),
    }

def find_crossings(curve, y_level):
    """找曲线与水平线 y=y_level 的所有交点位置（亚像素精度）"""
    crossings = []
    for i in range(len(curve) - 1):
        if not (np.isfinite(curve[i]) and np.isfinite(curve[i + 1])):
            continue
        if (curve[i] - y_level) * (curve[i + 1] - y_level) <= 0:
            dy = curve[i + 1] - curve[i]
            if abs(dy) < 1e-10:
                crossings.append(i + 0.5)
            else:
                t = (y_level - curve[i]) / dy
                crossings.append(i + t)
    return crossings


def tangent_line_dsm(bm_px, z_res_um=2.609, x_res_um=8.789,
                     center_range_um=750, min_gap_px=20, threshold_um=50.0):
    """
    V6 single-scan DSM analysis with physical-coordinate perpendicular height.
    """
    n = len(bm_px)
    bm = np.array(bm_px, dtype=float)
    valid = np.isfinite(bm) & (bm > 0)

    result = {
        'height_um': 0, 'height_px': 0, 'height_um_v5': 0,
        'foot_x_px': None, 'foot_y_px': None,
        'apex_idx': None, 'apex_y': None,
        'base_left_idx': None, 'base_right_idx': None,
        'base_left_y': None, 'base_right_y': None,
        'baseline_y': None,
        'max_within_dome_jump_px': None,
        'fails_within_dome_jump20': False,
        'positive': False, 'gradable': True,
        'skip_reason': None,
    }

    n_valid = np.sum(valid)
    if n_valid < n * 0.3:
        result['gradable'] = False
        result['skip_reason'] = 'low_coverage'
        return result

    # Check for large gaps in the central region
    gap_threshold_px = int(50 / x_res_um)
    max_gap = 0
    in_gap = False
    center = n // 2
    cr_px = int(center_range_um / x_res_um)
    for i in range(max(0, center - cr_px * 2), min(n, center + cr_px * 2)):
        if not valid[i]:
            if not in_gap:
                gap_start = i; in_gap = True
        else:
            if in_gap:
                gap_len = i - gap_start
                max_gap = max(max_gap, gap_len)
                in_gap = False

    if max_gap > gap_threshold_px * 3:
        result['gradable'] = False
        result['skip_reason'] = 'large_gap'
        return result

    # === 分割质量检查（仅用jump指标，不用std） ===
    bm_valid_vals = bm[valid]
    valid_positions = np.where(valid)[0]

    if n_valid < n * 0.6:
        result['gradable'] = False
        result['skip_reason'] = 'low_bm_coverage'
        return result

    # [V5] 去掉 high_variance (std>70) — 该指标错误过滤高度近视的自然弯曲

    if len(bm_valid_vals) > 10:
        all_diffs = np.abs(np.diff(bm_valid_vals))
        pos_diffs = np.diff(valid_positions)

        nearby_mask = pos_diffs <= 10
        nearby_diffs = all_diffs[nearby_mask] if np.any(nearby_mask) else all_diffs

        if len(nearby_diffs) > 0:
            max_jump = np.max(nearby_diffs)
            n_large = np.sum(nearby_diffs > 30)

            if max_jump > 100:
                result['gradable'] = False
                result['skip_reason'] = 'large_jump'
                return result

            if n_large > 3:
                result['gradable'] = False
                result['skip_reason'] = 'noisy_segmentation'
                return result

        if np.max(all_diffs) > 150:
            result['gradable'] = False
            result['skip_reason'] = 'extreme_discontinuity'
            return result

        # Spike detection
        spike_threshold = 40
        spike_window = 30
        for i in range(len(all_diffs)):
            if all_diffs[i] < spike_threshold:
                continue
            sign_i = 1 if bm_valid_vals[i+1] > bm_valid_vals[i] else -1
            for j in range(i+1, min(i + spike_window, len(all_diffs))):
                if all_diffs[j] < spike_threshold:
                    continue
                sign_j = 1 if bm_valid_vals[j+1] > bm_valid_vals[j] else -1
                if sign_i != sign_j:
                    result['gradable'] = False
                    result['skip_reason'] = 'segmentation_spike'
                    return result

    # === Smooth ===
    bm_smooth = bm.copy()
    bm_smooth[~valid] = np.nan
    valid_idx = np.where(valid)[0]
    if len(valid_idx) > 30:
        bm_temp = np.interp(np.arange(n), valid_idx, bm[valid_idx])
        win = min(25, n // 2 * 2 - 1)
        bm_temp = savgol_filter(bm_temp, max(5, win), 3) if win >= 5 else bm_temp
        bm_smooth = bm_temp.copy()
        bm_smooth[~valid] = np.nan

    # Central search region
    sl, sr = max(0, center - cr_px), min(n, center + cr_px)
    edge_margin = int(100 / x_res_um)

    # === [V5] 先detrend，再在detrended曲线上找apex ===
    # V4的bug：在原始倾斜曲线上找apex → apex被推到搜索区域边缘 → 一侧descent≈0
    valid_for_trend = np.isfinite(bm_smooth)
    x_arr = np.arange(n)
    if np.sum(valid_for_trend) > 20:
        trend_coeffs = np.polyfit(x_arr[valid_for_trend], bm_smooth[valid_for_trend], 1)
        trend_line = np.polyval(trend_coeffs, x_arr)
        bm_detrended = bm_smooth - trend_line
    else:
        bm_detrended = bm_smooth.copy()
        trend_line = np.zeros(n)

    # 在detrended曲线的中心区域找apex（dome的真正顶点）
    central_dt = bm_detrended[sl:sr].copy()
    central_dt_valid = np.isfinite(central_dt)
    if not np.any(central_dt_valid):
        result['skip_reason'] = 'no_valid_center'
        return result
    central_dt[~central_dt_valid] = np.inf
    apex_local = np.argmin(central_dt)
    apex_idx = sl + apex_local  # dome中心位置（基于detrended）
    apex_y = bm_smooth[apex_idx]  # 原始曲线上的实际y坐标
    if not np.isfinite(apex_y):
        result['skip_reason'] = 'apex_is_nan'
        return result

    # Valley check（在detrended曲线上，用detrended apex）
    detrend_apex_y = bm_detrended[apex_idx]

    left_region = bm_detrended[edge_margin:apex_idx]
    right_region = bm_detrended[apex_idx:n - edge_margin]

    left_valid_r = left_region[np.isfinite(left_region)]
    right_valid_r = right_region[np.isfinite(right_region)]

    if len(left_valid_r) < min_gap_px or len(right_valid_r) < min_gap_px:
        result['skip_reason'] = 'too_narrow'
        return result

    left_descent = np.max(left_valid_r) - detrend_apex_y
    right_descent = np.max(right_valid_r) - detrend_apex_y

    min_descent_px = 3
    if left_descent < min_descent_px or right_descent < min_descent_px:
        result['skip_reason'] = 'no_valley'
        return result

    # === Tangent line search ===
    # 在原始曲线上搜索，用detrended apex作为左右分界参考
    best_height = 0
    best_left = None
    best_right = None
    best_left_y = None
    best_right_y = None

    angles = np.arange(-20, 21, 1)

    for angle_deg in angles:
        slope = np.tan(np.radians(angle_deg))
        x_arr = np.arange(n)
        critical_y0 = bm_smooth - (x_arr - center) * slope
        critical_y0[~np.isfinite(bm_smooth)] = -np.inf

        sorted_idx = np.argsort(-critical_y0)
        touch1 = sorted_idx[0]
        if not np.isfinite(critical_y0[touch1]):
            continue
        touch1_side = 'left' if touch1 < apex_idx else 'right'

        if touch1 < edge_margin or touch1 > n - edge_margin:
            continue

        for k in range(1, min(len(sorted_idx), 200)):
            touch2 = sorted_idx[k]
            if not np.isfinite(critical_y0[touch2]):
                continue
            touch2_side = 'left' if touch2 < apex_idx else 'right'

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
        result['skip_reason'] = 'no_baseline'
        return result

    # === [V5 Fix1] Base点附近平滑度检查（用原始BM，不是smoothed） ===
    # 分割跳变恰好在base点附近时，跳变被当作valley低点 → 假阳性（如001）
    # 注意：smoothing会把大跳变压平，所以必须在原始数据上检查
    base_check_radius = 20
    jump_at_base_threshold = 25
    for bidx in [best_left, best_right]:
        local_start = max(0, bidx - base_check_radius)
        local_end = min(n, bidx + base_check_radius + 1)
        local_raw = bm[local_start:local_end]
        local_valid = local_raw[np.isfinite(local_raw) & (local_raw > 0)]
        if len(local_valid) > 3:
            local_jumps = np.abs(np.diff(local_valid))
            if np.max(local_jumps) > jump_at_base_threshold:
                result['skip_reason'] = 'jump_near_base'
                return result

    # === [V5 Fix3] Base点边距检查 ===
    # 如果base点在图像最边缘，说明该侧没有真正的valley（如084）
    # 这种情况下base只是曲线自然终止的边缘，不是dome的底部转折点
    min_base_margin = max(edge_margin * 4, int(n * 0.08))  # ~8%图像宽度
    if best_left < min_base_margin or best_right > n - min_base_margin:
        result['skip_reason'] = 'base_at_edge'
        return result

    # Keep the V5 pixel-space distance for comparison, then calibrate both axes.
    lx, ly = best_left, best_left_y
    rx, ry = best_right, best_right_y
    dx, dy = rx - lx, ry - ly
    ll = np.sqrt(dx**2 + dy**2)
    if ll < 1e-6:
        return result

    h_px = abs(dx * (ly - apex_y) - dy * (lx - apex_idx)) / ll
    t = ((apex_idx - lx) * dx + (apex_y - ly) * dy) / (ll**2)
    foot_y = ly + t * dy
    sign = 1.0 if apex_y < foot_y else -1.0
    h_px = h_px * sign
    height_um_v5 = h_px * z_res_um
    physical = physical_perpendicular_geometry(
        (apex_idx, apex_y), (lx, ly), (rx, ry), x_res_um, z_res_um,
    )
    height_um = physical['height_um']

    t_apex = (apex_idx - lx) / (rx - lx) if (rx - lx) != 0 else 0
    baseline_y_at_apex = ly + t_apex * (ry - ly)

    # === Projected base width and cross-section area ===
    # 基底宽度：水平投影跨度（2D projected），非沿baseline的斜边距离
    # 这与临床医生用水平卡尺测量的宽度一致，也用于后续2D footprint面积计算
    projected_width_px = abs(int(best_right) - int(best_left))
    projected_width_um = projected_width_px * x_res_um

    within_dome = bm[best_left:best_right + 1]
    within_valid = np.isfinite(within_dome) & (within_dome > 0)
    adjacent_valid = within_valid[:-1] & within_valid[1:]
    within_jumps = np.abs(np.diff(within_dome))[adjacent_valid]
    max_within_dome_jump = (
        float(np.max(within_jumps)) if len(within_jumps) else 0.0
    )

    # 横截面积：BM曲线与baseline之间的面积（仅dome凸出部分）
    baseline_slope = (ry - ly) / (rx - lx) if (rx - lx) != 0 else 0
    area_px2 = 0
    for xi in range(int(np.ceil(lx)), int(np.floor(rx)) + 1):
        if 0 <= xi < n and np.isfinite(bm_smooth[xi]):
            baseline_at_xi = ly + baseline_slope * (xi - lx)
            h_at_xi = baseline_at_xi - bm_smooth[xi]
            if h_at_xi > 0:
                area_px2 += h_at_xi
    area_um2 = area_px2 * x_res_um * z_res_um

    result.update({
        'height_um': float(height_um),
        'height_px': float(h_px),
        'height_um_v5': float(height_um_v5),
        'foot_x_px': physical['foot_x_px'],
        'foot_y_px': physical['foot_y_px'],
        'apex_idx': int(apex_idx),
        'apex_y': float(apex_y),
        'base_left_idx': int(best_left),
        'base_right_idx': int(best_right),
        'base_left_y': float(best_left_y),
        'base_right_y': float(best_right_y),
        'baseline_y': float(baseline_y_at_apex),
        'max_within_dome_jump_px': max_within_dome_jump,
        'fails_within_dome_jump20': max_within_dome_jump > 20,
        'base_width_um': float(projected_width_um),
        'cross_section_area_um2': float(area_um2),
        'positive': height_um >= threshold_um,
    })
    return result


# ─── 患者级分析 ───────────────────────────────────────────────────────────

def analyze_patient(patient_dir, seg_subdir='segmentation_unet', threshold_um=50.0):
    """对一个患者的12条scan运行切线法DSM检测"""
    patient_dir = Path(patient_dir)
    seg_dir = patient_dir / seg_subdir

    # 读取metadata
    z_res, x_res = 2.609, 8.789
    spacing_source = {'x': 'default', 'z': 'default'}
    meta_path = patient_dir / 'metadata.json'
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        if 'param_scan_04' in meta:
            p2 = meta['param_scan_04']
            z_res = p2.get('z_resolution_um', z_res) or z_res
            if p2.get('z_resolution_um'):
                spacing_source['z'] = 'metadata.param_scan_04.z_resolution_um'
            x_dim = p2.get('x_dimension_mm', 0)
            if x_dim and x_dim > 0:
                for i in range(12):
                    cp = seg_dir / f'scan_{i:03d}_contours.json'
                    if cp.exists():
                        with open(cp) as f2:
                            d = json.load(f2)
                        if 'BM' in d:
                            x_res = (x_dim * 1000.0) / len(d['BM'])
                            spacing_source['x'] = (
                                'metadata.param_scan_04.x_dimension_mm / BM columns'
                            )
                            break

    scan_results = []
    for i in range(12):
        cp = seg_dir / f'scan_{i:03d}_contours.json'
        if not cp.exists():
            scan_results.append({'scan_idx': i, 'gradable': False, 'height_um': 0, 'positive': False})
            continue
        with open(cp) as f:
            contours = json.load(f)
        bm = contours.get('BM', [])
        if not bm:
            scan_results.append({'scan_idx': i, 'gradable': False, 'height_um': 0, 'positive': False})
            continue

        sr = tangent_line_dsm(bm, z_res_um=z_res, x_res_um=x_res, threshold_um=threshold_um)
        sr['scan_idx'] = i
        sr['angle_deg'] = SCAN_ANGLES.get(i, i * 15)
        scan_results.append(sr)

    # 眼级汇总
    gradable = [s for s in scan_results if s.get('gradable', False)]
    positive = [s for s in gradable if s.get('positive', False)]
    positive_qc20 = [
        s for s in positive
        if not s.get('fails_within_dome_jump20', False)
    ]
    heights = [s['height_um'] for s in gradable if s['height_um'] > 0]

    max_h = max(heights) if heights else 0
    max_idx = None
    if heights:
        for s in scan_results:
            if s.get('height_um', 0) == max_h:
                max_idx = s['scan_idx']
                break

    # Any gradable meridian reaching the 50-µm threshold makes the eye DSM-positive.
    is_dsm = len(positive) > 0

    # === 眼级形态学特征（仅DSM阳性时计算） ===
    max_width = 0
    max_width_scan = None
    width_at_max_height = 0
    dsm_orientation = 'none'
    steepness_index = 0
    footprint_area_um2 = 0

    if is_dsm:
        # --- Max projected base width ---
        for s in scan_results:
            w = s.get('base_width_um', 0)
            if w > max_width:
                max_width = w
                max_width_scan = s['scan_idx']

        if max_idx is not None:
            max_height_scan = next(
                (s for s in scan_results if s.get('scan_idx') == max_idx),
                None,
            )
            if max_height_scan is not None:
                width_at_max_height = max_height_scan.get('base_width_um', 0)

        # --- DSM Orientation Classification (Caillaux 2013) ---
        # 0°/15°/165° are near-horizontal B-scans; 75°/90°/105° are
        # near-vertical B-scans. A dome on a vertical B-scan has a
        # horizontal ridge and is therefore classified as horizontal DSM.
        horizontal_bscans = [0, 1, 11]
        vertical_bscans = [5, 6, 7]
        h_bscan_pos = any(
            s.get('positive')
            for s in scan_results
            if s['scan_idx'] in horizontal_bscans
        )
        v_bscan_pos = any(
            s.get('positive')
            for s in scan_results
            if s['scan_idx'] in vertical_bscans
        )
        if h_bscan_pos and v_bscan_pos:
            dsm_orientation = 'bidirectional'
        elif v_bscan_pos:
            dsm_orientation = 'horizontal'
        elif h_bscan_pos:
            dsm_orientation = 'vertical'
        else:
            # 仅在其余斜向 meridian 检出 → 山脊沿对角线
            dsm_orientation = 'oblique'

        # --- Steepness Index ---
        if width_at_max_height > 0:
            steepness_index = max_h / width_at_max_height

        # --- 2D Projected Footprint Area (24-point polar method) ---
        # 每条scan提供2个极坐标点：左侧base和右侧base到fovea中心的水平距离
        # 12条scan × 2 = 24个方向（0°,15°,...,345°），用Shoelace公式计算封闭面积
        polar_points = []  # (angle_rad, radius_um)
        for s in scan_results:
            angle_deg = s.get('angle_deg', s['scan_idx'] * 15)
            bl = s.get('base_left_idx')
            br = s.get('base_right_idx')
            if bl is None or br is None or s.get('height_um', 0) <= 0:
                # 无dome形态的scan：dome边界经过中心（radius=0）
                polar_points.append((np.radians(angle_deg), 0))
                polar_points.append((np.radians(angle_deg + 180), 0))
                continue

            # 图像中心（fovea近似位置）
            # 读取该scan的图像宽度
            n_cols = 1024  # 默认值
            cp_check = seg_dir / f'scan_{s["scan_idx"]:03d}_contours.json'
            if cp_check.exists():
                with open(cp_check) as f_c:
                    bm_len = len(json.load(f_c).get('BM', []))
                if bm_len > 0:
                    n_cols = bm_len
            center_x = n_cols / 2

            # 右侧方向 = angle_deg，半径 = base_right到中心的距离
            r_right = abs(br - center_x) * x_res
            # 左侧方向 = angle_deg + 180°，半径 = base_left到中心的距离
            r_left = abs(bl - center_x) * x_res

            polar_points.append((np.radians(angle_deg), r_right))
            polar_points.append((np.radians(angle_deg + 180), r_left))

        # 按角度排序，转笛卡尔坐标，Shoelace公式
        if len(polar_points) >= 6:
            polar_points.sort(key=lambda p: p[0])
            xs_fp = [r * np.cos(a) for a, r in polar_points]
            ys_fp = [r * np.sin(a) for a, r in polar_points]
            # Shoelace formula
            n_pts = len(xs_fp)
            area = 0
            for i in range(n_pts):
                j = (i + 1) % n_pts
                area += xs_fp[i] * ys_fp[j]
                area -= xs_fp[j] * ys_fp[i]
            footprint_area_um2 = abs(area) / 2

    eye = {
        'is_dsm': is_dsm,
        'max_height_um': max_h,
        'max_scan_idx': max_idx,
        'n_positive': len(positive),
        'is_dsm_qc20': len(positive_qc20) > 0,
        'n_positive_qc20': len(positive_qc20),
        'max_height_um_qc20': max(
            [s['height_um'] for s in positive_qc20], default=0,
        ),
        'n_gradable': len(gradable),
        'max_base_width_um': float(max_width),
        'max_width_scan_idx': max_width_scan,
        'width_at_max_height_um': float(width_at_max_height),
        'si_width_scan_idx': max_idx,
        'dsm_orientation': dsm_orientation,
        'steepness_index': float(steepness_index),
        'footprint_area_um2': float(footprint_area_um2),
    }

    return {
        'algorithm_version': 'V6',
        'patient_dir': str(patient_dir),
        'params': {
            'z_res_um': z_res,
            'x_res_um': x_res,
            'threshold_um': threshold_um,
            'spacing_source': spacing_source,
            'seg_subdir': seg_subdir,
            'height_definition': 'physical perpendicular distance to tangent baseline',
            'si_definition': 'maximum height divided by projected width on the maximum-height meridian',
            'eye_level_rule': 'any gradable meridian reaching threshold',
        },
        'scan_results': scan_results,
        'eye_level': eye,
    }


# ─── 可视化 ───────────────────────────────────────────────────────────────

def visualize_patient(results, patient_dir, output_dir):
    """生成summary_report和per-scan可视化"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image

    patient_dir = Path(patient_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    eye = results['eye_level']
    scans = results['scan_results']
    seg_subdir = 'segmentation_unet'
    x_res = float(results.get('params', {}).get('x_res_um', 8.789))
    z_res = float(results.get('params', {}).get('z_res_um', 2.609))

    def _physical_point(x_px, y_px):
        return float(x_px) * x_res, float(y_px) * z_res

    def _show_scan(ax, img):
        height_px, width_px = img.shape[:2]
        ax.imshow(
            img,
            cmap='gray',
            extent=[0, width_px * x_res, height_px * z_res, 0],
            aspect='equal',
        )

    # === Summary report ===
    fig = plt.figure(figsize=(18, 13))

    gs_top = fig.add_gridspec(3, 4, left=0.03, right=0.97, top=0.95, bottom=0.40,
                               hspace=0.35, wspace=0.08)
    for i, sr in enumerate(scans):
        ax = fig.add_subplot(gs_top[i // 4, i % 4])
        scan_path = patient_dir / 'oct_scans' / f'scan_{sr["scan_idx"]:03d}.png'
        if scan_path.exists():
            img = np.array(Image.open(scan_path))
            _show_scan(ax, img)

            cp = patient_dir / seg_subdir / f'scan_{sr["scan_idx"]:03d}_contours.json'
            bm = np.array([], dtype=float)
            if cp.exists():
                with open(cp) as f:
                    contours = json.load(f)
                bm = np.array(contours.get('BM', []))
                v = bm > 0
                ax.plot(np.arange(len(bm))[v] * x_res, bm[v] * z_res,
                        'w-', lw=0.6, alpha=0.6)

            if sr.get('apex_idx') is not None and sr.get('apex_y') is not None and sr.get('baseline_y') is not None:
                apex_x_um, apex_y_um = _physical_point(sr['apex_idx'], sr['apex_y'])
                ax.plot(apex_x_um, apex_y_um, 'ro', ms=3, zorder=10)
                _bli = sr.get('base_left_idx', 0)
                _bri = sr.get('base_right_idx', (len(bm) if len(bm) else 1024) - 1)
                _bly = sr.get('base_left_y', sr['baseline_y'])
                _bry = sr.get('base_right_y', sr['baseline_y'])
                imgw = len(bm) if len(bm) else (img.shape[1] if scan_path.exists() else 1024)
                _dx = _bri - _bli
                _dy = _bry - _bly
                if _dx != 0:
                    slope = _dy / _dx
                    y_at_0 = _bly + (0 - _bli) * slope
                    y_at_end = _bly + (imgw - 1 - _bli) * slope
                else:
                    y_at_0 = _bly; y_at_end = _bry
                ax.plot([0, (imgw - 1) * x_res], [y_at_0 * z_res, y_at_end * z_res],
                        'c-', lw=0.8, alpha=0.5)
                foot_x = sr.get('foot_x_px')
                foot_y = sr.get('foot_y_px')
                if foot_x is not None and foot_y is not None:
                    foot_x_um, foot_y_um = _physical_point(foot_x, foot_y)
                    ax.plot([apex_x_um, foot_x_um], [apex_y_um, foot_y_um], 'r-', lw=1)
                ax.plot(*_physical_point(_bli, _bly), 'c^', ms=2)
                ax.plot(*_physical_point(_bri, _bry), 'c^', ms=2)

        h = sr.get('height_um', 0)
        color = 'red' if sr.get('positive') else ('orange' if h >= 40 else 'white')
        ax.set_title(f'{sr.get("angle_deg", i*15)}° S{i}: {h:.0f}um',
                    fontsize=8, color=color, fontweight='bold')
        ax.axis('off')

    # Bottom: bar chart
    ax_bar = fig.add_axes([0.08, 0.05, 0.85, 0.28])
    heights = [s.get('height_um', 0) for s in scans]
    colors = ['red' if s.get('positive') else ('orange' if s.get('height_um', 0) >= 40 else 'steelblue')
              for s in scans]
    labels = [f"{s.get('angle_deg', i*15)}°\nS{i}" for i, s in enumerate(scans)]
    ax_bar.bar(range(12), heights, color=colors)
    ax_bar.set_xticks(range(12))
    ax_bar.set_xticklabels(labels, fontsize=7)
    ax_bar.set_ylabel('DSM Height (um)', fontsize=10)
    ax_bar.set_xlabel('Scan Index (Angle)', fontsize=10)
    threshold = results['params']['threshold_um']
    ax_bar.axhline(threshold, color='red', ls='--', lw=1.5, label=f'Threshold ({threshold}um)')
    ax_bar.axhline(40, color='orange', ls='--', lw=1, alpha=0.7, label='Borderline (40um)')
    ax_bar.legend(fontsize=8, loc='upper right')

    status = 'DSM POSITIVE' if eye['is_dsm'] else 'NEGATIVE'
    status_color = 'red' if eye['is_dsm'] else 'green'
    fig.suptitle(
        f'DSM Detection V6 (Tangent Method): {status}\n'
        f'Max Height: {eye["max_height_um"]:.1f}um (Scan {eye["max_scan_idx"]}) | '
        f'Positive Scans: {eye["n_positive"]}/{eye["n_gradable"]}',
        fontsize=13, fontweight='bold', color=status_color, y=0.99)

    fig.savefig(output_dir / 'summary_report.png', dpi=120, bbox_inches='tight')
    plt.close()

    # === Per-scan detailed visualization ===
    for sr in scans:
        si = sr['scan_idx']
        fig, ax = plt.subplots(figsize=(12, 6))
        scan_path = patient_dir / 'oct_scans' / f'scan_{si:03d}.png'
        if scan_path.exists():
            img = np.array(Image.open(scan_path))
            _show_scan(ax, img)

        cp = patient_dir / seg_subdir / f'scan_{si:03d}_contours.json'
        bm = np.array([], dtype=float)
        if cp.exists():
            with open(cp) as f:
                contours = json.load(f)
            bm = np.array(contours.get('BM', []))
            v = bm > 0
            ax.plot(np.arange(len(bm))[v] * x_res, bm[v] * z_res,
                    'w-', lw=1.0, label='RPE outer border')

        if sr.get('apex_idx') is not None and sr.get('apex_y') is not None and sr.get('baseline_y') is not None:
            apex_x_um, apex_y_um = _physical_point(sr['apex_idx'], sr['apex_y'])
            ax.plot(apex_x_um, apex_y_um, 'ro', ms=6, zorder=10, label='Apex')
            _bli = sr.get('base_left_idx', 0)
            _bri = sr.get('base_right_idx', (len(bm) if len(bm) else 1024) - 1)
            _bly = sr.get('base_left_y', sr['baseline_y'])
            _bry = sr.get('base_right_y', sr['baseline_y'])
            imgw = len(bm) if len(bm) else (img.shape[1] if scan_path.exists() else 1024)
            _dx = _bri - _bli
            _dy = _bry - _bly
            if _dx != 0:
                slope = _dy / _dx
                y_at_0 = _bly + (0 - _bli) * slope
                y_at_end = _bly + (imgw - 1 - _bli) * slope
            else:
                y_at_0 = _bly; y_at_end = _bry
            ax.plot([0, (imgw - 1) * x_res], [y_at_0 * z_res, y_at_end * z_res],
                    'c--', lw=1.2, label='Baseline')
            foot_x = sr.get('foot_x_px')
            foot_y = sr.get('foot_y_px')
            if foot_x is not None and foot_y is not None:
                foot_x_um, foot_y_um = _physical_point(foot_x, foot_y)
                ax.plot([apex_x_um, foot_x_um], [apex_y_um, foot_y_um],
                        'r-', lw=1.5, zorder=9, label='Height')
            ax.plot(*_physical_point(_bli, _bly), 'c^', ms=6, label='Base')
            ax.plot(*_physical_point(_bri, _bry), 'c^', ms=6)

        h = sr.get('height_um', 0)
        status = 'POSITIVE' if sr.get('positive') else 'NEGATIVE'
        ax.set_title(f'Scan {si} ({si*15}deg) | {status} | Height: {h:.1f} um',
                    fontsize=13, fontweight='bold',
                    color='red' if sr.get('positive') else 'green')
        ax.legend(loc='lower right', fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])

        fig.savefig(output_dir / f'scan_{si:03d}_analysis.png', dpi=100, bbox_inches='tight')
        plt.close()

    # Save JSON
    def to_serializable(obj):
        if isinstance(obj, dict):
            return {k: to_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [to_serializable(v) for v in obj]
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, np.bool_): return bool(obj)
        return obj
    with open(output_dir / 'dsm_results_v6.json', 'w') as f:
        json.dump(to_serializable(results), f, indent=2)


# ─── CLI ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='DSM Detection V6 (Tangent Line Method)')
    parser.add_argument('--input', '-i', required=True, help='Patient directory')
    parser.add_argument('--seg-subdir', type=str, default='segmentation_unet')
    parser.add_argument('--threshold', type=float, default=50.0)
    parser.add_argument('--save-vis', action='store_true')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory (default: {input}/dsm_analysis_v6)')
    args = parser.parse_args()

    patient_dir = Path(args.input)
    results = analyze_patient(str(patient_dir), args.seg_subdir, args.threshold)
    eye = results['eye_level']

    out = Path(args.output_dir) if args.output_dir else patient_dir / 'dsm_analysis_v6'
    out.mkdir(parents=True, exist_ok=True)

    def to_ser(obj):
        if isinstance(obj, dict): return {k: to_ser(v) for k, v in obj.items()}
        if isinstance(obj, list): return [to_ser(v) for v in obj]
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, np.bool_): return bool(obj)
        return obj
    with open(out / 'dsm_results_v6.json', 'w') as f:
        json.dump(to_ser(results), f, indent=2)

    if args.save_vis:
        visualize_patient(results, patient_dir, out)

    print(f"\n{'='*60}")
    print(f"DSM Detection V6 (Tangent Method)")
    print(f"{'='*60}")
    print(f"Patient: {patient_dir.name}")
    print(f"Status: {'DSM POSITIVE' if eye['is_dsm'] else 'NEGATIVE'}")
    print(f"Max Height: {eye['max_height_um']:.1f}um (Scan {eye['max_scan_idx']})")
    print(f"Positive: {eye['n_positive']}/{eye['n_gradable']}")
    print(f"{'='*60}")
    for sr in results['scan_results']:
        h = sr.get('height_um', 0)
        flag = '[DSM]' if sr.get('positive') else ''
        skip = f'  ({sr["skip_reason"]})' if sr.get('skip_reason') else ''
        print(f"  Scan {sr['scan_idx']:2d} ({sr.get('angle_deg',0):3d}deg): {h:7.1f}um {flag}{skip}")

    return results


if __name__ == '__main__':
    main()


'''
# Single patient
python pipeline/dsm_detection.py --input data/extracted/matched_file_new/XXX --save-vis

# With custom threshold
python pipeline/dsm_detection.py --input data/extracted/matched_file_new/XXX --threshold 30 --save-vis
'''
