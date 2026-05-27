"""
精简版FDA文件数据提取脚本 - 仅提取核心有用数据
包含：OCT切片、彩色眼底图、扫描定位图、分割数据、元数据、Fundus条带
输出文件夹名包含关键元数据信息，便于数据管理
"""
import numpy as np
import matplotlib.pyplot as plt
import math
import os
import json
import cv2
from pathlib import Path
from oct_converter.readers import FDA
from PIL import Image
import argparse

# === 解析命令行参数 ===
parser = argparse.ArgumentParser(description='FDA文件核心数据提取工具')
parser.add_argument('--input', type=str, default='./0.fda', help='输入FDA文件路径')
parser.add_argument('--extract_strips', action='store_true', help='提取fundus条带（与OCT B-scan对应）')
parser.add_argument('--strip_width', type=int, default=50, help='Fundus条带宽度（像素），默认50')
parser.add_argument('--create_comparisons', action='store_true', help='创建fundus条带与OCT的对比图')

args = parser.parse_args()
filepath = args.input

print("="*70)
print(" FDA文件核心数据提取工具")
print("="*70)
print(f"输入文件: {filepath}")

# === 初始化读取器并提取元数据 ===
fda = FDA(filepath)
metadata = fda.read_all_metadata()

# === 从元数据中提取关键信息构造文件夹名 ===
def create_output_dirname(fda_filepath, metadata):
    """
    根据FDA文件名和关键元数据创建输出文件夹名
    格式: {filename}_{eye}_{date}_{scanmode}
    例如: 0_OD_20180804_Radial
    """
    # 1. FDA文件名（去掉.fda扩展名）
    filename = Path(fda_filepath).stem

    # 2. 眼别
    eye_code = metadata.get('capture_info_02', {}).get('eye', -1)
    eye_map = {0: 'OD', 1: 'OS'}  # OD=右眼, OS=左眼
    eye = eye_map.get(eye_code, f'EYE{eye_code}')

    # 3. 扫描日期 (YYYYMMDD格式)
    cap_date = metadata.get('capture_info_02', {}).get('cap_date', [])
    if len(cap_date) >= 3:
        date = f"{cap_date[0]:04d}{cap_date[1]:02d}{cap_date[2]:02d}"
    else:
        date = "NODATE"

    # 4. 扫描模式
    scan_mode_code = metadata.get('capture_info_02', {}).get('scan_mode', -1)
    scan_mode_map = {
        0: 'Line',
        1: 'Cross',
        2: 'Radial',
        3: 'Volume',
        4: 'Macular'
    }
    scan_mode = scan_mode_map.get(scan_mode_code, f'Mode{scan_mode_code}')

    # 组合成文件夹名
    dirname = f"{filename}_{eye}_{date}_{scan_mode}"

    return dirname

# 创建输出目录
output_dir = create_output_dirname(filepath, metadata)
os.makedirs(output_dir, exist_ok=True)

print(f"输出目录: {output_dir}/")
print("="*70)

# 显示关键元数据信息
print("\n【元数据摘要】")
cap_info = metadata.get('capture_info_02', {})
hw_info = metadata.get('hw_info_03', {})
scan_param = metadata.get('param_scan_04', {})

eye_code = cap_info.get('eye', -1)
eye_name = "右眼(OD)" if eye_code == 0 else "左眼(OS)" if eye_code == 1 else f"未知({eye_code})"

scan_mode_code = cap_info.get('scan_mode', -1)
scan_mode_names = {0: '线扫描', 1: '十字扫描', 2: '放射状扫描', 3: '3D体扫描', 4: '黄斑扫描'}
scan_mode_name = scan_mode_names.get(scan_mode_code, f'未知({scan_mode_code})')

cap_date = cap_info.get('cap_date', [])
date_str = f"{cap_date[0]}-{cap_date[1]:02d}-{cap_date[2]:02d}" if len(cap_date) >= 3 else "N/A"

print(f"  设备型号: {hw_info.get('model_name', 'N/A').replace(chr(0), '').strip()}")
print(f"  眼别: {eye_name}")
print(f"  扫描模式: {scan_mode_name}")
print(f"  扫描日期: {date_str}")
print(f"  扫描范围: {scan_param.get('x_dimension_mm', 0)} mm")
print(f"  轴向分辨率: {scan_param.get('z_resolution_um', 0):.4f} μm/pixel")
print("="*70)

# =========================================================
# 1. 提取OCT体数据 (B-scan切片)
# =========================================================
print("\n[1/5] 提取OCT B-scan切片...")
oct_volume = fda.read_oct_volume()
volume_array = np.array(oct_volume.volume)
v_min, v_max = volume_array.min(), volume_array.max()
print(f"  ✓ OCT数据形状: {volume_array.shape} (切片数, 高度, 宽度)")
print(f"  ✓ 强度范围: {v_min} - {v_max}")

oct_dir = os.path.join(output_dir, 'oct_scans')
os.makedirs(oct_dir, exist_ok=True)

for i in range(volume_array.shape[0]):
    slice_data = volume_array[i, :, :]
    # 全局归一化，保持切片间的相对亮度关系
    if v_max > v_min:
        slice_norm = (slice_data - v_min) / (v_max - v_min) * 255
    else:
        slice_norm = slice_data * 0
    img_name = f"scan_{i:03d}.png"
    Image.fromarray(slice_norm.astype(np.uint8)).save(os.path.join(oct_dir, img_name))

print(f"  ✓ 已保存 {volume_array.shape[0]} 张OCT切片")

# =========================================================
# 2. 提取彩色眼底图
# =========================================================
print("\n[2/5] 提取彩色眼底图...")
fundus_img_obj = fda.read_fundus_image()
if fundus_img_obj is not None:
    fundus_array = np.array(fundus_img_obj.image)
    print(f"  ✓ 形状: {fundus_array.shape}")

    # 归一化
    f_min, f_max = fundus_array.min(), fundus_array.max()
    if f_max > f_min:
        fundus_norm = ((fundus_array - f_min) / (f_max - f_min) * 255).astype(np.uint8)
    else:
        fundus_norm = fundus_array.astype(np.uint8)

    save_path = os.path.join(output_dir, 'fundus.png')
    Image.fromarray(fundus_norm).save(save_path)
    print(f"  ✓ 已保存: fundus.png")
else:
    print("  ✗ 未找到眼底图")
    fundus_norm = None

# =========================================================
# 3. 提取层分割数据
# =========================================================
print("\n[3/5] 提取视网膜层分割数据...")
contours = oct_volume.contours

if contours:
    print(f"  ✓ 找到 {len(contours)} 个层边界:")
    for layer_name in contours.keys():
        print(f"    - {layer_name}")

    seg_dir = os.path.join(output_dir, 'segmentation')
    os.makedirs(seg_dir, exist_ok=True)

    num_slices = contours[list(contours.keys())[0]].shape[0]
    width = contours[list(contours.keys())[0]].shape[1]

    # 保存为per-slice JSON
    for i in range(num_slices):
        slice_data = {}
        for layer_name, layer_coords in contours.items():
            if i < layer_coords.shape[0]:
                coords = layer_coords[i, :]
                # 处理NaN值
                coords_list = [None if np.isnan(x) else float(x) for x in coords.tolist()]
                slice_data[layer_name] = coords_list

        json_filename = f"scan_{i:03d}_contours.json"
        with open(os.path.join(seg_dir, json_filename), "w") as f:
            json.dump(slice_data, f, indent=2)

    # 保存完整分割数据（NumPy格式）
    seg_file = os.path.join(seg_dir, 'all_contours.npz')
    np.savez(seg_file, **contours)

    print(f"  ✓ 已保存 {num_slices} 个分割文件")
    print(f"  ✓ 完整分割数据: segmentation/all_contours.npz")
else:
    print("  ✗ 未找到分割数据")
    num_slices = volume_array.shape[0]

# =========================================================
# 4. 生成扫描定位图
# =========================================================
print("\n[4/5] 生成扫描定位图...")
if fundus_norm is not None:
    try:
        # 使用 effective_scan_range（更精确）
        bbox = metadata['effective_scan_range']['bounding_box_fundus_pixel']
        x_start, y_start, x_end, y_end = bbox
        center_x = (x_start + x_end) / 2
        center_y = (y_start + y_end) / 2
        radius = min(x_end - x_start, y_end - y_start) / 2

        img_height, img_width = fundus_norm.shape[0], fundus_norm.shape[1]
        is_color = len(fundus_norm.shape) == 3

        plt.figure(figsize=(10, 10 * img_height / img_width))
        if is_color:
            plt.imshow(fundus_norm)
        else:
            plt.imshow(fundus_norm, cmap='gray')

        # 绘制放射线（表示OCT扫描的位置和方向）
        num_slices = volume_array.shape[0]
        for i in range(num_slices):
            angle_deg = i * (180.0 / num_slices)
            angle_rad = math.radians(angle_deg)

            dx = radius * math.cos(angle_rad)
            dy = radius * math.sin(angle_rad)

            p1_x, p1_y = center_x + dx, center_y + dy
            p2_x, p2_y = center_x - dx, center_y - dy

            plt.plot([p1_x, p2_x], [p1_y, p2_y], color='red', linewidth=1.5, alpha=0.7)

            label_dist = radius + 20
            l_x = center_x + label_dist * math.cos(angle_rad)
            l_y = center_y + label_dist * math.sin(angle_rad)
            plt.text(l_x, l_y, str(i), color='yellow', fontsize=10,
                    fontweight='bold', ha='center', va='center')

        plt.axis('off')
        plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
        plt.margins(0, 0)
        plt.gca().xaxis.set_major_locator(plt.NullLocator())
        plt.gca().yaxis.set_major_locator(plt.NullLocator())

        overlay_path = os.path.join(output_dir, 'fundus_with_overlay.png')
        plt.savefig(overlay_path, dpi=150, bbox_inches='tight', pad_inches=0)
        plt.close()

        print(f"  ✓ 已保存: fundus_with_overlay.png")
        print(f"  ✓ OCT扫描区域: 中心({center_x:.0f}, {center_y:.0f}), 半径{radius:.0f}像素")
    except Exception as e:
        print(f"  ✗ 定位图生成失败: {e}")
else:
    print("  - 跳过（无眼底图）")

# =========================================================
# 5. 保存元数据
# =========================================================
print("\n[5/7] 保存元数据...")
with open(os.path.join(output_dir, 'metadata.json'), "w") as f:
    json.dump(metadata, f, indent=4, default=str)
print(f"  ✓ 已保存: metadata.json")

# =========================================================
# 6. 提取Fundus条带（可选）
# =========================================================
def extract_fundus_strip(fundus_img, center, radius, angle_deg, strip_width=50):
    """
    从fundus图像中提取单条扫描线对应的条带
    使用旋转提取法：旋转fundus图像使扫描线水平，然后裁剪条带
    """
    cx, cy = center
    h, w = fundus_img.shape[:2]

    # 旋转变换：将扫描线转为水平
    rotation_matrix = cv2.getRotationMatrix2D((cx, cy), -angle_deg, 1.0)
    rotated_fundus = cv2.warpAffine(
        fundus_img, rotation_matrix, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    # 裁剪水平条带
    strip_half_width = strip_width // 2
    x1 = max(0, int(cx - radius))
    x2 = min(w, int(cx + radius))
    y1 = max(0, int(cy - strip_half_width))
    y2 = min(h, int(cy + strip_half_width))

    strip_img = rotated_fundus[y1:y2, x1:x2]
    return strip_img

if args.extract_strips and fundus_norm is not None:
    print("\n[6/7] 提取Fundus条带（与OCT B-scan对应）...")

    # 获取扫描几何参数
    bbox = metadata['effective_scan_range']['bounding_box_fundus_pixel']
    x_start, y_start, x_end, y_end = bbox
    center_x = (x_start + x_end) / 2
    center_y = (y_start + y_end) / 2
    radius = min(x_end - x_start, y_end - y_start) / 2

    # 创建输出目录
    strips_dir = os.path.join(output_dir, 'fundus_strips')
    os.makedirs(strips_dir, exist_ok=True)

    # 提取所有条带
    num_slices = volume_array.shape[0]
    strips_coords = []

    for i in range(num_slices):
        angle_deg = i * (180.0 / num_slices)

        # 提取条带
        strip_img = extract_fundus_strip(
            fundus_norm, (center_x, center_y), radius,
            angle_deg, args.strip_width
        )

        # 保存条带图像
        strip_filename = f'fundus_strip_{i:03d}.png'
        strip_path = os.path.join(strips_dir, strip_filename)
        Image.fromarray(strip_img).save(strip_path)

        strips_coords.append({
            'angle_deg': angle_deg,
            'strip_shape': strip_img.shape
        })

    # 保存元数据
    strips_metadata = {
        'scan_center': (center_x, center_y),
        'scan_radius': radius,
        'strip_width': args.strip_width,
        'num_strips': num_slices,
        'strips_coords': strips_coords
    }

    metadata_path = os.path.join(strips_dir, 'strips_metadata.json')
    with open(metadata_path, 'w') as f:
        def convert(obj):
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, tuple):
                return list(obj)
            return obj
        json.dump(strips_metadata, f, indent=4, default=convert)

    print(f"  ✓ 已提取 {num_slices} 个fundus条带")
    print(f"  ✓ 条带尺寸: {strip_img.shape}")

    # 创建overlay可视化（在fundus上绘制条带位置）
    overlay_img = fundus_norm.copy()
    strip_half_width = args.strip_width // 2

    for i in range(num_slices):
        angle_deg = i * (180.0 / num_slices)
        angle_rad = math.radians(angle_deg)

        dx = radius * math.cos(angle_rad)
        dy = radius * math.sin(angle_rad)

        p1 = (int(center_x + dx), int(center_y + dy))
        p2 = (int(center_x - dx), int(center_y - dy))

        # 绘制中心线（红色）
        cv2.line(overlay_img, p1, p2, (255, 0, 0), 2)

        # 绘制条带边界（青色）
        perp_angle_rad = angle_rad + math.pi / 2
        perp_dx = strip_half_width * math.cos(perp_angle_rad)
        perp_dy = strip_half_width * math.sin(perp_angle_rad)

        p1_top = (int(p1[0] + perp_dx), int(p1[1] + perp_dy))
        p2_top = (int(p2[0] + perp_dx), int(p2[1] + perp_dy))
        cv2.line(overlay_img, p1_top, p2_top, (0, 255, 255), 1)

        p1_bottom = (int(p1[0] - perp_dx), int(p1[1] - perp_dy))
        p2_bottom = (int(p2[0] - perp_dx), int(p2[1] - perp_dy))
        cv2.line(overlay_img, p1_bottom, p2_bottom, (0, 255, 255), 1)

    # 绘制扫描中心
    cv2.circle(overlay_img, (int(center_x), int(center_y)), 5, (0, 255, 0), -1)

    overlay_path = os.path.join(strips_dir, 'strips_overlay.png')
    Image.fromarray(overlay_img).save(overlay_path)
    print(f"  ✓ 条带位置可视化: fundus_strips/strips_overlay.png")

elif args.extract_strips:
    print("\n[6/7] 提取Fundus条带...")
    print("  - 跳过（无眼底图）")
else:
    print("\n[6/7] 提取Fundus条带...")
    print("  - 跳过（未启用，使用 --extract_strips 启用）")

# =========================================================
# 7. 创建Fundus条带与OCT的对比图（可选）
# =========================================================
if args.create_comparisons and args.extract_strips and fundus_norm is not None:
    print("\n[7/7] 创建Fundus条带与OCT对比图...")

    strips_dir = os.path.join(output_dir, 'fundus_strips')
    comparisons_created = 0

    for i in range(num_slices):
        # 读取fundus条带
        strip_path = os.path.join(strips_dir, f'fundus_strip_{i:03d}.png')
        strip_img = np.array(Image.open(strip_path))

        # 读取OCT B-scan
        oct_path = os.path.join(oct_dir, f'scan_{i:03d}.png')
        oct_img = np.array(Image.open(oct_path))

        # 创建对比图
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))

        axes[0].imshow(strip_img)
        axes[0].set_title(f'Fundus Strip {i} (Width: {args.strip_width}px, Angle: {i * (180.0 / num_slices):.1f}°)',
                          fontsize=12, fontweight='bold')
        axes[0].axis('off')

        axes[1].imshow(oct_img, cmap='gray')
        axes[1].set_title(f'OCT B-scan {i} ({oct_img.shape[1]}×{oct_img.shape[0]}px)',
                          fontsize=12, fontweight='bold')
        axes[1].axis('off')

        plt.tight_layout()

        comparison_path = os.path.join(strips_dir, f'comparison_{i:03d}.png')
        plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
        plt.close()

        comparisons_created += 1

    print(f"  ✓ 已创建 {comparisons_created} 个对比图")

elif args.create_comparisons:
    print("\n[7/7] 创建Fundus条带与OCT对比图...")
    print("  - 跳过（需要同时启用 --extract_strips）")
else:
    print("\n[7/7] 创建Fundus条带与OCT对比图...")
    print("  - 跳过（未启用，使用 --create_comparisons 启用）")

# =========================================================
# 总结
# =========================================================
print("\n" + "="*70)
print(" 提取完成！")
print("="*70)
print(f"\n输出目录结构:")
print(f"  {output_dir}/")
print(f"  ├── oct_scans/")
print(f"  │   ├── scan_000.png ... scan_{volume_array.shape[0]-1:03d}.png  ({volume_array.shape[0]} 张B-scan切片)")
print(f"  ├── segmentation/")
print(f"  │   ├── scan_000_contours.json ... ({num_slices} 个分割文件)")
print(f"  │   └── all_contours.npz  (完整分割数据)")
if args.extract_strips and fundus_norm is not None:
    print(f"  ├── fundus_strips/")
    print(f"  │   ├── fundus_strip_000.png ... fundus_strip_{num_slices-1:03d}.png  ({num_slices} 个条带)")
    print(f"  │   ├── strips_overlay.png  (条带位置可视化)")
    print(f"  │   ├── strips_metadata.json  (条带元数据)")
    if args.create_comparisons:
        print(f"  │   └── comparison_000.png ... comparison_{num_slices-1:03d}.png  ({num_slices} 个对比图)")
print(f"  ├── fundus.png  (彩色眼底图)")
print(f"  ├── fundus_with_overlay.png  (带扫描位置标注)")
print(f"  └── metadata.json  (完整元数据)")

print(f"\n提取的数据:")
print(f"  ✓ OCT B-scan切片: {volume_array.shape[0]} 张 ({volume_array.shape[1]}×{volume_array.shape[2]})")
if fundus_norm is not None:
    print(f"  ✓ 彩色眼底图: {fundus_array.shape}")
print(f"  ✓ 视网膜层分割: {len(contours)} 个层边界" if contours else "  - 无分割数据")
print(f"  ✓ 扫描定位图: 已生成")
if args.extract_strips and fundus_norm is not None:
    print(f"  ✓ Fundus条带: {num_slices} 个 (宽度: {args.strip_width}px)")
    if args.create_comparisons:
        print(f"  ✓ 对比图: {num_slices} 个")
print(f"  ✓ 元数据: 已保存")

if not args.extract_strips:
    print(f"\n提示: 使用 --extract_strips 提取fundus条带（与OCT B-scan对应的眼底图区域）")
    print(f"      使用 --create_comparisons 创建fundus条带与OCT的对比图")

print("\n" + "="*70)
