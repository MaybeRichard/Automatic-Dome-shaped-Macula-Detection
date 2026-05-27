#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import numpy as np
import argparse
from pathlib import Path

# -------------------- 工具函数 --------------------

def image_range(dtype):
    if dtype == np.uint8:
        return 0, 255
    if dtype == np.uint16:
        return 0, 65535
    # 浮点图默认按 0~1
    return 0.0, 1.0

def auto_kernel_size_from_sigma(sigma: float) -> int:
    """根据 sigma 自动给出奇数核大小，覆盖约 ±3σ"""
    if sigma <= 0:
        return 0  # 表示不做模糊
    k = 2 * int(np.ceil(3 * sigma)) + 1
    return max(k, 3)

def apply_gaussian_blur(img: np.ndarray, sigma: float, kernel: int | None) -> np.ndarray:
    if sigma <= 0:
        return img
    if kernel is None:
        kernel = auto_kernel_size_from_sigma(sigma)
    if kernel % 2 == 0 or kernel < 1:
        raise ValueError("kernel 必须为正奇数")
    return cv2.GaussianBlur(img, (kernel, kernel), sigmaX=sigma, sigmaY=0, borderType=cv2.BORDER_REPLICATE)

# -------------------- 噪声函数 --------------------

def add_gaussian_noise(img: np.ndarray, std: float) -> np.ndarray:
    if std <= 0:
        return img
    lo, hi = image_range(img.dtype)
    imgf = img.astype(np.float32)
    noise = np.random.normal(0.0, std, imgf.shape).astype(np.float32)
    out = np.clip(imgf + noise, lo, hi)
    return out.astype(img.dtype)

def add_poisson_noise(img: np.ndarray, peak: float = 30.0) -> np.ndarray:
    if peak <= 0:
        return img
    lo, hi = image_range(img.dtype)
    # 归一化到 [0,1]
    if np.issubdtype(img.dtype, np.integer):
        base = img.astype(np.float32) / float(hi)
    else:
        base = np.clip(img.astype(np.float32), 0.0, 1.0)
    sampled = np.random.poisson(base * peak).astype(np.float32) / float(peak)
    sampled = np.clip(sampled, 0.0, 1.0)
    if np.issubdtype(img.dtype, np.integer):
        return (sampled * hi + 0.5).astype(img.dtype)
    return sampled.astype(img.dtype)

def add_salt_pepper_noise(img: np.ndarray, amount: float = 0.01, salt_ratio: float = 0.5) -> np.ndarray:
    amount = float(np.clip(amount, 0.0, 1.0))
    salt_ratio = float(np.clip(salt_ratio, 0.0, 1.0))
    if amount <= 0:
        return img
    lo, hi = image_range(img.dtype)
    out = img.copy()
    h, w = out.shape[:2]
    num = int(round(amount * h * w))
    num_salt = int(round(num * salt_ratio))
    num_pepper = num - num_salt
    rng = np.random.default_rng()
    rs, cs = rng.integers(0, h, num_salt), rng.integers(0, w, num_salt)
    rp, cp = rng.integers(0, h, num_pepper), rng.integers(0, w, num_pepper)
    if out.ndim == 2:
        out[rs, cs] = hi
        out[rp, cp] = lo
    else:
        out[rs, cs, :] = hi
        out[rp, cp, :] = lo
    return out

# -------------------- 保存函数 --------------------

def save_image(out_path: Path, array: np.ndarray) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), array)
    if not ok:
        try:
            import imageio.v3 as iio
            iio.imwrite(str(out_path), array)
        except ModuleNotFoundError:
            raise RuntimeError(
                "OpenCV 保存失败且未安装 imageio；请先安装：pip install imageio tifffile\n"
                "或改用 .png/.jpg 扩展名。"
            )
        except Exception as e:
            raise RuntimeError(f"OpenCV 与 imageio 均保存失败：{e}")

# -------------------- 主流程 --------------------

def main():
    parser = argparse.ArgumentParser(description="对图像进行高斯模糊与噪声叠加后保存")
    parser.add_argument("input", type=str, help="输入图像路径")
    parser.add_argument("-o", "--output", type=str, default=None, help="输出图像路径（自动建目录）")
    parser.add_argument("--grayscale", action="store_true", help="灰度模式读取")

    # 模糊参数
    parser.add_argument("--sigma", type=float, default=1.2, help="高斯模糊 σ；<=0 则不模糊")
    parser.add_argument("--kernel", type=int, default=None, help="可选：奇数核大小；不设则自动根据 σ")

    # 噪声参数
    parser.add_argument("--noise-type", choices=["gaussian", "poisson", "sp", "none"],
                        default="gaussian", help="噪声类型；none 表示不加噪声")
    parser.add_argument("--noise-std", type=float, default=10.0, help="高斯噪声标准差")
    parser.add_argument("--poisson-peak", type=float, default=30.0, help="泊松噪声峰值（越大噪声越弱）")
    parser.add_argument("--amount", type=float, default=0.02, help="盐椒噪声比例（0~1）")
    parser.add_argument("--salt-ratio", type=float, default=0.5, help="盐椒噪声中盐的比例（0~1）")

    # 顺序控制
    parser.add_argument("--order", choices=["blur_then_noise", "noise_then_blur"], default="blur_then_noise",
                        help="处理顺序：先模糊再加噪，或先加噪再模糊")
    parser.add_argument("--verbose", action="store_true", help="打印调试信息")
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"找不到输入图像：{in_path}")

    flag = cv2.IMREAD_GRAYSCALE if args.grayscale else cv2.IMREAD_UNCHANGED
    img = cv2.imread(str(in_path), flag)
    if img is None:
        raise ValueError("无法读取图像：格式不受支持或文件损坏")

    if args.verbose:
        print(f"[INFO] 输入：{in_path.resolve()}  shape={img.shape} dtype={img.dtype}")
        print(f"[INFO] sigma={args.sigma}, kernel={args.kernel}, noise_type={args.noise_type}, order={args.order}")

    # 选择噪声函数
    def apply_noise(x: np.ndarray) -> np.ndarray:
        if args.noise_type == "gaussian":
            return add_gaussian_noise(x, args.noise_std)
        elif args.noise_type == "poisson":
            return add_poisson_noise(x, args.poisson_peak)
        elif args.noise_type == "sp":
            return add_salt_pepper_noise(x, args.amount, args.salt_ratio)
        else:
            return x  # none

    # 执行顺序
    if args.order == "blur_then_noise":
        work = apply_gaussian_blur(img, args.sigma, args.kernel)
        work = apply_noise(work)
    else:  # noise_then_blur
        work = apply_noise(img)
        work = apply_gaussian_blur(work, args.sigma, args.kernel)

    # 输出路径
    if args.output:
        out_path = Path(args.output)
    else:
        stem, suf = in_path.stem, in_path.suffix
        blur_tag = f"_blur{args.sigma}" if args.sigma > 0 else ""
        if args.noise_type == "gaussian":
            noise_tag = f"_gauss{args.noise_std}"
        elif args.noise_type == "poisson":
            noise_tag = f"_poisson{args.poisson_peak}"
        elif args.noise_type == "sp":
            noise_tag = f"_sp{args.amount}_sr{args.salt_ratio}"
        else:
            noise_tag = ""
        out_path = in_path.with_name(stem + blur_tag + noise_tag + suf)

    print(f"[INFO] 目标保存路径：{out_path.resolve()}")
    save_image(out_path, work)
    print(f"[OK] 已保存：{out_path.resolve()}")

if __name__ == "__main__":
    main()


# python add_noise.py 123.png -o 1234.png --noise-type gaussian --noise-std 15 --sigma 1.2