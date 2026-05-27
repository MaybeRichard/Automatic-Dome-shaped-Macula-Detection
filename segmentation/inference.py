"""
推理脚本 - OCT视网膜病灶分割
支持对单张图像或批量图像进行分割预测
"""
import os
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import argparse
from pathlib import Path

from config import Config
from model import UNet
from utils import load_checkpoint


def calculate_dice_coefficient(pred, gt, num_classes):
    """
    计算多类别Dice系数

    Args:
        pred: 预测结果（类别ID），shape: [H, W]
        gt: 真实标签（类别ID），shape: [H, W]
        num_classes: 类别数量

    Returns:
        dice_scores: 每个类别的Dice系数列表
        mean_dice: 平均Dice系数
    """
    dice_scores = []
    for class_id in range(num_classes):
        pred_class = (pred == class_id)
        gt_class = (gt == class_id)

        intersection = np.logical_and(pred_class, gt_class).sum()
        union = pred_class.sum() + gt_class.sum()

        if union == 0:
            # 如果该类别在预测和标签中都不存在，则Dice为1
            dice = 1.0 if intersection == 0 else 0.0
        else:
            dice = 2 * intersection / union

        dice_scores.append(dice)

    mean_dice = np.mean(dice_scores)
    return dice_scores, mean_dice


def calculate_balanced_accuracy(pred, gt, num_classes):
    """
    计算平衡准确率（BAcc）- 每个类别召回率的平均值

    Args:
        pred: 预测结果（类别ID），shape: [H, W]
        gt: 真实标签（类别ID），shape: [H, W]
        num_classes: 类别数量

    Returns:
        bacc: 平衡准确率
        recalls: 每个类别的召回率列表
    """
    recalls = []
    for class_id in range(num_classes):
        pred_class = (pred == class_id)
        gt_class = (gt == class_id)

        tp = np.logical_and(pred_class, gt_class).sum()
        fn = np.logical_and(~pred_class, gt_class).sum()

        if tp + fn == 0:
            # 该类别在真实标签中不存在
            recall = 1.0
        else:
            recall = tp / (tp + fn)

        recalls.append(recall)

    bacc = np.mean(recalls)
    return bacc, recalls


def calculate_precision_and_f1(pred, gt, num_classes):
    """
    计算每个类别的精确率和F1分数

    Args:
        pred: 预测结果（类别ID），shape: [H, W]
        gt: 真实标签（类别ID），shape: [H, W]
        num_classes: 类别数量

    Returns:
        precisions: 每个类别的精确率列表
        f1_scores: 每个类别的F1分数列表
    """
    precisions = []
    f1_scores = []

    for class_id in range(num_classes):
        pred_class = (pred == class_id)
        gt_class = (gt == class_id)

        tp = np.logical_and(pred_class, gt_class).sum()
        fp = np.logical_and(pred_class, ~gt_class).sum()
        fn = np.logical_and(~pred_class, gt_class).sum()

        # 计算精确率
        if tp + fp == 0:
            precision = 1.0 if tp == 0 else 0.0
        else:
            precision = tp / (tp + fp)

        # 计算召回率
        if tp + fn == 0:
            recall = 1.0 if tp == 0 else 0.0
        else:
            recall = tp / (tp + fn)

        # 计算F1分数
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        precisions.append(precision)
        f1_scores.append(f1)

    return precisions, f1_scores


def calculate_class_bacc(pred, gt, num_classes):
    """
    计算每个类别的平衡准确率 (BAcc)
    BAcc = (Sensitivity + Specificity) / 2

    Args:
        pred: 预测结果（类别ID），shape: [H, W]
        gt: 真实标签（类别ID），shape: [H, W]
        num_classes: 类别数量

    Returns:
        class_baccs: 每个类别的BAcc列表
        specificities: 每个类别的特异性列表
    """
    class_baccs = []
    specificities = []

    for class_id in range(num_classes):
        pred_class = (pred == class_id)
        gt_class = (gt == class_id)

        tp = np.logical_and(pred_class, gt_class).sum()
        fp = np.logical_and(pred_class, ~gt_class).sum()
        fn = np.logical_and(~pred_class, gt_class).sum()
        tn = np.logical_and(~pred_class, ~gt_class).sum()

        # 计算Sensitivity (Recall)
        if tp + fn == 0:
            sensitivity = 1.0 if tp == 0 else 0.0
        else:
            sensitivity = tp / (tp + fn)

        # 计算Specificity
        if tn + fp == 0:
            specificity = 1.0 if tn == 0 else 0.0
        else:
            specificity = tn / (tn + fp)

        # 计算BAcc
        bacc = (sensitivity + specificity) / 2.0

        class_baccs.append(bacc)
        specificities.append(specificity)

    return class_baccs, specificities


class Predictor:
    """预测器类"""

    def __init__(self, model_path, device=None):
        """
        Args:
            model_path: 模型权重路径
            device: 设备（cuda/cpu）
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        print(f"使用设备: {self.device}")

        # 创建模型
        self.model = UNet(
            in_channels=Config.IN_CHANNELS,
            out_channels=Config.OUT_CHANNELS,
            features=Config.UNET_FEATURES
        ).to(self.device)

        # 加载权重
        print(f"加载模型权重: {model_path}")
        load_checkpoint(self.model, None, model_path, self.device)

        self.model.eval()
        print("模型加载完成，准备推理")

    def preprocess_image(self, image_path):
        """
        预处理单张图像

        Args:
            image_path: 图像路径

        Returns:
            image_tensor: [1, 1, H, W] 的tensor
            original_image: PIL Image对象
        """
        # 读取图像
        image = Image.open(image_path).convert('L')
        original_image = image.copy()

        # 转换为numpy数组并归一化
        image_np = np.array(image, dtype=np.float32) / 255.0

        # 转换为tensor
        image_tensor = torch.from_numpy(image_np).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]

        return image_tensor, original_image

    def preprocess_batch(self, image_paths):
        """
        批量预处理图像（支持不同尺寸的图像，使用padding统一尺寸）

        Args:
            image_paths: 图像路径列表

        Returns:
            batch_tensor: [B, 1, H_max, W_max] 的tensor
            original_images: PIL Image对象列表
            original_sizes: 原始图像尺寸列表 [(H, W), ...]
        """
        images = []
        original_images = []
        original_sizes = []

        # 读取所有图像并找到最大尺寸
        max_h, max_w = 0, 0
        for img_path in image_paths:
            image = Image.open(img_path).convert('L')
            original_images.append(image.copy())
            h, w = image.size[1], image.size[0]  # PIL的size是(W, H)
            original_sizes.append((h, w))
            max_h = max(max_h, h)
            max_w = max(max_w, w)

            # 转换为numpy数组并归一化
            image_np = np.array(image, dtype=np.float32) / 255.0
            images.append(image_np)

        # 创建batch tensor并进行padding
        batch_tensor = torch.zeros((len(images), 1, max_h, max_w), dtype=torch.float32)
        for i, (img_np, (h, w)) in enumerate(zip(images, original_sizes)):
            batch_tensor[i, 0, :h, :w] = torch.from_numpy(img_np)

        return batch_tensor, original_images, original_sizes

    def predict(self, image_path):
        """
        对单张图像进行预测（多类别）

        Args:
            image_path: 图像路径

        Returns:
            prediction_pixel: 预测的mask（原始像素值）
            prediction_class: 预测的类别ID
            probability: 预测概率图
        """
        # 预处理
        image_tensor, original_image = self.preprocess_image(image_path)
        image_tensor = image_tensor.to(self.device)

        # 推理
        with torch.no_grad():
            output = self.model(image_tensor)  # [1, C, H, W]
            probability = torch.softmax(output, dim=1).cpu().numpy()[0]  # [C, H, W]
            prediction_class = torch.argmax(output, dim=1).cpu().numpy()[0]  # [H, W]

        # 将类别ID转换回原始像素值
        prediction_pixel = np.zeros_like(prediction_class, dtype=np.uint8)
        for class_id, pixel_value in Config.CLASS_TO_PIXEL.items():
            prediction_pixel[prediction_class == class_id] = pixel_value

        return prediction_pixel, prediction_class, probability, original_image

    def predict_batch(self, image_dir, output_dir, mask_dir_gt=None, batch_size=1):
        """
        批量预测（多类别）

        Args:
            image_dir: 输入图像目录
            output_dir: 输出目录
            mask_dir_gt: 真实标签目录（可选，如果提供则会一起可视化）
            batch_size: 批量大小，默认为1
        """
        # 创建输出目录（直接保存到output_dir，不创建子文件夹）
        os.makedirs(output_dir, exist_ok=True)

        # 获取所有图像文件
        image_files = sorted([f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg', '.bmp'))])

        print(f"\n找到 {len(image_files)} 张图像")
        print(f"使用批量大小: {batch_size}")
        print(f"开始批量推理...")

        # 用于累积评估指标
        all_dice_scores = []
        all_bacc_scores = []
        all_class_dice = [[] for _ in range(Config.OUT_CHANNELS)]
        all_class_recalls = [[] for _ in range(Config.OUT_CHANNELS)]
        all_class_precisions = [[] for _ in range(Config.OUT_CHANNELS)]
        all_class_f1_scores = [[] for _ in range(Config.OUT_CHANNELS)]
        all_class_baccs = [[] for _ in range(Config.OUT_CHANNELS)]
        all_class_specificities = [[] for _ in range(Config.OUT_CHANNELS)]
        num_evaluated = 0

        # 按批次处理图像
        num_batches = (len(image_files) + batch_size - 1) // batch_size

        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(image_files))
            batch_files = image_files[start_idx:end_idx]

            # 准备批次的图像路径
            batch_image_paths = [os.path.join(image_dir, f) for f in batch_files]

            # 批量预处理
            batch_tensor, original_images, original_sizes = self.preprocess_batch(batch_image_paths)
            batch_tensor = batch_tensor.to(self.device)

            # 批量推理
            with torch.no_grad():
                outputs = self.model(batch_tensor)  # [B, C, H, W]
                probabilities = torch.softmax(outputs, dim=1).cpu().numpy()  # [B, C, H, W]
                predictions_class = torch.argmax(outputs, dim=1).cpu().numpy()  # [B, H, W]

            # 处理每个预测结果
            for i, (img_file, original_image, (h, w)) in enumerate(zip(batch_files, original_images, original_sizes)):
                img_name = Path(img_file).stem

                # 裁剪回原始尺寸（去除padding）
                prediction_class = predictions_class[i, :h, :w]
                probability = probabilities[i, :, :h, :w]

                # 加载真实标签（如果提供了mask目录）
                mask_gt = None
                if mask_dir_gt is not None:
                    mask_gt_path = os.path.join(mask_dir_gt, img_file)
                    if os.path.exists(mask_gt_path):
                        mask_gt_img = Image.open(mask_gt_path)
                        mask_gt_np = np.array(mask_gt_img)
                        # 将像素值转换为类别ID
                        mask_gt = np.zeros_like(mask_gt_np, dtype=np.int64)
                        for pixel_value, class_id in Config.PIXEL_TO_CLASS.items():
                            mask_gt[mask_gt_np == pixel_value] = class_id

                        # 计算评估指标
                        dice_scores, mean_dice = calculate_dice_coefficient(
                            prediction_class, mask_gt, Config.OUT_CHANNELS
                        )
                        bacc, recalls = calculate_balanced_accuracy(
                            prediction_class, mask_gt, Config.OUT_CHANNELS
                        )
                        precisions, f1_scores = calculate_precision_and_f1(
                            prediction_class, mask_gt, Config.OUT_CHANNELS
                        )
                        class_baccs, specificities = calculate_class_bacc(
                            prediction_class, mask_gt, Config.OUT_CHANNELS
                        )

                        all_dice_scores.append(mean_dice)
                        all_bacc_scores.append(bacc)
                        for c in range(Config.OUT_CHANNELS):
                            all_class_dice[c].append(dice_scores[c])
                            all_class_recalls[c].append(recalls[c])
                            all_class_precisions[c].append(precisions[c])
                            all_class_f1_scores[c].append(f1_scores[c])
                            all_class_baccs[c].append(class_baccs[c])
                            all_class_specificities[c].append(specificities[c])
                        num_evaluated += 1

                # 保存原始图像、标签叠加图和预测叠加图
                self.save_separate_images(original_image, prediction_class, output_dir, img_name, mask_gt)

            # 显示进度
            processed = end_idx
            if processed % 10 == 0 or processed == len(image_files):
                print(f"进度: {processed}/{len(image_files)}")

        print(f"\n批量推理完成!")
        print(f"结果已保存到: {output_dir}")

        # 输出评估指标
        if num_evaluated > 0:
            print(f"\n{'=' * 70}")
            print(f"评估指标统计（共 {num_evaluated} 张图像）")
            print(f"{'=' * 70}")

            # 总体平均指标（包括背景）
            mean_dice_overall = np.mean(all_dice_scores)
            mean_bacc_overall = np.mean(all_bacc_scores)
            std_dice_overall = np.std(all_dice_scores)
            std_bacc_overall = np.std(all_bacc_scores)

            # 计算病灶整体平均指标（不包括背景，仅病灶类别1,2,3）
            lesion_dice_scores = []
            lesion_recall_scores = []
            for i in range(num_evaluated):
                lesion_dice = np.mean([all_class_dice[c][i] for c in range(1, Config.OUT_CHANNELS)])
                lesion_recall = np.mean([all_class_recalls[c][i] for c in range(1, Config.OUT_CHANNELS)])
                lesion_dice_scores.append(lesion_dice)
                lesion_recall_scores.append(lesion_recall)

            mean_dice_lesion = np.mean(lesion_dice_scores)
            std_dice_lesion = np.std(lesion_dice_scores)
            mean_recall_lesion = np.mean(lesion_recall_scores)
            std_recall_lesion = np.std(lesion_recall_scores)

            # 输出各类别的详细指标
            print(f"\n{'─' * 70}")
            print(f"各类别 Dice 系数:")
            print(f"{'─' * 70}")
            for c in range(Config.OUT_CHANNELS):
                class_dice_mean = np.mean(all_class_dice[c])
                class_dice_std = np.std(all_class_dice[c])
                class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                print(f"  {class_name:20s}: {class_dice_mean:.4f} ± {class_dice_std:.4f}")

            print(f"\n{'─' * 70}")
            print(f"各类别精确率 (Precision):")
            print(f"{'─' * 70}")
            for c in range(Config.OUT_CHANNELS):
                class_precision_mean = np.mean(all_class_precisions[c])
                class_precision_std = np.std(all_class_precisions[c])
                class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                print(f"  {class_name:20s}: {class_precision_mean:.4f} ± {class_precision_std:.4f}")

            print(f"\n{'─' * 70}")
            print(f"各类别召回率 (Recall/Sensitivity):")
            print(f"{'─' * 70}")
            for c in range(Config.OUT_CHANNELS):
                class_recall_mean = np.mean(all_class_recalls[c])
                class_recall_std = np.std(all_class_recalls[c])
                class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                print(f"  {class_name:20s}: {class_recall_mean:.4f} ± {class_recall_std:.4f}")

            print(f"\n{'─' * 70}")
            print(f"各类别特异性 (Specificity):")
            print(f"{'─' * 70}")
            for c in range(Config.OUT_CHANNELS):
                class_spec_mean = np.mean(all_class_specificities[c])
                class_spec_std = np.std(all_class_specificities[c])
                class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                print(f"  {class_name:20s}: {class_spec_mean:.4f} ± {class_spec_std:.4f}")

            print(f"\n{'─' * 70}")
            print(f"各类别 F1 分数:")
            print(f"{'─' * 70}")
            for c in range(Config.OUT_CHANNELS):
                class_f1_mean = np.mean(all_class_f1_scores[c])
                class_f1_std = np.std(all_class_f1_scores[c])
                class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                print(f"  {class_name:20s}: {class_f1_mean:.4f} ± {class_f1_std:.4f}")

            print(f"\n{'─' * 70}")
            print(f"各类别平衡准确率 (BAcc):")
            print(f"{'─' * 70}")
            for c in range(Config.OUT_CHANNELS):
                class_bacc_mean = np.mean(all_class_baccs[c])
                class_bacc_std = np.std(all_class_baccs[c])
                class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                print(f"  {class_name:20s}: {class_bacc_mean:.4f} ± {class_bacc_std:.4f}")

            # 输出整体指标
            print(f"\n{'─' * 70}")
            print(f"整体指标汇总:")
            print(f"{'─' * 70}")
            print(f"  病灶平均 Dice (仅病灶): {mean_dice_lesion:.4f} ± {std_dice_lesion:.4f}")
            print(f"  病灶平均 Recall (仅病灶): {mean_recall_lesion:.4f} ± {std_recall_lesion:.4f}")
            print(f"  全局平均 Dice (含背景): {mean_dice_overall:.4f} ± {std_dice_overall:.4f}")
            print(f"  全局平衡准确率 (BAcc):  {mean_bacc_overall:.4f} ± {std_bacc_overall:.4f}")

            print(f"{'=' * 70}")

            # 保存指标到文件
            metrics_path = os.path.join(output_dir, 'evaluation_metrics.txt')
            with open(metrics_path, 'w', encoding='utf-8') as f:
                f.write(f"评估指标统计（共 {num_evaluated} 张图像）\n")
                f.write(f"{'=' * 70}\n\n")

                f.write(f"{'─' * 70}\n")
                f.write(f"各类别 Dice 系数:\n")
                f.write(f"{'─' * 70}\n")
                for c in range(Config.OUT_CHANNELS):
                    class_dice_mean = np.mean(all_class_dice[c])
                    class_dice_std = np.std(all_class_dice[c])
                    class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                    f.write(f"  {class_name:20s}: {class_dice_mean:.4f} ± {class_dice_std:.4f}\n")

                f.write(f"\n{'─' * 70}\n")
                f.write(f"各类别精确率 (Precision):\n")
                f.write(f"{'─' * 70}\n")
                for c in range(Config.OUT_CHANNELS):
                    class_precision_mean = np.mean(all_class_precisions[c])
                    class_precision_std = np.std(all_class_precisions[c])
                    class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                    f.write(f"  {class_name:20s}: {class_precision_mean:.4f} ± {class_precision_std:.4f}\n")

                f.write(f"\n{'─' * 70}\n")
                f.write(f"各类别召回率 (Recall/Sensitivity):\n")
                f.write(f"{'─' * 70}\n")
                for c in range(Config.OUT_CHANNELS):
                    class_recall_mean = np.mean(all_class_recalls[c])
                    class_recall_std = np.std(all_class_recalls[c])
                    class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                    f.write(f"  {class_name:20s}: {class_recall_mean:.4f} ± {class_recall_std:.4f}\n")

                f.write(f"\n{'─' * 70}\n")
                f.write(f"各类别特异性 (Specificity):\n")
                f.write(f"{'─' * 70}\n")
                for c in range(Config.OUT_CHANNELS):
                    class_spec_mean = np.mean(all_class_specificities[c])
                    class_spec_std = np.std(all_class_specificities[c])
                    class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                    f.write(f"  {class_name:20s}: {class_spec_mean:.4f} ± {class_spec_std:.4f}\n")

                f.write(f"\n{'─' * 70}\n")
                f.write(f"各类别 F1 分数:\n")
                f.write(f"{'─' * 70}\n")
                for c in range(Config.OUT_CHANNELS):
                    class_f1_mean = np.mean(all_class_f1_scores[c])
                    class_f1_std = np.std(all_class_f1_scores[c])
                    class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                    f.write(f"  {class_name:20s}: {class_f1_mean:.4f} ± {class_f1_std:.4f}\n")

                f.write(f"\n{'─' * 70}\n")
                f.write(f"各类别平衡准确率 (BAcc):\n")
                f.write(f"{'─' * 70}\n")
                for c in range(Config.OUT_CHANNELS):
                    class_bacc_mean = np.mean(all_class_baccs[c])
                    class_bacc_std = np.std(all_class_baccs[c])
                    class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                    f.write(f"  {class_name:20s}: {class_bacc_mean:.4f} ± {class_bacc_std:.4f}\n")

                f.write(f"\n{'─' * 70}\n")
                f.write(f"整体指标汇总:\n")
                f.write(f"{'─' * 70}\n")
                f.write(f"  病灶平均 Dice (仅病灶): {mean_dice_lesion:.4f} ± {std_dice_lesion:.4f}\n")
                f.write(f"  病灶平均 Recall (仅病灶): {mean_recall_lesion:.4f} ± {std_recall_lesion:.4f}\n")
                f.write(f"  全局平均 Dice (含背景): {mean_dice_overall:.4f} ± {std_dice_overall:.4f}\n")
                f.write(f"  全局平衡准确率 (BAcc):  {mean_bacc_overall:.4f} ± {std_bacc_overall:.4f}\n")

            print(f"\n评估指标已保存到: {metrics_path}")
        else:
            print(f"\n注意: 未提供真实标签目录，跳过评估指标计算")

    def save_separate_images(self, original_image, prediction_class, output_dir, img_name, mask_gt=None, alpha=0.5):
        """
        分别保存原始图像、标签叠加图和预测叠加图（彩色掩码叠加在原图上）

        Args:
            original_image: 原始图像（PIL Image）
            prediction_class: 预测类别（numpy数组，[H, W]）
            output_dir: 输出目录
            img_name: 图像名称
            mask_gt: 真实标签（numpy数组，[H, W]，可选）
            alpha: 掩码叠加透明度（0-1），默认0.5
        """
        # 定义类别颜色映射（背景透明，病灶类别有颜色）
        colors = np.array([
            [0, 0, 0],       # 类别0 (背景): 黑色（不叠加）
            [255, 0, 0],     # 类别1 (病灶1): 红色
            [0, 255, 0],     # 类别2 (病灶2): 绿色
            [0, 0, 255]      # 类别3 (病灶3): 蓝色
        ], dtype=np.uint8)

        # 将灰度原图转换为RGB
        original_np = np.array(original_image)
        if len(original_np.shape) == 2:
            original_rgb = np.stack([original_np] * 3, axis=-1)
        else:
            original_rgb = original_np

        # 1. 保存原始图像
        original_path = os.path.join(output_dir, f'{img_name}_original.png')
        original_image.save(original_path)

        # 2. 保存真实标签叠加图（如果有）
        if mask_gt is not None:
            gt_overlay = self._create_overlay(original_rgb, mask_gt, colors, alpha)
            gt_path = os.path.join(output_dir, f'{img_name}_ground_truth.png')
            Image.fromarray(gt_overlay).save(gt_path)

        # 3. 保存预测结果叠加图
        pred_overlay = self._create_overlay(original_rgb, prediction_class, colors, alpha)
        pred_path = os.path.join(output_dir, f'{img_name}_prediction.png')
        Image.fromarray(pred_overlay).save(pred_path)

    def _create_overlay(self, original_rgb, mask_class, colors, alpha):
        """
        创建彩色掩码叠加图

        Args:
            original_rgb: 原始RGB图像（numpy数组，[H, W, 3]）
            mask_class: 类别掩码（numpy数组，[H, W]）
            colors: 颜色映射数组
            alpha: 透明度

        Returns:
            overlay: 叠加后的RGB图像（numpy数组，[H, W, 3]）
        """
        overlay = original_rgb.copy().astype(np.float32)
        mask_color = colors[mask_class]

        # 只对非背景区域（类别>0）进行叠加
        non_bg_mask = mask_class > 0
        overlay[non_bg_mask] = (1 - alpha) * overlay[non_bg_mask] + alpha * mask_color[non_bg_mask].astype(np.float32)

        return overlay.astype(np.uint8)

    def visualize_predictions_combined(self, original_image, prediction_class, save_path, mask_gt=None):
        """
        类似train.py的可视化方式：将原始图像、标签和预测结果合并显示（始终显示3列）

        Args:
            original_image: 原始图像（PIL Image）
            prediction_class: 预测类别（numpy数组，[H, W]）
            save_path: 保存路径
            mask_gt: 真实标签（numpy数组，[H, W]，可选）
        """
        # 定义类别颜色映射（与train.py保持一致）
        colors = np.array([
            [0, 0, 0],       # 类别0 (背景): 黑色
            [255, 0, 0],     # 类别1 (病灶1): 红色
            [0, 255, 0],     # 类别2 (病灶2): 绿色
            [0, 0, 255]      # 类别3 (病灶3): 蓝色
        ], dtype=np.uint8)

        # 始终显示3列：原图、标签、预测
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # 1. 原始图像
        axes[0].imshow(original_image, cmap='gray')
        axes[0].set_title('Input Image', fontsize=12)
        axes[0].axis('off')

        # 2. 真实标签
        if mask_gt is not None:
            mask_gt_color = colors[mask_gt]
            axes[1].imshow(mask_gt_color)
            axes[1].set_title('Ground Truth', fontsize=12)
        else:
            # 如果没有标签，显示空白并标注
            axes[1].text(0.5, 0.5, 'No Ground Truth',
                        horizontalalignment='center',
                        verticalalignment='center',
                        transform=axes[1].transAxes,
                        fontsize=14, color='gray')
            axes[1].set_title('Ground Truth', fontsize=12)
        axes[1].axis('off')

        # 3. 预测结果
        pred_color = colors[prediction_class]
        axes[2].imshow(pred_color)
        axes[2].set_title('Prediction', fontsize=12)
        axes[2].axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close()

    def visualize_result(self, original_image, prediction_class, probability, save_path):
        """
        可视化单个预测结果（多类别）- 保留原有方法

        Args:
            original_image: 原始图像（PIL Image）
            prediction_class: 预测类别（numpy数组，[H, W]）
            probability: 概率图（numpy数组，[C, H, W]）
            save_path: 保存路径
        """
        # 定义类别颜色
        colors = np.array([
            [0, 0, 0],       # 类别0 (背景): 黑色
            [255, 0, 0],     # 类别1 (病灶1): 红色
            [0, 255, 0],     # 类别2 (病灶2): 绿色
            [0, 0, 255]      # 类别3 (病灶3): 蓝色
        ], dtype=np.uint8)

        # 将类别转换为彩色
        pred_color = colors[prediction_class]

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # 原始图像
        axes[0].imshow(original_image, cmap='gray')
        axes[0].set_title('Original Image', fontsize=12)
        axes[0].axis('off')

        # 预测mask（彩色）
        axes[1].imshow(pred_color)
        axes[1].set_title('Predicted Mask', fontsize=12)
        axes[1].axis('off')

        # 最大概率图
        max_prob = np.max(probability, axis=0)
        im2 = axes[2].imshow(max_prob, cmap='hot', vmin=0, vmax=1)
        axes[2].set_title('Max Probability', fontsize=12)
        axes[2].axis('off')
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    def visualize_overlay(self, original_image, prediction_class, save_path, alpha=0.5):
        """
        将预测mask叠加到原始图像上（多类别）

        Args:
            original_image: 原始图像（PIL Image）
            prediction_class: 预测类别（numpy数组）
            save_path: 保存路径
            alpha: 叠加透明度
        """
        # 定义类别颜色（RGBA格式）
        class_colors = {
            0: [0, 0, 0, 0],          # 背景：透明
            1: [1, 0, 0, alpha],      # 病灶1：红色
            2: [0, 1, 0, alpha],      # 病灶2：绿色
            3: [0, 0, 1, alpha]       # 病灶3：蓝色
        }

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        # 原始图像
        axes[0].imshow(original_image, cmap='gray')
        axes[0].set_title('Original Image', fontsize=12)
        axes[0].axis('off')

        # 叠加显示
        axes[1].imshow(original_image, cmap='gray')

        # 创建彩色mask叠加
        mask_overlay = np.zeros((*prediction_class.shape, 4))
        for class_id, color in class_colors.items():
            mask_overlay[prediction_class == class_id] = color

        axes[1].imshow(mask_overlay)
        axes[1].set_title('Overlay', fontsize=12)
        axes[1].axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()


def main():
    """主函数 - 支持命令行参数"""
    parser = argparse.ArgumentParser(description='OCT视网膜病灶分割推理')

    parser.add_argument('--mode', type=str, default='single', choices=['single', 'batch'],
                       help='推理模式: single(单张图像) 或 batch(批量)')
    parser.add_argument('--model', type=str, default='checkpoints/best_model.pth',
                       help='模型权重路径')
    parser.add_argument('--input', type=str, required=True,
                       help='输入图像路径（single模式）或图像目录（batch模式）')
    parser.add_argument('--output', type=str, default='results/predictions/',
                       help='输出目录')
    parser.add_argument('--mask-gt', type=str, default=None,
                       help='真实标签目录（可选，用于对比可视化）')
    parser.add_argument('--batch-size', type=int, default=8,
                       help='批量推理的batch大小（仅batch模式），默认为8')

    args = parser.parse_args()

    # 检查模型路径
    model_path = os.path.join(Config.PROJECT_ROOT, args.model)
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        print("请先训练模型或指定正确的模型路径")
        return

    # 创建预测器
    predictor = Predictor(model_path,device='cuda:1')

    # 单张图像预测
    if args.mode == 'single':
        if not os.path.exists(args.input):
            print(f"错误: 输入图像不存在: {args.input}")
            return

        print(f"\n对图像进行推理: {args.input}")

        prediction_pixel, prediction_class, probability, original_image = predictor.predict(args.input)

        # 创建输出目录
        os.makedirs(args.output, exist_ok=True)

        # 保存结果
        img_name = Path(args.input).stem

        # 加载真实标签（如果提供）
        mask_gt = None
        if args.mask_gt is not None:
            mask_gt_path = os.path.join(args.mask_gt, Path(args.input).name)
            if os.path.exists(mask_gt_path):
                mask_gt_img = Image.open(mask_gt_path)
                mask_gt_np = np.array(mask_gt_img)
                # 将像素值转换为类别ID
                mask_gt = np.zeros_like(mask_gt_np, dtype=np.int64)
                for pixel_value, class_id in Config.PIXEL_TO_CLASS.items():
                    mask_gt[mask_gt_np == pixel_value] = class_id

        # 保存原始图像、标签叠加图和预测叠加图
        predictor.save_separate_images(original_image, prediction_class, args.output, img_name, mask_gt)

        print(f"\n预测完成!")
        print(f"结果已保存到: {args.output}")

        # 计算并输出评估指标（如果有真实标签）
        if mask_gt is not None:
            dice_scores, mean_dice = calculate_dice_coefficient(
                prediction_class, mask_gt, Config.OUT_CHANNELS
            )
            bacc, recalls = calculate_balanced_accuracy(
                prediction_class, mask_gt, Config.OUT_CHANNELS
            )
            precisions, f1_scores = calculate_precision_and_f1(
                prediction_class, mask_gt, Config.OUT_CHANNELS
            )
            class_baccs, specificities = calculate_class_bacc(
                prediction_class, mask_gt, Config.OUT_CHANNELS
            )

            # 计算病灶整体平均指标（不包括背景）
            lesion_dice = np.mean(dice_scores[1:])
            lesion_precision = np.mean(precisions[1:])
            lesion_recall = np.mean(recalls[1:])
            lesion_f1 = np.mean(f1_scores[1:])
            lesion_bacc = np.mean(class_baccs[1:])

            print(f"\n{'=' * 70}")
            print(f"评估指标 - {img_name}")
            print(f"{'=' * 70}")

            print(f"\n{'─' * 70}")
            print(f"各类别 Dice 系数:")
            print(f"{'─' * 70}")
            for c in range(Config.OUT_CHANNELS):
                class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                print(f"  {class_name:20s}: {dice_scores[c]:.4f}")

            print(f"\n{'─' * 70}")
            print(f"各类别精确率 (Precision):")
            print(f"{'─' * 70}")
            for c in range(Config.OUT_CHANNELS):
                class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                print(f"  {class_name:20s}: {precisions[c]:.4f}")

            print(f"\n{'─' * 70}")
            print(f"各类别召回率 (Recall/Sensitivity):")
            print(f"{'─' * 70}")
            for c in range(Config.OUT_CHANNELS):
                class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                print(f"  {class_name:20s}: {recalls[c]:.4f}")

            print(f"\n{'─' * 70}")
            print(f"各类别特异性 (Specificity):")
            print(f"{'─' * 70}")
            for c in range(Config.OUT_CHANNELS):
                class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                print(f"  {class_name:20s}: {specificities[c]:.4f}")

            print(f"\n{'─' * 70}")
            print(f"各类别 F1 分数:")
            print(f"{'─' * 70}")
            for c in range(Config.OUT_CHANNELS):
                class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                print(f"  {class_name:20s}: {f1_scores[c]:.4f}")

            print(f"\n{'─' * 70}")
            print(f"各类别平衡准确率 (BAcc):")
            print(f"{'─' * 70}")
            for c in range(Config.OUT_CHANNELS):
                class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                print(f"  {class_name:20s}: {class_baccs[c]:.4f}")

            print(f"\n{'─' * 70}")
            print(f"整体指标汇总:")
            print(f"{'─' * 70}")
            print(f"  病灶平均 Dice (仅病灶):      {lesion_dice:.4f}")
            print(f"  病灶平均 Precision (仅病灶):  {lesion_precision:.4f}")
            print(f"  病灶平均 Recall (仅病灶):     {lesion_recall:.4f}")
            print(f"  病灶平均 F1 Score (仅病灶):   {lesion_f1:.4f}")
            print(f"  病灶平均 BAcc (仅病灶):       {lesion_bacc:.4f}")
            print(f"  全局平均 Dice (含背景):      {mean_dice:.4f}")
            print(f"  全局平衡准确率 (BAcc):        {bacc:.4f}")

            print(f"{'=' * 70}")

            # 保存指标到文件
            metrics_path = os.path.join(args.output, f'{img_name}_metrics.txt')
            with open(metrics_path, 'w', encoding='utf-8') as f:
                f.write(f"评估指标 - {img_name}\n")
                f.write(f"{'=' * 70}\n\n")

                f.write(f"{'─' * 70}\n")
                f.write(f"各类别 Dice 系数:\n")
                f.write(f"{'─' * 70}\n")
                for c in range(Config.OUT_CHANNELS):
                    class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                    f.write(f"  {class_name:20s}: {dice_scores[c]:.4f}\n")

                f.write(f"\n{'─' * 70}\n")
                f.write(f"各类别精确率 (Precision):\n")
                f.write(f"{'─' * 70}\n")
                for c in range(Config.OUT_CHANNELS):
                    class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                    f.write(f"  {class_name:20s}: {precisions[c]:.4f}\n")

                f.write(f"\n{'─' * 70}\n")
                f.write(f"各类别召回率 (Recall/Sensitivity):\n")
                f.write(f"{'─' * 70}\n")
                for c in range(Config.OUT_CHANNELS):
                    class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                    f.write(f"  {class_name:20s}: {recalls[c]:.4f}\n")

                f.write(f"\n{'─' * 70}\n")
                f.write(f"各类别特异性 (Specificity):\n")
                f.write(f"{'─' * 70}\n")
                for c in range(Config.OUT_CHANNELS):
                    class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                    f.write(f"  {class_name:20s}: {specificities[c]:.4f}\n")

                f.write(f"\n{'─' * 70}\n")
                f.write(f"各类别 F1 分数:\n")
                f.write(f"{'─' * 70}\n")
                for c in range(Config.OUT_CHANNELS):
                    class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                    f.write(f"  {class_name:20s}: {f1_scores[c]:.4f}\n")

                f.write(f"\n{'─' * 70}\n")
                f.write(f"各类别平衡准确率 (BAcc):\n")
                f.write(f"{'─' * 70}\n")
                for c in range(Config.OUT_CHANNELS):
                    class_name = Config.CLASS_NAMES[c] if c < len(Config.CLASS_NAMES) else f"Class {c}"
                    f.write(f"  {class_name:20s}: {class_baccs[c]:.4f}\n")

                f.write(f"\n{'─' * 70}\n")
                f.write(f"整体指标汇总:\n")
                f.write(f"{'─' * 70}\n")
                f.write(f"  病灶平均 Dice (仅病灶):      {lesion_dice:.4f}\n")
                f.write(f"  病灶平均 Precision (仅病灶):  {lesion_precision:.4f}\n")
                f.write(f"  病灶平均 Recall (仅病灶):     {lesion_recall:.4f}\n")
                f.write(f"  病灶平均 F1 Score (仅病灶):   {lesion_f1:.4f}\n")
                f.write(f"  病灶平均 BAcc (仅病灶):       {lesion_bacc:.4f}\n")
                f.write(f"  全局平均 Dice (含背景):      {mean_dice:.4f}\n")
                f.write(f"  全局平衡准确率 (BAcc):        {bacc:.4f}\n")

            print(f"\n评估指标已保存到: {metrics_path}")

    # 批量预测
    elif args.mode == 'batch':
        if not os.path.isdir(args.input):
            print(f"错误: 输入目录不存在: {args.input}")
            return

        predictor.predict_batch(
            args.input,
            args.output,
            mask_dir_gt=args.mask_gt,
            batch_size=args.batch_size
        )


if __name__ == "__main__":
    # 如果直接运行，提供一个简单的示例
    import sys

    if len(sys.argv) == 1:
        print("=" * 60)
        print("OCT视网膜病灶分割 - 推理脚本")
        print("=" * 60)
        print("\n使用示例:")
        print("\n1. 单张图像推理:")
        print("   python inference.py --mode single --input /path/to/image.png")
        print("\n2. 批量推理:")
        print("   python inference.py --mode batch --input /path/to/image_dir --output results")
        print("\n3. 批量推理（带真实标签对比）:")
        print("   python inference.py --mode batch --input /path/to/image_dir --mask-gt /path/to/mask_dir --output results")
        print("\n4. 单张图像推理（带真实标签对比）:")
        print("   python inference.py --mode single --input image.png --mask-gt /path/to/mask_dir")
        print("\n可选参数:")
        print("   --model: 模型权重路径（默认: checkpoints/best_model.pth）")
        print("   --output: 输出目录（默认: results/predictions）")
        print("   --mask-gt: 真实标签目录（可选，用于对比可视化）")
        print("   --batch-size: 批量推理的batch大小（默认: 8，仅batch模式）")
        print("\n输出说明:")
        print("   - {img_name}_original.png: 原始图像")
        print("   - {img_name}_ground_truth.png: 标签叠加图（彩色掩码覆盖在原图上）")
        print("   - {img_name}_prediction.png: 预测叠加图（彩色掩码覆盖在原图上）")
        print("=" * 60)
    else:
        main()

# python inference.py --mode batch --input /home/sichengli/Documents/Dataset/Despeckle/RETOUCH/TrainingSet-Cirrus/images --output ./results1

'''
python inference.py --mode batch \
      --input /home/richard/Documents/dataset/TrainingSet-Cirrus/images \
      --mask-gt /home/richard/Documents/dataset/TrainingSet-Cirrus/masks \
      --output ./results1/Cirrus \
    --batch-size 2

python inference.py --mode batch \
      --input /home/richard/Documents/dataset/TrainingSet-Topcon/images \
      --mask-gt /home/richard/Documents/dataset/TrainingSet-Topcon/masks \
      --output ./results/Topcon \
    --batch-size 32
    

python inference.py --mode batch \
      --input /home/richard/Documents/dataset/TrainingSet-Spectralis/images \
      --mask-gt /home/richard/Documents/dataset/TrainingSet-Spectralis/masks \
      --output ./results/Spectralis \
    --batch-size 32
    
python inference.py --mode single --input ./123.png 
'''