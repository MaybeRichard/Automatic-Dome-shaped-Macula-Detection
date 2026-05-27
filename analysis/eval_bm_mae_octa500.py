# 在OCTA500测试集上计算BM边界MAE
# 与临床外部验证使用相同指标，统一评估方法
# 流程：加载模型 → 对测试集推理 → 提取BM边界 → 与ground truth对比

import os
import sys
import numpy as np
import torch
from PIL import Image
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEG_MODEL_DIR = os.path.join(PROJECT_ROOT, 'models', 'Segmentation', 'retouch_segmentation')
sys.path.insert(0, SEG_MODEL_DIR)

from model import UNet
from config import Config
from dataset import RetouchDataset

OCTA500_ROOT = Path('/mnt/new/OCT Retinal B-scan数据集汇总/OCTA500')


def extract_bm_boundary(mask, width):
    """从6类分割mask中提取BM边界（class 5的底部）"""
    bm = np.full(width, np.nan)
    for col in range(width):
        col_data = mask[:, col]
        rows = np.where(col_data == 5)[0]
        if len(rows) > 0:
            bm[col] = float(rows[-1])
    return bm


def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # 加载模型
    weights_path = os.path.join(SEG_MODEL_DIR, 'checkpoints', 'best_model.pth')
    model = UNet(
        in_channels=Config.IN_CHANNELS,
        out_channels=Config.OUT_CHANNELS,
        features=Config.UNET_FEATURES
    ).to(device)
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'model_state' in checkpoint:
        model.load_state_dict(checkpoint['model_state'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    print("Model loaded")

    # 加载测试集（与训练时相同的split）
    dataset = RetouchDataset(str(OCTA500_ROOT), Config.DATASETS)
    n = len(dataset)
    train_n = int(n * Config.TRAIN_RATIO)
    val_n = int(n * Config.VAL_RATIO)
    test_n = n - train_n - val_n

    generator = torch.Generator().manual_seed(Config.RANDOM_SEED)
    _, _, test_dataset = torch.utils.data.random_split(
        dataset, [train_n, val_n, test_n], generator=generator)

    print(f"Test set: {len(test_dataset)} images")

    # Batch推理加速
    from torch.utils.data import DataLoader

    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False,
                             num_workers=4, pin_memory=True)

    mae_list = []
    dice_list = []
    iou_list = []
    z_res = 2.609

    with torch.no_grad():
        for batch_imgs, batch_masks in tqdm(test_loader, desc="Evaluating"):
            batch_imgs = batch_imgs.to(device)
            outputs = model(batch_imgs)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()  # [B, H, W]
            masks_np = batch_masks.numpy()  # [B, H, W]

            for i in range(len(preds)):
                pred = preds[i]
                mask_gt = masks_np[i]
                h, w = mask_gt.shape

                # Choroid class Dice/IoU
                gt_c = (mask_gt == 5)
                pred_c = (pred == 5)
                intersection = np.sum(gt_c & pred_c)
                union = np.sum(gt_c | pred_c)
                gt_sum = np.sum(gt_c)
                pred_sum = np.sum(pred_c)
                if gt_sum + pred_sum > 0:
                    dice_list.append(2 * intersection / (gt_sum + pred_sum))
                if union > 0:
                    iou_list.append(intersection / union)

                # BM边界MAE
                bm_gt = extract_bm_boundary(mask_gt, w)
                bm_pred = extract_bm_boundary(pred, w)
                valid = np.isfinite(bm_gt) & np.isfinite(bm_pred)
                if np.sum(valid) > 50:
                    mae_px = np.mean(np.abs(bm_gt[valid] - bm_pred[valid]))
                    mae_list.append(mae_px * z_res)

    mae_arr = np.array(mae_list)
    dice_arr = np.array(dice_list)
    iou_arr = np.array(iou_list)

    print(f"\n=== OCTA500 Test Set BM Boundary Evaluation (N={len(mae_arr)}) ===")
    print(f"BM boundary MAE: {np.mean(mae_arr):.2f} ± {np.std(mae_arr):.2f} μm "
          f"(median: {np.median(mae_arr):.2f})")
    print(f"BM boundary MAE (px): {np.mean(mae_arr)/2.609:.2f} ± {np.std(mae_arr)/2.609:.2f}")
    print(f"95th percentile MAE: {np.percentile(mae_arr, 95):.2f} μm")
    print(f"MAE < 2μm: {np.sum(mae_arr < 2)/len(mae_arr)*100:.1f}%")
    print(f"MAE < 5μm: {np.sum(mae_arr < 5)/len(mae_arr)*100:.1f}%")
    print(f"\nChoroid class Dice: {np.mean(dice_arr):.4f} ± {np.std(dice_arr):.4f}")
    print(f"Choroid class IoU:  {np.mean(iou_arr):.4f} ± {np.std(iou_arr):.4f}")


if __name__ == '__main__':
    main()


'''
# 在OCTA500测试集上评估BM边界MAE
python scripts/eval_bm_mae_octa500.py
'''
