# 评估UNet分割模型在OCTA500测试集上的性能
# 输出逐类mIoU、Dice、像素准确率，保存到CSV

import os
import sys
import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEG_MODEL_DIR = os.path.join(PROJECT_ROOT, 'models', 'Segmentation', 'retouch_segmentation')
sys.path.insert(0, SEG_MODEL_DIR)

from model import UNet
from config import Config
from dataset import RetouchDataset


def evaluate_on_test_set(model, test_dataset, device, num_classes=6):
    """在测试集上评估模型"""
    model.eval()
    class_intersection = np.zeros(num_classes)
    class_union = np.zeros(num_classes)
    class_pred_sum = np.zeros(num_classes)
    class_target_sum = np.zeros(num_classes)
    total_correct = 0
    total_pixels = 0

    with torch.no_grad():
        for idx in tqdm(range(len(test_dataset)), desc='Evaluating test set'):
            image, mask = test_dataset[idx]
            image = image.unsqueeze(0).to(device)
            mask_np = mask.numpy()

            output = model(image)
            pred = torch.argmax(output, dim=1)[0].cpu().numpy()

            total_correct += (pred == mask_np).sum()
            total_pixels += mask_np.size

            for c in range(num_classes):
                pred_c = (pred == c)
                target_c = (mask_np == c)
                intersection = (pred_c & target_c).sum()
                class_intersection[c] += intersection
                class_union[c] += (pred_c | target_c).sum()
                class_pred_sum[c] += pred_c.sum()
                class_target_sum[c] += target_c.sum()

    iou_per_class = np.zeros(num_classes)
    dice_per_class = np.zeros(num_classes)
    for c in range(num_classes):
        if class_union[c] > 0:
            iou_per_class[c] = class_intersection[c] / class_union[c]
        if (class_pred_sum[c] + class_target_sum[c]) > 0:
            dice_per_class[c] = 2 * class_intersection[c] / (class_pred_sum[c] + class_target_sum[c])

    return {
        'pixel_accuracy': float(total_correct / total_pixels),
        'mIoU': float(np.mean(iou_per_class)),
        'mDice': float(np.mean(dice_per_class)),
        'iou_per_class': iou_per_class.tolist(),
        'dice_per_class': dice_per_class.tolist(),
    }


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    weights_path = os.path.join(SEG_MODEL_DIR, 'checkpoints', 'best_model.pth')
    model = UNet(Config.IN_CHANNELS, Config.OUT_CHANNELS, Config.UNET_FEATURES).to(device)
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    if 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
    else:
        model.load_state_dict(ckpt)
    model.eval()
    print(f'Model loaded: epoch={ckpt.get("epoch", "?")}, best_loss={ckpt.get("best_loss", 0):.6f}')

    # 加载数据集 → 测试集划分
    full_dataset = RetouchDataset(Config.DATA_ROOT, Config.DATASETS,
                                   cache_file=os.path.join(SEG_MODEL_DIR, 'file_list_cache.txt'))
    total = len(full_dataset)
    n_train = int(total * Config.TRAIN_RATIO)
    n_val = int(total * Config.VAL_RATIO)
    n_test = total - n_train - n_val

    generator = torch.Generator().manual_seed(Config.RANDOM_SEED)
    _, _, test_dataset = torch.utils.data.random_split(
        full_dataset, [n_train, n_val, n_test], generator=generator)
    print(f'Test set: {n_test} images')

    results = evaluate_on_test_set(model, test_dataset, device, Config.NUM_CLASSES)

    # 打印
    class_names = Config.CLASS_NAMES
    print('\n' + '=' * 60)
    print('Test Set Evaluation Results')
    print('=' * 60)
    print(f'Pixel Accuracy: {results["pixel_accuracy"]*100:.2f}%')
    print(f'Mean IoU:        {results["mIoU"]:.4f}')
    print(f'Mean Dice:       {results["mDice"]:.4f}')
    print('-' * 60)
    print(f'{"Class":<15} {"IoU":>8} {"Dice":>8}')
    print('-' * 60)
    for i, name in enumerate(class_names):
        print(f'{name:<15} {results["iou_per_class"][i]:>8.4f} {results["dice_per_class"][i]:>8.4f}')
    print('=' * 60)

    # 保存CSV
    import csv
    out_dir = os.path.join(PROJECT_ROOT, 'outputs', 'segmentation_evaluation')
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'test_set_results.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Metric', 'Value'])
        writer.writerow(['Pixel Accuracy', f'{results["pixel_accuracy"]:.6f}'])
        writer.writerow(['Mean IoU', f'{results["mIoU"]:.6f}'])
        writer.writerow(['Mean Dice', f'{results["mDice"]:.6f}'])
        writer.writerow([])
        writer.writerow(['Class', 'IoU', 'Dice'])
        for i, name in enumerate(class_names):
            writer.writerow([name, f'{results["iou_per_class"][i]:.6f}', f'{results["dice_per_class"][i]:.6f}'])
    print(f'\nResults saved to: {csv_path}')


if __name__ == '__main__':
    main()


'''
# 评估分割模型在测试集上的性能
python scripts/evaluate_segmentation.py
'''
