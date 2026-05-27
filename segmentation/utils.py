"""
工具函数 - OCT视网膜病灶分割
包含损失函数、评估指标、模型保存加载、可视化等功能
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime


# ==================== 损失函数 ====================

class MultiClassDiceLoss(nn.Module):
    """多类别Dice Loss - 适用于多分类语义分割"""

    def __init__(self, num_classes=4, smooth=1.0):
        super(MultiClassDiceLoss, self).__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, pred, target):
        """
        Args:
            pred: 预测结果 [B, C, H, W]，logits
            target: 真实标签 [B, H, W]，类别ID {0, 1, 2, 3}
        Returns:
            dice_loss: 所有类别的平均Dice Loss
        """
        # 将logits转换为概率
        pred = F.softmax(pred, dim=1)  # [B, C, H, W]

        # 将target转换为one-hot编码
        target_one_hot = F.one_hot(target, num_classes=self.num_classes)  # [B, H, W, C]
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()  # [B, C, H, W]

        # 计算每个类别的Dice系数
        dice_scores = []
        for i in range(self.num_classes):
            pred_i = pred[:, i, :, :].contiguous().view(-1)
            target_i = target_one_hot[:, i, :, :].contiguous().view(-1)

            intersection = (pred_i * target_i).sum()
            dice = (2. * intersection + self.smooth) / (pred_i.sum() + target_i.sum() + self.smooth)
            dice_scores.append(dice)

        # 返回平均Dice Loss
        mean_dice = torch.stack(dice_scores).mean()
        return 1 - mean_dice


class CombinedLoss(nn.Module):
    """组合损失：CrossEntropy + MultiClassDice Loss"""

    def __init__(self, num_classes=4, ce_weight=0.5, dice_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce = nn.CrossEntropyLoss()
        self.dice = MultiClassDiceLoss(num_classes=num_classes)

    def forward(self, pred, target):
        """
        Args:
            pred: 预测结果 [B, C, H, W]，logits
            target: 真实标签 [B, H, W]，类别ID
        """
        ce_loss = self.ce(pred, target)
        dice_loss = self.dice(pred, target)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


# ==================== 评估指标 ====================

def calculate_miou(pred, target, num_classes=4):
    """
    计算mIoU (mean Intersection over Union)

    Args:
        pred: 预测结果 [B, C, H, W]，logits
        target: 真实标签 [B, H, W]，类别ID
        num_classes: 类别数量
    Returns:
        miou: 所有类别的平均IoU
    """
    # 获取预测类别
    pred_labels = torch.argmax(pred, dim=1)  # [B, H, W]

    ious = []
    for cls in range(num_classes):
        pred_cls = (pred_labels == cls)
        target_cls = (target == cls)

        intersection = (pred_cls & target_cls).sum().float()
        union = (pred_cls | target_cls).sum().float()

        if union == 0:
            iou = 1.0 if intersection == 0 else 0.0
        else:
            iou = (intersection / union).item()

        ious.append(iou)

    return np.mean(ious)


def calculate_dice(pred, target, num_classes=4):
    """
    计算Dice系数（多类别）

    Args:
        pred: 预测结果 [B, C, H, W]，logits
        target: 真实标签 [B, H, W]，类别ID
        num_classes: 类别数量
    Returns:
        mean_dice: 所有类别的平均Dice系数
    """
    # 获取预测类别
    pred_labels = torch.argmax(pred, dim=1)  # [B, H, W]

    dice_scores = []
    for cls in range(num_classes):
        pred_cls = (pred_labels == cls).float()
        target_cls = (target == cls).float()

        intersection = (pred_cls * target_cls).sum()
        dice = (2. * intersection + 1e-6) / (pred_cls.sum() + target_cls.sum() + 1e-6)

        dice_scores.append(dice.item())

    return np.mean(dice_scores)


def calculate_accuracy(pred, target):
    """
    计算像素级别准确率

    Args:
        pred: 预测结果 [B, C, H, W]，logits
        target: 真实标签 [B, H, W]，类别ID
    Returns:
        accuracy: 像素准确率
    """
    pred_labels = torch.argmax(pred, dim=1)  # [B, H, W]
    correct = (pred_labels == target).sum()
    total = target.numel()

    return (correct.float() / total).item()


# ==================== 模型保存和加载 ====================

def save_checkpoint(model, optimizer, epoch, best_loss, filepath):
    """
    保存模型checkpoint

    Args:
        model: 模型
        optimizer: 优化器
        epoch: 当前轮数
        best_loss: 最佳损失
        filepath: 保存路径
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_loss': best_loss,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    torch.save(checkpoint, filepath)
    print(f"模型已保存到: {filepath}")


def load_checkpoint(model, optimizer, filepath, device):
    """
    加载模型checkpoint

    Args:
        model: 模型
        optimizer: 优化器
        filepath: checkpoint路径
        device: 设备
    """
    if not os.path.exists(filepath):
        print(f"警告: checkpoint文件不存在: {filepath}")
        return 0, float('inf')

    checkpoint = torch.load(filepath, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    epoch = checkpoint.get('epoch', 0)
    best_loss = checkpoint.get('best_loss', float('inf'))

    print(f"已加载checkpoint: {filepath}")
    print(f"  训练轮数: {epoch}, 最佳损失: {best_loss:.4f}")

    return epoch, best_loss


# ==================== 训练曲线可视化 ====================

def plot_training_curves(train_losses, val_losses, train_ious, val_ious, save_path):
    """
    绘制训练曲线

    Args:
        train_losses: 训练损失列表
        val_losses: 验证损失列表
        train_ious: 训练IoU列表
        val_ious: 验证IoU列表
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # 损失曲线
    axes[0].plot(train_losses, label='Train Loss', linewidth=2)
    axes[0].plot(val_losses, label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # IoU曲线
    axes[1].plot(train_ious, label='Train IoU', linewidth=2)
    axes[1].plot(val_ious, label='Val IoU', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('IoU', fontsize=12)
    axes[1].set_title('Training and Validation IoU', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"训练曲线已保存到: {save_path}")


def plot_single_metric(values, title, ylabel, save_path):
    """
    绘制单个指标曲线

    Args:
        values: 指标值列表
        title: 图表标题
        ylabel: Y轴标签
        save_path: 保存路径
    """
    plt.figure(figsize=(10, 6))
    plt.plot(values, linewidth=2, color='#2E86AB')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


# ==================== 预测结果可视化 ====================

def visualize_predictions(images, masks, predictions, save_path=None, num_samples=4):
    """
    可视化预测结果（多类别）

    Args:
        images: 输入图像 [B, 1, H, W]
        masks: 真实标签 [B, H, W]，类别ID
        predictions: 预测结果 [B, C, H, W]，logits
        save_path: 保存路径（可选）
        num_samples: 显示样本数量
    """
    batch_size = min(num_samples, images.size(0))

    # 转换为numpy数组
    images = images[:batch_size].cpu().numpy()
    masks = masks[:batch_size].cpu().numpy()

    # 获取预测类别
    pred_labels = torch.argmax(predictions[:batch_size], dim=1).cpu().detach().numpy()

    # 定义类别颜色映射（支持最多8类）
    colors = np.array([
        [0, 0, 0],       # 类别0 (背景): 黑色
        [255, 0, 0],     # 类别1: 红色
        [0, 255, 0],     # 类别2: 绿色
        [0, 0, 255],     # 类别3: 蓝色
        [255, 255, 0],   # 类别4 (RPE): 黄色
        [255, 0, 255],   # 类别5 (脉络膜): 紫色
        [0, 255, 255],   # 类别6: 青色
        [128, 128, 128], # 类别7: 灰色
    ], dtype=np.uint8)

    fig, axes = plt.subplots(batch_size, 3, figsize=(12, 4 * batch_size))

    if batch_size == 1:
        axes = axes.reshape(1, -1)

    for i in range(batch_size):
        # 原始图像
        axes[i, 0].imshow(images[i, 0], cmap='gray')
        axes[i, 0].set_title('Input Image')
        axes[i, 0].axis('off')

        # 真实mask（彩色）
        mask_color = colors[masks[i]]
        axes[i, 1].imshow(mask_color)
        axes[i, 1].set_title('Ground Truth')
        axes[i, 1].axis('off')

        # 预测mask（彩色）
        pred_color = colors[pred_labels[i]]
        axes[i, 2].imshow(pred_color)
        axes[i, 2].set_title('Prediction')
        axes[i, 2].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"可视化结果已保存到: {save_path}")
    else:
        plt.show()

    plt.close()


# ==================== 其他工具函数 ====================

def get_lr(optimizer):
    """获取当前学习率"""
    for param_group in optimizer.param_groups:
        return param_group['lr']


def count_parameters(model):
    """统计模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_metrics(phase, loss, miou, dice, accuracy):
    """打印评估指标"""
    print(f"{phase} - Loss: {loss:.4f}, mIoU: {miou:.4f}, Dice: {dice:.4f}, Accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    print("工具函数模块测试...")

    # 测试损失函数（多类别）
    num_classes = 4
    pred = torch.randn(2, num_classes, 256, 256)  # [B, C, H, W]
    target = torch.randint(0, num_classes, (2, 256, 256))  # [B, H, W]

    dice_loss = MultiClassDiceLoss(num_classes=num_classes)
    combined_loss = CombinedLoss(num_classes=num_classes)

    print(f"MultiClass Dice Loss: {dice_loss(pred, target):.4f}")
    print(f"Combined Loss: {combined_loss(pred, target):.4f}")

    # 测试评估指标
    miou = calculate_miou(pred, target, num_classes=num_classes)
    dice = calculate_dice(pred, target, num_classes=num_classes)
    accuracy = calculate_accuracy(pred, target)

    print(f"mIoU: {miou:.4f}")
    print(f"Dice: {dice:.4f}")
    print(f"Accuracy: {accuracy:.4f}")

    print("\n工具函数测试完成!")
