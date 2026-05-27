"""
训练脚本 - OCT视网膜层面分割（支持DDP双卡并行训练）
使用torchrun启动：torchrun --nproc_per_node=2 train.py
也支持单卡：python train.py
"""
import os
import torch
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import numpy as np

from config import Config
from dataset import RetouchDataset
from model import UNet
from utils import (
    CombinedLoss,
    calculate_miou,
    calculate_dice,
    calculate_accuracy,
    save_checkpoint,
    load_checkpoint,
    plot_training_curves,
    get_lr,
    print_metrics,
    visualize_predictions
)


def is_main_process():
    """判断是否为主进程"""
    return not dist.is_initialized() or dist.get_rank() == 0


def setup_ddp():
    """初始化DDP环境，返回local_rank"""
    if 'RANK' in os.environ:
        dist.init_process_group(backend='nccl')
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        return local_rank, True
    return 0, False


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def create_ddp_dataloaders(config, use_ddp=False):
    """创建支持DDP的数据加载器（7:1:2划分）"""
    full_dataset = RetouchDataset(
        data_root=config.DATA_ROOT,
        datasets=config.DATASETS
    )

    total_size = len(full_dataset)
    train_size = int(total_size * config.TRAIN_RATIO)
    val_size = int(total_size * config.VAL_RATIO)
    test_size = total_size - train_size - val_size

    torch.manual_seed(config.RANDOM_SEED)
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size]
    )

    if is_main_process():
        print(f"数据集划分: 训练集 {train_size} 张, 验证集 {val_size} 张, 测试集 {test_size} 张")

    train_sampler = DistributedSampler(train_dataset) if use_ddp else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if use_ddp else None

    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE,
        shuffle=(train_sampler is None), sampler=train_sampler,
        num_workers=config.NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE,
        shuffle=False, sampler=val_sampler,
        num_workers=config.NUM_WORKERS, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.BATCH_SIZE,
        shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True
    )

    return train_loader, val_loader, test_loader, train_sampler


class Trainer:
    """训练器类（支持DDP）"""

    def __init__(self, config, local_rank=0, use_ddp=False, resume_path=None):
        self.config = config
        self.use_ddp = use_ddp
        self.local_rank = local_rank
        self.resume_path = resume_path
        self.device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')

        if is_main_process():
            print(f"使用设备: {self.device}")
            if use_ddp:
                print(f"DDP模式: {dist.get_world_size()} 卡并行")
            config.create_dirs()

        # 加载数据
        if is_main_process():
            print("\n加载数据集...")
        self.train_loader, self.val_loader, self.test_loader, self.train_sampler = \
            create_ddp_dataloaders(config, use_ddp)

        # 创建模型
        if is_main_process():
            print("\n创建模型...")
        self.model = UNet(
            in_channels=config.IN_CHANNELS,
            out_channels=config.OUT_CHANNELS,
            features=config.UNET_FEATURES
        ).to(self.device)

        if use_ddp:
            self.model = DDP(self.model, device_ids=[local_rank])

        if is_main_process():
            raw_model = self.model.module if use_ddp else self.model
            print(f"模型参数量: {raw_model.get_num_params():,}")

        # 损失函数
        self.criterion = CombinedLoss(
            num_classes=config.NUM_CLASSES,
            ce_weight=config.CE_WEIGHT,
            dice_weight=config.DICE_WEIGHT
        )

        # 优化器
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )

        # 学习率调度器
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, mode='min',
            factor=config.LR_SCHEDULER_FACTOR,
            patience=config.LR_SCHEDULER_PATIENCE,
        )

        # 训练状态
        self.start_epoch = 0
        self.best_val_loss = float('inf')
        self.early_stop_counter = 0

        # 从checkpoint恢复训练
        if resume_path is not None:
            if is_main_process():
                print(f"\n从checkpoint恢复训练: {resume_path}")
            raw_model = self.model.module if use_ddp else self.model
            self.start_epoch, self.best_val_loss = load_checkpoint(
                raw_model, self.optimizer, resume_path, self.device)
            if is_main_process():
                print(f"  从epoch {self.start_epoch} 继续，best_loss={self.best_val_loss:.4f}")

        # 记录训练历史
        self.train_losses = []
        self.val_losses = []
        self.train_ious = []
        self.val_ious = []
        self.train_dices = []
        self.val_dices = []

    def train_one_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        total_miou = 0
        total_dice = 0
        total_accuracy = 0

        if self.train_sampler is not None:
            self.train_sampler.set_epoch(epoch)

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.config.NUM_EPOCHS} [Train]",
                    disable=not is_main_process())

        for batch_idx, (images, masks) in enumerate(pbar):
            images = images.to(self.device)
            masks = masks.to(self.device)

            outputs = self.model(images)
            loss = self.criterion(outputs, masks)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            miou = calculate_miou(outputs, masks, num_classes=self.config.NUM_CLASSES)
            dice = calculate_dice(outputs, masks, num_classes=self.config.NUM_CLASSES)
            accuracy = calculate_accuracy(outputs, masks)

            total_loss += loss.item()
            total_miou += miou
            total_dice += dice
            total_accuracy += accuracy

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'miou': f'{miou:.4f}',
                'dice': f'{dice:.4f}'
            })

        num_batches = len(self.train_loader)
        return total_loss / num_batches, total_miou / num_batches, \
               total_dice / num_batches, total_accuracy / num_batches

    def validate(self, epoch):
        """验证"""
        self.model.eval()
        total_loss = 0
        total_miou = 0
        total_dice = 0
        total_accuracy = 0

        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch}/{self.config.NUM_EPOCHS} [Val]  ",
                    disable=not is_main_process())

        with torch.no_grad():
            for batch_idx, (images, masks) in enumerate(pbar):
                images = images.to(self.device)
                masks = masks.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, masks)

                miou = calculate_miou(outputs, masks, num_classes=self.config.NUM_CLASSES)
                dice = calculate_dice(outputs, masks, num_classes=self.config.NUM_CLASSES)
                accuracy = calculate_accuracy(outputs, masks)

                total_loss += loss.item()
                total_miou += miou
                total_dice += dice
                total_accuracy += accuracy

                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'miou': f'{miou:.4f}',
                    'dice': f'{dice:.4f}'
                })

                # 可视化（仅主进程）
                if batch_idx == 0 and is_main_process() and (epoch == 1 or epoch % 2 == 0):
                    vis_path = os.path.join(self.config.LOG_DIR, f'val_vis_epoch_{epoch}.png')
                    visualize_predictions(images, masks, outputs, vis_path, num_samples=4)

        num_batches = len(self.val_loader)
        return total_loss / num_batches, total_miou / num_batches, \
               total_dice / num_batches, total_accuracy / num_batches

    def train(self):
        """完整训练流程"""
        if is_main_process():
            print("\n" + "=" * 60)
            print("开始训练...")
            print("=" * 60)

        for epoch in range(self.start_epoch + 1, self.config.NUM_EPOCHS + 1):
            if is_main_process():
                print(f"\nEpoch {epoch}/{self.config.NUM_EPOCHS}")
                print(f"当前学习率: {get_lr(self.optimizer):.6f}")

            train_loss, train_miou, train_dice, train_accuracy = self.train_one_epoch(epoch)
            val_loss, val_miou, val_dice, val_accuracy = self.validate(epoch)

            if is_main_process():
                self.train_losses.append(train_loss)
                self.train_ious.append(train_miou)
                self.train_dices.append(train_dice)
                self.val_losses.append(val_loss)
                self.val_ious.append(val_miou)
                self.val_dices.append(val_dice)

                print_metrics("Train", train_loss, train_miou, train_dice, train_accuracy)
                print_metrics("Val  ", val_loss, val_miou, val_dice, val_accuracy)

            self.scheduler.step(val_loss)

            # 保存最佳模型（仅主进程）
            if is_main_process():
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.early_stop_counter = 0

                    raw_model = self.model.module if self.use_ddp else self.model
                    best_model_path = os.path.join(self.config.CHECKPOINT_DIR, 'best_model.pth')
                    save_checkpoint(raw_model, self.optimizer, epoch, self.best_val_loss, best_model_path)
                    print(f"最佳模型已更新 (Val Loss: {val_loss:.4f})")
                else:
                    self.early_stop_counter += 1

                if self.early_stop_counter >= self.config.EARLY_STOP_PATIENCE:
                    print(f"\n早停触发！验证损失已经 {self.config.EARLY_STOP_PATIENCE} 个epoch没有改善。")
                    break

            # 同步早停信号（DDP模式下所有进程需要同时停止）
            if self.use_ddp:
                stop_tensor = torch.tensor([1 if self.early_stop_counter >= self.config.EARLY_STOP_PATIENCE else 0],
                                           device=self.device)
                dist.broadcast(stop_tensor, src=0)
                if stop_tensor.item() == 1:
                    break

        # 训练结束
        if is_main_process():
            print("\n" + "=" * 60)
            print("训练完成!")
            print("=" * 60)

            curves_path = os.path.join(self.config.LOG_DIR, 'training_curves.png')
            plot_training_curves(self.train_losses, self.val_losses,
                               self.train_ious, self.val_ious, curves_path)

            print(f"\n最佳验证损失: {self.best_val_loss:.4f}")
            print(f"模型已保存到: {self.config.CHECKPOINT_DIR}")
            print(f"训练曲线已保存到: {curves_path}")


def main():
    """主函数"""
    import argparse
    parser = argparse.ArgumentParser(description='UNet视网膜层分割训练')
    parser.add_argument('--resume', type=str, default=None,
                        help='从checkpoint恢复训练（路径，如 checkpoints/best_model.pth）')
    args, _ = parser.parse_known_args()  # parse_known_args兼容torchrun注入的参数

    local_rank, use_ddp = setup_ddp()

    if is_main_process():
        Config.print_config()

    trainer = Trainer(Config, local_rank=local_rank, use_ddp=use_ddp,
                      resume_path=args.resume)
    trainer.train()

    cleanup_ddp()


if __name__ == "__main__":
    main()


'''
# DDP双卡训练（从头）
torchrun --nproc_per_node=2 train.py

# 单卡训练（从头）
python train.py

# 从checkpoint继续训练（单卡）
python train.py --resume checkpoints/best_model.pth

# 从checkpoint继续训练（DDP双卡）
torchrun --nproc_per_node=2 train.py --resume checkpoints/best_model.pth
'''
