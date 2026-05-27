"""
数据集加载模块 - OCT视网膜层面分割
支持加载OCTA500数据集的images和masks，6类视网膜层面分割
按7:1:2比例划分训练、验证和测试集
"""
import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from config import Config


class RetouchDataset(Dataset):
    """OCT视网膜分割数据集类，支持OCTA500"""

    def __init__(self, data_root, datasets, transform=None, cache_file=None):
        """
        Args:
            data_root: 数据根目录
            datasets: 数据集列表（OCTA500使用[""]表示直接在根目录下）
            transform: 数据变换（预留接口）
            cache_file: 预缓存的文件列表路径（加速大数据集加载）
        """
        self.data_root = data_root
        self.transform = transform
        self.image_paths = []
        self.mask_paths = []

        # 优先使用缓存文件列表（避免反复扫描大目录）
        if cache_file is None:
            cache_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'file_list_cache.txt')

        if os.path.exists(cache_file):
            with open(cache_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if '\t' in line:
                        img_path, mask_path = line.split('\t', 1)
                        self.image_paths.append(img_path)
                        self.mask_paths.append(mask_path)
            print(f"从缓存加载 {len(self.image_paths)} 张图像 ({cache_file})")
        else:
            # 无缓存时扫描目录
            for dataset_name in datasets:
                dataset_path = os.path.join(data_root, dataset_name) if dataset_name else data_root
                images_dir = os.path.join(dataset_path, "images")
                masks_dir = os.path.join(dataset_path, "masks")

                if not os.path.exists(images_dir) or not os.path.exists(masks_dir):
                    print(f"警告: 数据集路径不存在: {dataset_path}")
                    continue

                image_files = sorted([f for f in os.listdir(images_dir)
                                      if f.lower().endswith(('.png', '.bmp', '.jpg', '.jpeg', '.tif'))])

                skipped = 0
                for img_file in image_files:
                    img_path = os.path.join(images_dir, img_file)
                    mask_name = os.path.splitext(img_file)[0] + '.png'
                    mask_path = os.path.join(masks_dir, mask_name)
                    if not os.path.exists(mask_path):
                        mask_path = os.path.join(masks_dir, img_file)
                    if os.path.exists(mask_path) and os.path.getsize(img_path) > 0:
                        self.image_paths.append(img_path)
                        self.mask_paths.append(mask_path)
                    else:
                        skipped += 1

                if skipped > 0:
                    print(f"跳过 {skipped} 个无效文件")

            print(f"成功加载 {len(self.image_paths)} 张图像")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        """
        获取单个样本
        Returns:
            image: [1, H, W] 的tensor，归一化到[0, 1]
            mask: [H, W] 的tensor，类别标签{0, 1, 2, 3, 4, 5}
        """
        try:
            image = Image.open(self.image_paths[idx]).convert('L')
            mask = Image.open(self.mask_paths[idx]).convert('L')
        except Exception as e:
            print(f"警告: 无法读取 {self.image_paths[idx]}: {e}，使用空白图像替代")
            h, w = Config.IMAGE_SIZE if isinstance(Config.IMAGE_SIZE, tuple) else (Config.IMAGE_SIZE, Config.IMAGE_SIZE)
            image = Image.new('L', (w, h), 0)
            mask = Image.new('L', (w, h), 0)

        image = np.array(image, dtype=np.float32)
        mask = np.array(mask, dtype=np.uint8)

        # 归一化图像到[0, 1]
        image = image / 255.0

        # 将mask像素值转换为类别ID
        mask_converted = np.zeros_like(mask, dtype=np.int64)
        for pixel_val, class_id in Config.PIXEL_TO_CLASS.items():
            mask_converted[mask == pixel_val] = class_id

        image = torch.from_numpy(image).unsqueeze(0)  # [1, H, W]
        mask = torch.from_numpy(mask_converted)  # [H, W]

        return image, mask

    def get_sample_info(self, idx):
        """获取样本信息"""
        return {
            'image_path': self.image_paths[idx],
            'mask_path': self.mask_paths[idx]
        }


def create_dataloaders(config):
    """
    创建训练、验证和测试数据加载器（7:1:2划分）

    Returns:
        train_loader, val_loader, test_loader
    """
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

    print(f"数据集划分: 训练集 {train_size} 张, 验证集 {val_size} 张, 测试集 {test_size} 张")

    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE,
        shuffle=True, num_workers=config.NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE,
        shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.BATCH_SIZE,
        shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True
    )

    return train_loader, val_loader, test_loader


def test_dataset():
    """测试数据集加载"""
    print("测试数据集加载...")

    dataset = RetouchDataset(
        data_root=Config.DATA_ROOT,
        datasets=Config.DATASETS
    )

    print(f"数据集大小: {len(dataset)}")

    if len(dataset) > 0:
        image, mask = dataset[0]
        info = dataset.get_sample_info(0)

        print(f"\n样本信息:")
        print(f"图像路径: {info['image_path']}")
        print(f"Mask路径: {info['mask_path']}")
        print(f"图像shape: {image.shape}, dtype: {image.dtype}")
        print(f"Mask shape: {mask.shape}, dtype: {mask.dtype}")
        print(f"图像范围: [{image.min():.3f}, {image.max():.3f}]")
        print(f"Mask类别: {torch.unique(mask).tolist()}")
        for cls_id in torch.unique(mask):
            count = (mask == cls_id).sum().item()
            percent = count / mask.numel() * 100
            print(f"  类别{cls_id} ({Config.CLASS_NAMES[cls_id]}): {count} 像素 ({percent:.2f}%)")

    print("\n测试DataLoader...")
    train_loader, val_loader, test_loader = create_dataloaders(Config)

    for batch_idx, (images, masks) in enumerate(train_loader):
        print(f"批次 {batch_idx}: images {images.shape}, masks {masks.shape}")
        if batch_idx >= 2:
            break

    print("\n数据集测试完成!")


if __name__ == "__main__":
    test_dataset()
