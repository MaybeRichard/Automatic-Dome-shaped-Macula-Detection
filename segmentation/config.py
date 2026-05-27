"""
配置文件 - OCT视网膜病灶分割项目
包含所有超参数、路径和训练配置
"""
import os

class Config:
    # 数据路径配置
    DATA_ROOT = "/mnt/new/OCT Retinal B-scan数据集汇总/OCTA500"
    DATASETS = [""]  # OCTA500只有一个顶层目录，images/masks直接在DATA_ROOT下

    # 项目路径
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
    LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
    RESULT_DIR = os.path.join(PROJECT_ROOT, "results")

    # 图像配置
    IMAGE_SIZE = (640, 400)  # OCTA500原始尺寸：高640×宽400
    IN_CHANNELS = 1   # 灰度图
    OUT_CHANNELS = 6  # 6分类分割（背景 + 5层视网膜结构）
    NUM_CLASSES = 6   # 类别数量

    # 类别映射：像素值 -> 类别ID
    # OCTA500视网膜层面分割：从上到下依次为不同层面区域
    PIXEL_TO_CLASS = {0: 0, 50: 1, 100: 2, 150: 3, 200: 4, 250: 5}
    CLASS_TO_PIXEL = {0: 0, 1: 50, 2: 100, 3: 150, 4: 200, 5: 250}
    CLASS_NAMES = ['Background', 'ILM', 'L-IPL', 'IS/OS', 'U-RPE', 'BM']

    # 训练配置
    BATCH_SIZE = 8
    NUM_EPOCHS = 100
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5

    # 数据划分（7:1:2）
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.1
    TEST_RATIO = 0.2
    RANDOM_SEED = 42

    # 模型配置
    UNET_FEATURES = [64, 128, 256, 512]  # UNet各层特征数

    # 训练策略
    EARLY_STOP_PATIENCE = 15  # 早停轮数
    LR_SCHEDULER_PATIENCE = 5  # 学习率调整轮数
    LR_SCHEDULER_FACTOR = 0.5  # 学习率衰减因子

    # 损失函数权重（多分类）
    CE_WEIGHT = 0.5       # CrossEntropy Loss权重
    DICE_WEIGHT = 0.5     # Dice Loss权重

    # 设备配置
    DEVICE = "cuda:0"  # 如果没有GPU会自动切换到CPU
    NUM_WORKERS = 4  # DataLoader工作进程数

    # 保存配置
    SAVE_BEST_ONLY = True  # 只保存最佳模型
    SAVE_FREQ = 999  # 不做周期性保存，只保存best

    @classmethod
    def create_dirs(cls):
        """创建必要的目录"""
        os.makedirs(cls.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(cls.LOG_DIR, exist_ok=True)
        os.makedirs(cls.RESULT_DIR, exist_ok=True)
        os.makedirs(os.path.join(cls.RESULT_DIR, "predictions"), exist_ok=True)

    @classmethod
    def print_config(cls):
        """打印配置信息"""
        print("=" * 60)
        print("配置信息:")
        print("=" * 60)
        print(f"数据根目录: {cls.DATA_ROOT}")
        print(f"使用数据集: {', '.join(cls.DATASETS)}")
        print(f"图像尺寸: {cls.IMAGE_SIZE}x{cls.IMAGE_SIZE}")
        print(f"类别数量: {cls.NUM_CLASSES} ({', '.join(cls.CLASS_NAMES)})")
        print(f"批次大小: {cls.BATCH_SIZE}")
        print(f"训练轮数: {cls.NUM_EPOCHS}")
        print(f"学习率: {cls.LEARNING_RATE}")
        print(f"设备: {cls.DEVICE}")
        print("=" * 60)
