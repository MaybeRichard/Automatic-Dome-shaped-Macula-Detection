"""
UNet网络架构 - OCT视网膜病灶分割
标准UNet实现：编码器-解码器结构 + 跳跃连接
"""
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """双卷积块：Conv -> BN -> ReLU -> Conv -> BN -> ReLU"""

    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """下采样块：MaxPool -> DoubleConv"""

    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """上采样块：UpConv -> Concat -> DoubleConv"""

    def __init__(self, in_channels, out_channels):
        super(Up, self).__init__()
        # 使用转置卷积进行上采样
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        """
        Args:
            x1: 来自解码器的特征图（需要上采样）
            x2: 来自编码器的跳跃连接特征图
        """
        x1 = self.up(x1)

        # 如果尺寸不匹配，进行padding（处理图像尺寸不是2的幂次的情况）
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = nn.functional.pad(x1, [diffX // 2, diffX - diffX // 2,
                                     diffY // 2, diffY - diffY // 2])

        # 沿通道维度拼接
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """UNet主网络"""

    def __init__(self, in_channels=1, out_channels=1, features=[64, 128, 256, 512]):
        """
        Args:
            in_channels: 输入通道数（灰度图=1）
            out_channels: 输出通道数（二分类=1）
            features: 各层特征通道数列表
        """
        super(UNet, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.features = features

        # 编码器部分
        self.inc = DoubleConv(in_channels, features[0])  # 初始卷积
        self.down1 = Down(features[0], features[1])
        self.down2 = Down(features[1], features[2])
        self.down3 = Down(features[2], features[3])

        # 瓶颈层
        self.down4 = Down(features[3], features[3] * 2)

        # 解码器部分
        self.up1 = Up(features[3] * 2, features[3])
        self.up2 = Up(features[3], features[2])
        self.up3 = Up(features[2], features[1])
        self.up4 = Up(features[1], features[0])

        # 输出层
        self.outc = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        """
        前向传播
        Args:
            x: 输入图像 [B, 1, H, W]
        Returns:
            输出分割图 [B, 1, H, W]
        """
        # 编码器
        x1 = self.inc(x)      # [B, 64, H, W]
        x2 = self.down1(x1)   # [B, 128, H/2, W/2]
        x3 = self.down2(x2)   # [B, 256, H/4, W/4]
        x4 = self.down3(x3)   # [B, 512, H/8, W/8]

        # 瓶颈
        x5 = self.down4(x4)   # [B, 1024, H/16, W/16]

        # 解码器（带跳跃连接）
        x = self.up1(x5, x4)  # [B, 512, H/8, W/8]
        x = self.up2(x, x3)   # [B, 256, H/4, W/4]
        x = self.up3(x, x2)   # [B, 128, H/2, W/2]
        x = self.up4(x, x1)   # [B, 64, H, W]

        # 输出
        logits = self.outc(x) # [B, 1, H, W]

        return logits

    def get_num_params(self):
        """计算模型参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def test_model():
    """测试模型"""
    print("测试UNet模型...")

    # 创建模型
    model = UNet(in_channels=1, out_channels=1, features=[64, 128, 256, 512])

    # 打印模型信息
    print(f"\n模型参数量: {model.get_num_params():,}")

    # 测试前向传播
    x = torch.randn(2, 1, 512, 512)  # 批次大小2, 灰度图, 512x512
    print(f"\n输入shape: {x.shape}")

    with torch.no_grad():
        output = model(x)

    print(f"输出shape: {output.shape}")
    print(f"输出范围: [{output.min():.3f}, {output.max():.3f}]")

    # 计算模型大小（MB）
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    size_mb = (param_size + buffer_size) / 1024 / 1024

    print(f"模型大小: {size_mb:.2f} MB")
    print("\n模型测试完成!")


if __name__ == "__main__":
    test_model()
