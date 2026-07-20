# ============================================================
# memo-model-v2 主模型架构
# MobileNetV3 + UNet 中间层特征融合
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# ============================================================
# UNet 解码器模块
# ============================================================
class UpBlock(nn.Module):
    """UNet 上采样块：转置卷积 + Skip Connection + 双卷积"""
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # 拼接 skip connection
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x


# ============================================================
# MobileNetV3 + UNet 主模型
# ============================================================
class MobileNetV3UNet(nn.Module):
    """
    主模型：MobileNetV3 骨干 + UNet 解码器 + 多输出头
    
    输入: [B, 3, H, W] (动态尺寸，推荐 256×256)
    输出: Dict[str, Tensor] = {
        "heatmap": [B, 4, H/4, H/4],  # 4 角点 heatmap
        "presence": [B, 1],                # 产品存在性
        "offset": [B, 8]                  # 角点偏移量
    }
    """
    def __init__(
        self,
        backbone: str = "mobilenetv3_large_100",
        pretrained: bool = True,
        unet_decoder_channels: list = [256, 128, 64, 32],
        heatmap_channels: int = 4,
        presence_hidden: int = 64,
        offset_channels: int = 8
    ):
        super().__init__()
        
        # --- 1. 加载 MobileNetV3 骨干 ---
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            features_only=True  # 返回多尺度特征（不接分类头）
        )
        
        # MobileNetV3-Large 特征通道数（timm 默认）
        # Stage 1: [B, 16,  H/2,  W/2]
        # Stage 2: [B, 24,  H/4,  W/4]
        # Stage 3: [B, 40,  H/8,  W/8]
        # Stage 4: [B, 80,  H/16, W/16]
        # Stage 5: [B, 160, H/32, W/32]
        self.feature_info = self.backbone.feature_info.channels()
        print(f"[MobileNetV3UNet] Feature channels: {self.feature_info}")
        
        # --- 2. UNet 解码器 ---
        # 从最深层（Stage 5）开始上采样
        decoder_in = self.feature_info[-1]  # 160 (for mobilenetv3_large)
        self.up_blocks = nn.ModuleList()
        
        for i, out_ch in enumerate(unet_decoder_channels):
            skip_ch = self.feature_info[-(i+2)] if i < len(self.feature_info)-1 else 0
            self.up_blocks.append(UpBlock(decoder_in, skip_ch, out_ch))
            decoder_in = out_ch
        
        self.decoder_out_channels = unet_decoder_channels[-1]  # 32
        
        # --- 3. 多输出头 ---
        # Head 1: Corner Heatmap
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(self.decoder_out_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, heatmap_channels, kernel_size=1)
        )
        
        # Head 2: Product Presence
        self.presence_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.decoder_out_channels, presence_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(presence_hidden, 1)
        )
        
        # Head 3: Corner Offset
        self.offset_head = nn.Sequential(
            nn.Conv2d(self.decoder_out_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, offset_channels)
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: [B, 3, H, W] 输入图像
        
        Returns:
            dict 包含三个输出头的结果
        """
        # --- 提取多尺度特征 ---
        features = self.backbone(x)  # List[Tensor]，共 5 个尺度
        # features[0]: Stage 1 [B, 16,  H/2,  W/2]
        # features[4]: Stage 5 [B, 160, H/32, W/32]
        
        # --- UNet 解码 ---
        x = features[-1]  # 从最深层开始
        for i, up_block in enumerate(self.up_blocks):
            skip = features[-(i+2)] if i < len(features)-1 else None
            x = up_block(x, skip)
        
        # x: [B, 32, H/4, W/4] (假设 4 级解码器)
        
        # --- 多输出头 ---
        heatmap = torch.sigmoid(self.heatmap_head(x))  # [B, 4, H/4, W/4]
        presence = torch.sigmoid(self.presence_head(x))  # [B, 1]
        offset = self.offset_head(x)  # [B, 8]
        
        return {
            "heatmap": heatmap,
            "presence": presence,
            "offset": offset
        }


# ============================================================
# 测试代码
# ============================================================
if __name__ == "__main__":
    # 创建模型
    model = MobileNetV3UNet(backbone="mobilenetv3_large_100", pretrained=False)
    print(f"Model created. Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 测试前向传播
    dummy_input = torch.randn(2, 3, 256, 256)
    outputs = model(dummy_input)
    
    print("\nOutput shapes:")
    for k, v in outputs.items():
        print(f"  {k}: {v.shape}")
    
    # 预期输出：
    # heatmap: [2, 4, 64, 64]  (256/4 = 64)
    # presence: [2, 1]
    # offset: [2, 8]
