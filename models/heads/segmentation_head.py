# ============================================================
# Segmentation Head: 白板分割 mask
# ============================================================

import torch
import torch.nn as nn


class SegmentationHead(nn.Module):
    """
    白板分割输出头

    输入: [B, C, H/4, W/4] (UNet 解码器输出)
    输出: [B, 1, H/4, W/4] (sigmoid 后 = 白板像素概率)

    推理后处理:
      1. 阈值化 → 二值 mask
      2. cv2.findContours → 提取轮廓
      3. 轮廓近似为 4 个顶点 → 角点坐标
    """
    def __init__(self, in_channels: int, hidden_channels: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1)
            # Sigmoid 在 loss 中处理
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, in_channels, H/4, W/4]
        Returns:
            logits: [B, 1, H/4, W/4]
        """
        return self.conv(x)


# ============================================================
# 测试
# ============================================================
if __name__ == "__main__":
    head = SegmentationHead(in_channels=256)
    dummy = torch.randn(2, 256, 64, 64)
    out = head(dummy)
    print(f"SegmentationHead output: {out.shape}")  # [2, 1, 64, 64]
    print(f"Probabilities (after sigmoid): min={torch.sigmoid(out).min():.4f}, max={torch.sigmoid(out).max():.4f}")
