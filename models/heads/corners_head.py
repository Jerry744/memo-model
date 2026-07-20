# ============================================================
# Corners Head: 4 个角点坐标（辅助监督）
# ============================================================

import torch
import torch.nn as nn


class CornersHead(nn.Module):
    """
    角点坐标输出头（辅助监督）

    输入: [B, C, H/4, W/4] (UNet 解码器输出)
    输出: [B, 8] (tl_x, tl_y, tr_x, tr_y, br_x, br_y, bl_x, bl_y)

    注意：此头为辅助监督，加速训练收敛。
    推理时角点主要从 Segmentation mask 的轮廓提取，
    此头的输出可作为 fallback 或 ensemble。
    """
    def __init__(self, in_channels: int, hidden_channels: int = 64, dropout: float = 0.2):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 8)
            # Sigmoid 在 loss 中处理（归一化坐标 [0,1]）
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, in_channels, H/4, W/4]
        Returns:
            corners: [B, 8] (归一化坐标，未经过 sigmoid)
        """
        x = self.pool(x)
        x = self.fc(x)
        return x


# ============================================================
# 测试
# ============================================================
if __name__ == "__main__":
    head = CornersHead(in_channels=256)
    dummy = torch.randn(2, 256, 64, 64)
    out = head(dummy)
    print(f"CornersHead output: {out.shape}")  # [2, 8]
    probs = torch.sigmoid(out)
    print(f"Corner coordinates (after sigmoid):")
    labels = ["tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y"]
    for i, label in enumerate(labels):
        print(f"  {label}: {probs[0, i]:.4f}")
