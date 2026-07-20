# ============================================================
# Global Heads: Product Presence + Image Clarity
# 共享 Backbone GAP 特征，零额外推理开销
# ============================================================

import torch
import torch.nn as nn


class GlobalHead(nn.Module):
    """
    通用全局分类头（GAP → FC → sigmoid）

    用于 Product Presence 和 Image Clarity 两个全局任务，
    共享 Backbone 的 Global Average Pooling 特征。
    """
    def __init__(self, in_channels: int, hidden_channels: int = 64, dropout: float = 0.3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1)
            # Sigmoid 在 loss 中处理（BCEWithLogitsLoss）
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, in_channels, H, W] (backbone 最后一层特征)
        Returns:
            logits: [B, 1] (未经过 sigmoid)
        """
        x = self.pool(x)
        x = self.fc(x)
        return x


class PresenceHead(GlobalHead):
    """
    产品存在性判断
    - 有 polygon → target = 1
    - 无 polygon → target = 0
    - 推理时: sigmoid(output) < 0.5 → 跳过 Segmentation / Corners
    """
    pass


class ClarityHead(GlobalHead):
    """
    图像清晰度判断（能否按快门）
    - clear → target = 1
    - blurry → target = 0
    - 推理时: sigmoid(output) < 0.5 → 直接返回「模糊，不可按快门」，跳过所有后续推理
    """
    pass


# ============================================================
# 测试
# ============================================================
if __name__ == "__main__":
    backbone_channels = 960  # MobileNetV3-Large 最后一个 stage 的输出通道

    presence = PresenceHead(in_channels=backbone_channels)
    clarity = ClarityHead(in_channels=backbone_channels)

    dummy = torch.randn(4, backbone_channels, 8, 8)

    p_out = presence(dummy)
    c_out = clarity(dummy)

    print(f"Presence logits: {p_out.shape}  probs: {torch.sigmoid(p_out).squeeze()}")
    print(f"Clarity  logits: {c_out.shape}  probs: {torch.sigmoid(c_out).squeeze()}")
