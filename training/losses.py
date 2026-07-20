# ============================================================
# 多任务损失函数
# memo-model-v2
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


# ============================================================
# Heatmap Loss
# ============================================================
class HeatmapLoss(nn.Module):
    """
    Corner Heatmap 损失函数
    
    支持两种模式：
    1. MSE Loss：直接计算预测 heatmap 与目标 heatmap 的 MSE
    2. Focal Loss：参考 CornerNet，对难点加权
    """
    def __init__(self, loss_type: str = "mse"):
        super().__init__()
        self.loss_type = loss_type
        if loss_type == "mse":
            self.loss_fn = nn.MSELoss()
        elif loss_type == "focal":
            # TODO: 实现 Focal Loss for heatmap
            self.loss_fn = self._focal_loss
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: [B, 4, H, W] 预测 heatmap
            target: [B, 4, H, W] 目标 heatmap（Gaussian）
        Returns:
            loss: scalar
        """
        return self.loss_fn(pred, target)
    
    def _focal_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Focal Loss for heatmap（参考 CornerNet）"""
        # TODO: 实现
        raise NotImplementedError()


# ============================================================
# Presence Loss
# ============================================================
class PresenceLoss(nn.Module):
    """
    产品存在性损失函数
    
    使用 BCEWithLogitsLoss（自动处理 sigmoid）
    """
    def __init__(self, pos_weight: float = 1.0):
        super().__init__()
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: [B, 1] 未经过 sigmoid 的预测
            target: [B, 1] 目标（0 或 1）
        Returns:
            loss: scalar
        """
        return self.loss_fn(pred, target)


class OrientationLoss(nn.Module):
    """
    产品朝向损失函数（横/纵二分类）

    使用 BCEWithLogitsLoss。
    横 (horizontal) = 0, 纵 (vertical) = 1
    """
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: [B, 1] 未经过 sigmoid 的预测
            target: [B, 1] 目标（0 或 1）
        Returns:
            loss: scalar
        """
        return self.loss_fn(pred, target)


# ============================================================
# Offset Loss
# ============================================================
class OffsetLoss(nn.Module):
    """
    角点偏移量损失函数
    
    仅对正样本（有产品的图像）计算 L1 损失
    """
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.L1Loss()
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor, 
               presence: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: [B, 8] 预测偏移量
            target: [B, 8] 目标偏移量
            presence: [B, 1] 产品存在性（用于 mask）
        Returns:
            loss: scalar（仅计算 presence=1 的样本）
        """
        mask = (presence > 0.5).squeeze(-1)  # [B]
        if mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device)
        
        return self.loss_fn(pred[mask], target[mask])


# ============================================================
# 多任务损失（加权求和）
# ============================================================
class MultiTaskLoss(nn.Module):
    """
    多任务损失函数：加权平均三个输出头的损失
    
    Loss = w1 * heatmap_loss + w2 * presence_loss + w3 * offset_loss
    
    支持两种加权方式：
    1. 固定权重（手动设置）
    2. 不确定性加权（Uncertainty Weighting，自动学习）
    """
    def __init__(
        self,
        heatmap_weight: float = 1.0,
        presence_weight: float = 0.5,
        offset_weight: float = 0.1,
        orientation_weight: float = 0.3,
        uncertainty_weighting: bool = False
    ):
        super().__init__()
        self.heatmap_weight = heatmap_weight
        self.presence_weight = presence_weight
        self.offset_weight = offset_weight
        self.orientation_weight = orientation_weight
        self.uncertainty_weighting = uncertainty_weighting

        # 不确定性加权：学习 log variance 参数
        if uncertainty_weighting:
            self.log_var_heatmap = nn.Parameter(torch.zeros(1))
            self.log_var_presence = nn.Parameter(torch.zeros(1))
            self.log_var_offset = nn.Parameter(torch.zeros(1))
            self.log_var_orientation = nn.Parameter(torch.zeros(1))

        # 损失函数
        self.heatmap_loss_fn = HeatmapLoss(loss_type="mse")
        self.presence_loss_fn = PresenceLoss()
        self.offset_loss_fn = OffsetLoss()
        self.orientation_loss_fn = OrientationLoss()
    
    def forward(self, outputs: Dict[str, torch.Tensor],
                targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Args:
            outputs: 模型输出 {"heatmap", "presence", "offset", "orientation"}
            targets: 目标 {"heatmap", "presence", "corners", "orientation"}
        Returns:
            dict 包含 total_loss 和各分项 loss
        """
        # 计算各分项损失
        heatmap_loss = self.heatmap_loss_fn(outputs["heatmap"], targets["heatmap"])
        presence_loss = self.presence_loss_fn(outputs["presence"], targets["presence"])
        offset_loss = self.offset_loss_fn(
            outputs["offset"],
            targets["corners"],  # TODO: 需要转换为 offset 目标
            targets["presence"]
        )

        # 朝向损失（可选，targets 中有 orientation 时才计算）
        orientation_loss = torch.tensor(0.0, device=heatmap_loss.device)
        if "orientation" in targets and "orientation" in outputs:
            orientation_loss = self.orientation_loss_fn(
                outputs["orientation"], targets["orientation"]
            )

        # 加权
        if self.uncertainty_weighting:
            # Uncertainty Weighting (Kendall et al., 2018)
            heatmap_loss = torch.exp(-self.log_var_heatmap) * heatmap_loss + self.log_var_heatmap
            presence_loss = torch.exp(-self.log_var_presence) * presence_loss + self.log_var_presence
            offset_loss = torch.exp(-self.log_var_offset) * offset_loss + self.log_var_offset
            orientation_loss = torch.exp(-self.log_var_orientation) * orientation_loss + self.log_var_orientation
        else:
            heatmap_loss *= self.heatmap_weight
            presence_loss *= self.presence_weight
            offset_loss *= self.offset_weight
            orientation_loss *= self.orientation_weight

        total_loss = heatmap_loss + presence_loss + offset_loss + orientation_loss

        return {
            "total_loss": total_loss,
            "heatmap_loss": heatmap_loss.detach(),
            "presence_loss": presence_loss.detach(),
            "offset_loss": offset_loss.detach(),
            "orientation_loss": orientation_loss.detach()
        }


# ============================================================
# 测试
# ============================================================
if __name__ == "__main__":
    # 测试损失函数
    batch_size = 2
    heatmap_size = 64
    
    outputs = {
        "heatmap": torch.rand(batch_size, 4, heatmap_size, heatmap_size),
        "presence": torch.rand(batch_size, 1),
        "offset": torch.rand(batch_size, 8) * 0.1
    }
    targets = {
        "heatmap": torch.rand(batch_size, 4, heatmap_size, heatmap_size),
        "presence": torch.randint(0, 2, (batch_size, 1)).float(),
        "corners": torch.rand(batch_size, 8)
    }
    
    criterion = MultiTaskLoss()
    losses = criterion(outputs, targets)
    
    print("Losses:")
    for k, v in losses.items():
        print(f"  {k}: {v.item():.4f}")
