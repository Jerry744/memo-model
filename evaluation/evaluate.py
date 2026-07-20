# ============================================================
# 评估脚本
# memo-model-v2
# ============================================================

import os
import json
import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import yaml

from models.mobilenetv3_unet import MobileNetV3UNet
from training.dataset import CornerDataset
from training.losses import MultiTaskLoss


# ============================================================
# 评估指标
# ============================================================
def compute_corner_error(pred_corners: np.ndarray, gt_corners: np.ndarray) -> float:
    """
    计算角点定位误差（MSE）
    
    Args:
        pred_corners: [B, 8] 预测角点（归一化坐标）
        gt_corners: [B, 8] 真实角点（归一化坐标）
    
    Returns:
        mse: 平均 MSE
    """
    mse = np.mean((pred_corners - gt_corners) ** 2)
    return mse


def compute_presence_accuracy(pred_presence: np.ndarray, gt_presence: np.ndarray) -> float:
    """
    计算产品存在性准确率
    
    Args:
        pred_presence: [B, 1] 预测概率
        gt_presence: [B, 1] 真实标签（0/1）
    
    Returns:
        accuracy: 准确率
    """
    pred_labels = (pred_presence > 0.5).astype(int)
    accuracy = np.mean(pred_labels == gt_presence)
    return accuracy


# ============================================================
# 评估主函数
# ============================================================
def evaluate(config: Dict, checkpoint_path: str):
    """
    评估模型
    
    Args:
        config: 配置字典
        checkpoint_path: 模型检查点路径
    """
    # --- 设备 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Evaluate] Using device: {device}")
    
    # --- 加载模型 ---
    model = MobileNetV3UNet(
        backbone=config["model"]["backbone"],
        pretrained=False
    ).to(device)
    
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    print(f"[Evaluate] Loaded checkpoint: {checkpoint_path}")
    
    # --- 数据集 ---
    annotations_path = os.path.join(config["data"]["annotations_dir"], "test.json")
    test_dataset = CornerDataset(
        images_dir=config["data"]["images_dir"],
        annotations_path=annotations_path,
        img_size=config["eval"]["img_size"],
        augment=False
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["eval"]["batch_size"],
        shuffle=False,
        num_workers=0
    )
    
    # --- 评估 ---
    all_corners_pred = []
    all_corners_gt = []
    all_presence_pred = []
    all_presence_gt = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            images = batch["image"].to(device)
            corners_gt = batch["corners"].numpy()
            presence_gt = batch["presence"].numpy()
            
            # 推理
            outputs = model(images)
            
            # 解析预测结果
            # TODO: 从 heatmap 提取角点坐标（取峰值）
            corners_pred = outputs["offset"].cpu().numpy()  # 临时：直接用 offset 作为预测
            presence_pred = outputs["presence"].cpu().numpy()
            
            all_corners_pred.append(corners_pred)
            all_corners_gt.append(corners_gt)
            all_presence_pred.append(presence_pred)
            all_presence_gt.append(presence_gt)
    
    # --- 计算指标 ---
    all_corners_pred = np.concatenate(all_corners_pred, axis=0)
    all_corners_gt = np.concatenate(all_corners_gt, axis=0)
    all_presence_pred = np.concatenate(all_presence_pred, axis=0)
    all_presence_gt = np.concatenate(all_presence_gt, axis=0)
    
    corner_mse = compute_corner_error(all_corners_pred, all_corners_gt)
    presence_acc = compute_presence_accuracy(all_presence_pred, all_presence_gt)
    
    print("\n" + "="*50)
    print("Evaluation Results:")
    print(f"  Corner MSE: {corner_mse:.6f}")
    print(f"  Presence Accuracy: {presence_acc*100:.2f}%")
    print("="*50)
    
    # --- 可视化（可选）---
    if config["eval"]["visualize_results"]:
        # TODO: 实现结果可视化
        print("[Evaluate] Visualization not yet implemented.")


# ============================================================
# 主入口
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate memo-model-v2")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint (overrides config)")
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    # 检查点路径
    checkpoint_path = args.checkpoint or config["eval"]["checkpoint"]
    
    # 开始评估
    evaluate(config, checkpoint_path)
