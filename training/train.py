# ============================================================
# 训练脚本
# memo-model-v2
# ============================================================

import os
import json
import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

# 导入项目和模型
from models.mobilenetv3_unet import MobileNetV3UNet
from training.dataset import CornerDataset, split_dataset
from training.losses import MultiTaskLoss


# ============================================================
# 训练主函数
# ============================================================
def train(config: Dict):
    """
    训练主循环
    
    Args:
        config: 从 config.yaml 加载的配置字典
    """
    # --- 设备 ---
    device = torch.device(config["train"]["device"] if torch.cuda.is_available() else "cpu")
    print(f"[Train] Using device: {device}")
    
    # --- 数据集 ---
    annotations_path = os.path.join(
        config["data"]["annotations_dir"], 
        "train.json"  # TODO: 需要先运行 split_dataset 生成划分文件
    )
    
    train_dataset = CornerDataset(
        images_dir=config["data"]["images_dir"],
        annotations_path=annotations_path,
        img_size=config["train"]["img_size"],
        augment=True
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["train"]["batch_size"],
        shuffle=True,
        num_workers=4 if device.type == "cuda" else 0
    )
    
    # --- 模型 ---
    model = MobileNetV3UNet(
        backbone=config["model"]["backbone"],
        pretrained=config["model"]["pretrained"]
    ).to(device)
    
    # 计算参数量
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Train] Model parameters: {n_params:,}")
    
    # --- 损失函数 ---
    criterion = MultiTaskLoss(
        heatmap_weight=config["train"]["loss_weights"]["heatmap"],
        presence_weight=config["train"]["loss_weights"]["presence"],
        offset_weight=config["train"]["loss_weights"]["offset"],
        uncertainty_weighting=False  # TODO: 可选开启
    )
    
    # --- 优化器 ---
    optimizer = optim.Adam(
        model.parameters(),
        lr=config["train"]["learning_rate"],
        weight_decay=config["train"]["weight_decay"]
    )
    
    # --- 学习率调度 ---
    if config["train"]["lr_scheduler"] == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=config["train"]["epochs"],
            eta_min=config["train"]["learning_rate"] * 0.01
        )
    else:
        scheduler = None
    
    # --- 检查点恢复 ---
    checkpoint_dir = Path(config["train"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    
    # TODO: 加载最新检查点（如果存在）
    
    # --- 训练循环 ---
    best_loss = float("inf")
    
    for epoch in range(start_epoch, config["train"]["epochs"]):
        model.train()
        epoch_loss = 0.0
        epoch_losses = {"heatmap": 0.0, "presence": 0.0, "offset": 0.0}
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['train']['epochs']}")
        for batch in pbar:
            images = batch["image"].to(device)
            corners = batch["corners"].to(device)
            presence = batch["presence"].to(device)
            
            # 前向传播
            outputs = model(images)
            
            # 构建目标字典
            # TODO: 生成 heatmap 目标
            targets = {
                "heatmap": torch.zeros_like(outputs["heatmap"]),  # TODO
                "presence": presence,
                "corners": corners
            }
            
            # 计算损失
            losses = criterion(outputs, targets)
            loss = losses["total_loss"]
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # 记录
            epoch_loss += loss.item()
            for k in epoch_losses:
                epoch_losses[k] += losses[f"{k}_loss"].item()
            
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        # --- 验证（可选）---
        # val_loss = evaluate(model, val_loader, criterion, device)
        
        # --- 学习率调度 ---
        if scheduler:
            scheduler.step()
        
        # --- 保存检查点 ---
        if (epoch + 1) % config["train"]["save_frequency"] == 0:
            checkpoint_path = checkpoint_dir / f"{config['train']['checkpoint_name']}_epoch{epoch+1:04d}.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": epoch_loss / len(train_loader)
            }, checkpoint_path)
            print(f"[Train] Checkpoint saved: {checkpoint_path}")
        
        # --- 保存最佳模型 ---
        avg_loss = epoch_loss / len(train_loader)
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = checkpoint_dir / f"{config['train']['checkpoint_name']}_best.pth"
            torch.save(model.state_dict(), best_path)
            print(f"[Train] Best model saved: {best_path} (loss={avg_loss:.4f})")
        
        # --- 打印统计 ---
        print(f"\n[Epoch {epoch+1}]")
        print(f"  Total Loss: {avg_loss:.4f}")
        for k, v in epoch_losses.items():
            print(f"  {k} Loss: {v / len(train_loader):.4f}")
        print()
    
    print("[Train] Training complete!")


# ============================================================
# 主入口
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train memo-model-v2")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    # 开始训练
    train(config)
