"""
train_coarse_pose.py — 方案A: 旋转条件化解码 (4姿态头 + 旋转分类)

不与 scripts/train_coarse_shape.py (rot0+形状损失) 冲突: 本脚本吃全量 4 旋转
数据 (letterbox_train/val), 恢复旋转鲁棒性, 同时让形状可学。

机制 (见诊断: 4向旋转增广 x GAP 使 keystone 等"旋转奇"量在线性头里符号抵消,
梯度不流向 backbone -> 形状信息丢失):
  - CornerNet(num_pose_classes=4): fc 变为 4 个姿态头, 每头只收对应 rotation
    的样本 (teacher forcing), 头内 keystone 符号一致 -> 可学
  - rotation_head: 4-way 分类 (rotation//90), 推理时选头
  - 损失 = corner_MSE(pose选头) + 0.5*rot_CE + 0.3*ori_BCE

产出: models/checkpoints/coarse_best_pose4.pth (独立命名, 不覆盖任何现有权重)

验收: scripts/eval_pose_shape.py
  - 各旋转桶 keystone 斜率 > 0.5 (ablation 同口径 0.57)
  - 全量 L1 <= ~5.5px (v1.5 基线 4.78, ablation 全量 12.41)
  - 旋转分类准确率 > 0.98

用法:
  $env:PYTHONIOENCODING='utf-8'; cd 'C:\\Users\\Jerry\\Documents\\Development\\memo-model-v1.5';
  C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe scripts/train_coarse_pose.py
"""

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from train_coarse import CoarseDataset  # noqa: E402  (复用缓存/预处理, 只读不改)
from deployment.label_studio_backend.corner_net import CornerNet  # noqa: E402

NUM_POSES = 4
CKPT_PATH = PROJECT / "models" / "checkpoints" / "coarse_best_pose4.pth"


class PoseDataset(Dataset):
    """CoarseDataset + 姿态标签 (rotation//90), 顺序与缓存/标注一一对应"""

    def __init__(self, base: CoarseDataset):
        self.base = base
        self.poses = torch.tensor(
            [int(a.get("rotation", 0)) // 90 for a in base.annotations],
            dtype=torch.long)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        r = self.base[idx]
        r["pose"] = self.poses[idx]
        return r


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    splits_dir = PROJECT / "data" / "splits"
    images_dir = str(PROJECT / "data" / "raw_letterbox")

    train_base = CoarseDataset(
        images_dir, str(splits_dir / "letterbox_train.json"),
        img_size=256, augment=True, corner_only=False,
        hflip=True, cache_dir=str(splits_dir))
    val_base = CoarseDataset(
        images_dir, str(splits_dir / "letterbox_val.json"),
        img_size=256, augment=False, corner_only=False,
        cache_dir=str(splits_dir))
    train_ds, val_ds = PoseDataset(train_base), PoseDataset(val_base)
    print(f"train={len(train_ds)}  val={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False,
                            num_workers=0, pin_memory=True)

    model = CornerNet(num_outputs=8, num_orientations=1,
                      num_pose_classes=NUM_POSES, pretrained=True,
                      legacy_mode=False).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    corner_crit = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                  patience=5, min_lr=1e-6)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else None
    print(f"AMP: {'bf16' if use_amp else 'off'} | poses={NUM_POSES} | hflip=on")

    best_val = float("inf")
    t0 = time.time()
    for epoch in range(1, 51):
        model.train()
        tr_loss, tr_n = 0.0, 0
        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            corners = batch["corners"].to(device, non_blocking=True)
            pose = batch["pose"].to(device, non_blocking=True)
            ori = batch["orientation"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(images, pose=pose)  # teacher forcing 选头

            # 全部损失在 autocast 外 fp32 (回归量级小; BCE autocast 不安全)
            corner_loss = corner_crit(out["corners"].float(), corners)
            rot_loss = F.cross_entropy(out["rotation_logits"].float(), pose)
            ori_loss = F.binary_cross_entropy(out["orientation"].float(), ori)
            loss = corner_loss + 0.5 * rot_loss + 0.3 * ori_loss

            loss.backward()
            optimizer.step()
            tr_loss += loss.item()
            tr_n += 1

        # 验证: 端到端 (argmax 选头, 不用 teacher forcing)
        model.eval()
        va_corner, va_n = 0.0, 0
        l1_sum, n_ok, n_tot = 0.0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device, non_blocking=True)
                corners = batch["corners"].to(device, non_blocking=True)
                pose = batch["pose"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = model(images)  # pose=None -> argmax
                corner_loss = corner_crit(out["corners"].float(), corners)
                # best/调度只看角点 (rot_CE 量级 ~0.2 会淹没 corner_MSE ~1e-3)
                va_corner += corner_loss.item()
                va_n += 1
                l1_sum += (out["corners"].float() - corners).abs().mean(dim=1).sum().item()
                n_ok += (out["rotation_logits"].argmax(1) == pose).sum().item()
                n_tot += pose.numel()

        va_avg = va_corner / max(va_n, 1)
        l1 = l1_sum / max(n_tot, 1) * 256
        rot_acc = n_ok / max(n_tot, 1)
        print(f"Epoch {epoch:2d}/50  train {tr_loss / max(tr_n, 1):.6f}  "
              f"val_corner {va_avg:.6f}  L1 {l1:.2f}px  rot_acc {rot_acc:.3f}  "
              f"lr {optimizer.param_groups[0]['lr']:.2e}")

        if va_avg < best_val:
            best_val = va_avg
            torch.save(model.state_dict(), CKPT_PATH)
            print(f"  ★ saved -> {CKPT_PATH.name} (val_corner={best_val:.6f})")
        scheduler.step(va_avg)

    print(f"\nDone in {(time.time()-t0)/60:.1f} min  best_val={best_val:.6f}")
    print(f"Checkpoint: {CKPT_PATH}")


if __name__ == "__main__":
    main()
