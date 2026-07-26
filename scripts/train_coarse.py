"""
train_coarse.py — 粗模型 (CornerNet) 训练脚本

使用裁剪+旋转增强后的正方形数据集训练。
输出: 角点回归 (8-dim)
支持 --corner-only 模式: 仅训练角点，不含朝向分类。
"""

import os
import json
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageEnhance, ImageOps
from torchvision import transforms
import numpy as np
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deployment.label_studio_backend.corner_net import CornerNet


# ============================================================
# 数据集
# ============================================================
class CoarseDataset(Dataset):
    """
    粗模型训练数据集。

    加载裁剪后的正方形图片 + 标注 (角点 + 朝向)。
    支持灰度增强和随机数据增强。
    """

    def __init__(self, images_dir: str, annotations_path: str,
                 img_size: int = 256, augment: bool = False,
                 grayscale_enhance: bool = True,
                 corner_only: bool = False):
        super().__init__()
        self.images_dir = images_dir
        self.img_size = img_size
        self.augment = augment
        self.grayscale_enhance = grayscale_enhance
        self.corner_only = corner_only

        with open(annotations_path, "r", encoding="utf-8") as f:
            self.annotations = json.load(f)

        print(f"[CoarseDataset] Loaded {len(self.annotations)} samples from {annotations_path}"
              f" (corner_only={corner_only})")

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, idx: int) -> dict:
        ann = self.annotations[idx]

        # 加载图片
        img_path = os.path.join(self.images_dir, os.path.basename(ann["img"]))
        image = Image.open(img_path).convert("RGB")
        image = ImageOps.exif_transpose(image)

        # 灰度增强（与部署一致）
        if self.grayscale_enhance:
            image = image.convert("L").convert("RGB")
            image = ImageEnhance.Contrast(image).enhance(1.3)

        # 数据增强
        if self.augment:
            image = self._apply_augmentation(image)

        # 缩放 + tensor
        image = image.resize((self.img_size, self.img_size), Image.BILINEAR)
        img_np = np.array(image).astype(np.float32) / 255.0
        img_np = img_np.transpose(2, 0, 1)  # (H,W,C) -> (C,H,W)
        img_tensor = torch.from_numpy(img_np)

        # 角点坐标: 百分比 -> [0,1]
        corners = [0.0] * 8
        for i, kp in enumerate(ann["kp-1"][:4]):
            corners[i * 2] = kp["x"] / 100.0
            corners[i * 2 + 1] = kp["y"] / 100.0
        corners_tensor = torch.tensor(corners, dtype=torch.float32)

        result = {
            "image": img_tensor,
            "corners": corners_tensor,
        }

        # 朝向标签（仅在非 corner_only 模式下返回）
        if not self.corner_only:
            orientation = float(ann.get("orientation", 0))
            result["orientation"] = torch.tensor([orientation], dtype=torch.float32)

        return result

    def _apply_augmentation(self, image: Image.Image) -> Image.Image:
        """轻量在线增强: 颜色抖动 + 随机模糊"""
        import random

        # 颜色抖动
        if random.random() < 0.5:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.2))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.8, 1.2))

        # 高斯模糊
        if random.random() < 0.15:
            from PIL import ImageFilter
            k = random.choice([3, 5])
            image = image.filter(ImageFilter.GaussianBlur(radius=k))

        return image


# ============================================================
# 训练循环
# ============================================================
def train_one_epoch(model, loader, optimizer, device, corner_only=False):
    model.train()
    total_corner_loss = 0.0
    total_ori_loss = 0.0
    n_batches = 0

    for batch in tqdm(loader, desc="  Train", leave=False):
        images = batch["image"].to(device)
        corners_gt = batch["corners"].to(device)

        outputs = model(images)
        corners_pred = outputs["corners"]

        # 角点回归损失 (L1)
        corner_loss = nn.functional.l1_loss(corners_pred, corners_gt)
        loss = corner_loss

        # 朝向分类损失 (BCE)
        ori_loss_val = 0.0
        if not corner_only and "orientation" in outputs:
            ori_gt = batch["orientation"].to(device)
            ori_loss = nn.functional.binary_cross_entropy(outputs["orientation"], ori_gt)
            loss = corner_loss + 0.3 * ori_loss
            ori_loss_val = ori_loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_corner_loss += corner_loss.item()
        total_ori_loss += ori_loss_val
        n_batches += 1

    return {
        "corner_loss": total_corner_loss / n_batches,
        "ori_loss": total_ori_loss / n_batches,
    }


@torch.no_grad()
def evaluate(model, loader, device, corner_only=False):
    model.eval()
    total_corner_err = 0.0
    total_ori_correct = 0
    total_ori_count = 0
    n_batches = 0

    for batch in tqdm(loader, desc="  Eval ", leave=False):
        images = batch["image"].to(device)
        corners_gt = batch["corners"].to(device)

        outputs = model(images)
        corners_pred = outputs["corners"]

        # 角点平均像素误差 (在 img_size=256 的尺度上)
        corner_err = (corners_pred - corners_gt).abs().mean() * 256.0
        total_corner_err += corner_err.item()

        # 朝向准确率
        if not corner_only and "orientation" in outputs:
            ori_gt = batch["orientation"].to(device)
            ori_pred_label = (outputs["orientation"] > 0.5).float()
            total_ori_correct += (ori_pred_label == ori_gt).float().sum().item()
            total_ori_count += ori_gt.numel()

        n_batches += 1

    result = {
        "corner_pixel_error": total_corner_err / n_batches,
    }
    if total_ori_count > 0:
        result["orientation_accuracy"] = total_ori_correct / total_ori_count
    return result


# ============================================================
# 主函数
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Train coarse CornerNet model")
    parser.add_argument("--epochs", type=int, default=1, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--no-augment", action="store_true", help="Disable augmentation")
    parser.add_argument("--checkpoint-dir", type=str, default="models/checkpoints")
    parser.add_argument("--corner-only", action="store_true",
                        help="Train corner-only (no orientation head), use horizontal-only splits")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    images_dir = project_root / "data" / "raw_cropped"
    splits_dir = project_root / "data" / "splits"
    checkpoint_dir = project_root / args.checkpoint_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 选择 split 文件
    suffix = "_h" if args.corner_only else ""
    print(f"Mode: {'corner-only (horizontal)' if args.corner_only else 'corner + orientation (all)'}")
    print(f"Splits: {splits_dir / f'train{suffix}.json'}")

    # Dataset
    train_ds = CoarseDataset(
        str(images_dir), str(splits_dir / f"train{suffix}.json"),
        img_size=args.img_size, augment=not args.no_augment,
        corner_only=args.corner_only,
    )
    val_ds = CoarseDataset(
        str(images_dir), str(splits_dir / f"val{suffix}.json"),
        img_size=args.img_size, augment=False,
        corner_only=args.corner_only,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=2, pin_memory=True)

    # Model
    if args.corner_only:
        model = CornerNet(num_outputs=8, num_orientations=0, pretrained=True, legacy_mode=False)
    else:
        model = CornerNet(num_outputs=8, pretrained=True, legacy_mode=False)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training
    best_val_error = float("inf")

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_metrics = train_one_epoch(model, train_loader, optimizer, device,
                                        corner_only=args.corner_only)
        val_metrics = evaluate(model, val_loader, device, corner_only=args.corner_only)
        scheduler.step()

        print(f"  Train Loss: corner={train_metrics['corner_loss']:.4f}", end="")
        if train_metrics['ori_loss'] > 0:
            print(f", ori={train_metrics['ori_loss']:.4f}", end="")
        print()
        print(f"  Val Corner Error: {val_metrics['corner_pixel_error']:.2f} px")
        if "orientation_accuracy" in val_metrics:
            print(f"  Val Orientation Accuracy: {val_metrics['orientation_accuracy']:.4f}")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")

        # Save checkpoint
        ckpt_path = checkpoint_dir / f"coarse_epoch{epoch:03d}.pth"
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_metrics": val_metrics,
            "corner_only": args.corner_only,
        }, ckpt_path)
        print(f"  Saved: {ckpt_path}")

        if val_metrics["corner_pixel_error"] < best_val_error:
            best_val_error = val_metrics["corner_pixel_error"]
            best_path = checkpoint_dir / "coarse_best.pth"
            torch.save(model.state_dict(), best_path)
            print(f"  Best model saved: {best_path}")

    print(f"\nTraining complete. Best val corner error: {best_val_error:.2f} px")


if __name__ == "__main__":
    main()
