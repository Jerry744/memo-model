"""
train_coarse.py — 粗模型 (CornerNet) 训练脚本

使用裁剪+旋转增强后的正方形数据集训练。
输出: 角点回归 (8-dim)

训练策略复刻 cnn-memo v1.0:
- ReduceLROnPlateau (监控 val_loss, patience=5)
- 最多 50 epochs，best model 基于 val_loss 保存
- MSE loss (归一化坐标)
- P95 tail loss 监控
- Dataset 缓存到 .pt 文件，避免每 epoch 重复读盘
- --corner-only 模式: 仅训练角点，不含朝向分类
"""

import os
import json
import time
import hashlib
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from PIL import Image, ImageEnhance, ImageOps
import numpy as np
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deployment.label_studio_backend.corner_net import CornerNet


# ============================================================
# 数据集 — 支持内存缓存 + 磁盘 .pt 缓存
# ============================================================
class CoarseDataset(Dataset):
    """
    粗模型训练数据集。

    首次运行: 从磁盘读取图片 + 预处理 → 缓存为 .pt 文件。
    后续运行: 直接加载 .pt 文件，零磁盘 IO。
    """

    def __init__(self, images_dir: str, annotations_path: str,
                 img_size: int = 256, augment: bool = False,
                 grayscale_enhance: bool = True,
                 corner_only: bool = False,
                 hflip: bool = False,
                 cache_dir: str = None):
        super().__init__()
        self.images_dir = images_dir
        self.img_size = img_size
        self.augment = augment
        self.grayscale_enhance = grayscale_enhance
        self.corner_only = corner_only
        self.hflip = hflip

        with open(annotations_path, "r", encoding="utf-8") as f:
            self.annotations = json.load(f)

        # 生成缓存文件名（基于标注内容+参数哈希; _u8 = uint8 缓存格式, 体积为 float32 的 1/4）
        # 含标注文件内容 md5: 标注被重建后自动失效, 防止静默复用旧缓存
        with open(annotations_path, "rb") as f:
            ann_md5 = hashlib.md5(f.read()).hexdigest()[:8]
        cache_key = f"{annotations_path}_{ann_md5}_{img_size}_{grayscale_enhance}_{corner_only}_u8"
        cache_hash = hashlib.md5(cache_key.encode()).hexdigest()[:8]
        if cache_dir is None:
            cache_dir = str(Path(annotations_path).parent)
        self.cache_path = os.path.join(cache_dir, f"cache_{cache_hash}.pt")

        # 尝试从缓存加载
        if os.path.exists(self.cache_path):
            print(f"[CoarseDataset] Loading cache: {self.cache_path}")
            cached = torch.load(self.cache_path, weights_only=True)
            self.images = cached["images"]
            self.corners_list = cached["corners"]
            self.orientations = cached.get("orientations", None)
            print(f"[CoarseDataset] Cached: {len(self.images)} samples")
        else:
            print(f"[CoarseDataset] Building cache from {len(self.annotations)} samples...")
            self.images, self.corners_list, self.orientations = self._build_cache()
            # 保存缓存
            cache_data = {
                "images": self.images,
                "corners": self.corners_list,
                "orientations": self.orientations,
            }
            torch.save(cache_data, self.cache_path)
            print(f"[CoarseDataset] Cache saved: {self.cache_path}")

    def _build_cache(self):
        """预处理所有图片，存为 CPU tensors"""
        images = []
        corners_list = []
        orientations = [] if not self.corner_only else None

        for ann in tqdm(self.annotations, desc="  Caching", leave=True):
            # 加载图片
            img_path = os.path.join(self.images_dir, os.path.basename(ann["img"]))
            image = Image.open(img_path).convert("RGB")
            image = ImageOps.exif_transpose(image)

            # 灰度增强（与部署一致）
            if self.grayscale_enhance:
                image = image.convert("L").convert("RGB")
                image = ImageEnhance.Contrast(image).enhance(1.3)

            # 缩放 + tensor (uint8 缓存, __getitem__ 时转 float)
            image = image.resize((self.img_size, self.img_size), Image.BILINEAR)
            img_np = np.array(image).astype(np.uint8)
            img_np = img_np.transpose(2, 0, 1)  # (C,H,W)
            images.append(torch.from_numpy(img_np))

            # 角点坐标: 百分比 -> [0,1]
            corners = [0.0] * 8
            for i, kp in enumerate(ann["kp-1"][:4]):
                corners[i * 2] = kp["x"] / 100.0
                corners[i * 2 + 1] = kp["y"] / 100.0
            corners_list.append(torch.tensor(corners, dtype=torch.float32))

            # 朝向标签
            if not self.corner_only:
                orientations.append(float(ann.get("orientation", 0)))

        # Stack 为连续 tensor（pin_memory 会更快）
        images_tensor = torch.stack(images).contiguous()
        corners_tensor = torch.stack(corners_list).contiguous()
        ori_tensor = None
        if orientations is not None:
            ori_tensor = torch.tensor(orientations, dtype=torch.float32).contiguous()

        print(f"[CoarseDataset] Built cache: images={images_tensor.shape}, corners={corners_tensor.shape}")
        return images_tensor, corners_tensor, ori_tensor

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> dict:
        image = self.images[idx].to(torch.float32).div_(255.0)
        corners = self.corners_list[idx]

        # 在线增强（仅 train 模式，在 tensor 上操作）
        if self.augment:
            # 水平翻转: 图像镜像 + 角点 x->1-x 且左右角色互换 (TL<->TR, BL<->BR)。
            # 保持 keystone 符号 (顶/底宽不变), 用于 rot0 消融下保留翻转鲁棒性
            if self.hflip and torch.rand(1).item() < 0.5:
                image = torch.flip(image, dims=[2])
                x0, y0, x1, y1, x2, y2, x3, y3 = corners.tolist()
                corners = torch.tensor([1 - x1, y1, 1 - x0, y0,
                                        1 - x3, y3, 1 - x2, y2],
                                       dtype=torch.float32)
            image = self._augment_tensor(image)

        result = {"image": image, "corners": corners}

        if self.orientations is not None:
            result["orientation"] = self.orientations[idx:idx+1]  # 保持 [1] shape

        return result

    def _augment_tensor(self, img: torch.Tensor) -> torch.Tensor:
        """在 tensor 上做轻量在线增强（避免 PIL 开销）"""
        import random

        # 亮度/对比度抖动
        if random.random() < 0.5:
            brightness = random.uniform(0.8, 1.2)
            contrast = random.uniform(0.8, 1.2)
            mean = img.mean()
            img = (img - mean) * contrast + mean * brightness
            img = img.clamp(0, 1)

        # 随机高斯噪声
        if random.random() < 0.15:
            noise = torch.randn_like(img) * 0.02
            img = (img + noise).clamp(0, 1)

        return img


# ============================================================
# 训练循环
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer, device, corner_only=False,
                    scaler=None, amp_dtype=None):
    model.train()
    running_loss = 0.0
    num_batches = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        corners_gt = batch["corners"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            outputs = model(images)
            corners_pred = outputs["corners"]

        # loss 在 autocast 外以 fp32 计算 — 回归量级小 (~1e-3), 低精度会损失角点精度;
        # BCE 在 autocast 下被禁用 (unsafe to autocast), 必须在 fp32 域计算
        corner_loss = criterion(corners_pred.float(), corners_gt)
        loss = corner_loss

        # 朝向分类损失 (BCE)
        if not corner_only and "orientation" in outputs and outputs["orientation"].numel() > 0:
            ori_gt = batch["orientation"].to(device, non_blocking=True)
            ori_loss = nn.functional.binary_cross_entropy(outputs["orientation"].float(), ori_gt)
            loss = corner_loss + 0.3 * ori_loss

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        num_batches += 1

    return running_loss / num_batches if num_batches > 0 else 0.0


@torch.no_grad()
def validate(model, loader, criterion, device, corner_only=False, amp_dtype=None):
    model.eval()
    running_loss = 0.0
    num_batches = 0
    all_per_sample_loss = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        corners_gt = batch["corners"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            outputs = model(images)
            corners_pred = outputs["corners"].float()

        loss = criterion(corners_pred, corners_gt)
        running_loss += loss.item()
        num_batches += 1

        per_sample_mse = ((corners_pred - corners_gt) ** 2).mean(dim=1)
        all_per_sample_loss.append(per_sample_mse.cpu())

    avg_loss = running_loss / num_batches if num_batches > 0 else 0.0

    if all_per_sample_loss:
        all_errors = torch.cat(all_per_sample_loss, dim=0)
        p95_loss = torch.quantile(all_errors, 0.95).item()
        avg_corner_pixel_err = torch.sqrt(all_errors).mean().item() * 256.0
    else:
        p95_loss = 0.0
        avg_corner_pixel_err = 0.0

    return avg_loss, p95_loss, avg_corner_pixel_err


# ============================================================
# 主函数
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Train coarse CornerNet model")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-factor", type=float, default=0.5,
                        help="LR decay factor on plateau")
    parser.add_argument("--lr-patience", type=int, default=5,
                        help="Epochs to wait before reducing LR")
    parser.add_argument("--lr-min", type=float, default=1e-6)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--no-augment", action="store_true", help="Disable augmentation")
    parser.add_argument("--checkpoint-dir", type=str, default="models/checkpoints")
    parser.add_argument("--corner-only", action="store_true",
                        help="Train corner-only (no orientation head), use horizontal-only splits")
    parser.add_argument("--no-cache", action="store_true",
                        help="Disable dataset .pt cache (rebuild from disk)")
    parser.add_argument("--dataset", choices=["letterbox", "cropped"], default="letterbox",
                        help="letterbox=全图letterbox新数据集, cropped=旧正方形裁剪数据集")
    parser.add_argument("--split-tag", type=str, default="",
                        help="split 文件名追加标签, 如 rot0 -> letterbox_rot0_train.json")
    parser.add_argument("--hflip", action="store_true",
                        help="水平翻转增广 (图像+角点同步镜像, 保持 keystone 符号)")
    parser.add_argument("--amp-dtype", choices=["bf16", "fp16", "off"], default="bf16",
                        help="混合精度 dtype (off=纯 fp32)")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    if args.dataset == "letterbox":
        images_dir = project_root / "data" / "raw_letterbox"
        split_prefix = "letterbox_"
    else:
        images_dir = project_root / "data" / "raw_cropped"
        split_prefix = ""
    if args.split_tag:
        split_prefix = f"{split_prefix}{args.split_tag}_"
    splits_dir = project_root / "data" / "splits"
    checkpoint_dir = project_root / args.checkpoint_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # GPU 效率开关: 卷积算法自动调优 (固定输入尺寸下全程复用) + TF32 矩阵乘
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    # 选择 split 文件
    mode_str = "corner-only (all data)" if args.corner_only else "corner + orientation (all)"
    print(f"Mode: {mode_str} | dataset: {args.dataset} | split: {split_prefix} | hflip: {args.hflip}")

    # Dataset（带 .pt 缓存）
    cache_dir = str(splits_dir)
    train_ds = CoarseDataset(
        str(images_dir), str(splits_dir / f"{split_prefix}train.json"),
        img_size=args.img_size, augment=not args.no_augment,
        corner_only=args.corner_only,
        hflip=args.hflip,
        cache_dir=None if args.no_cache else cache_dir,
    )
    val_ds = CoarseDataset(
        str(images_dir), str(splits_dir / f"{split_prefix}val.json"),
        img_size=args.img_size, augment=False,
        corner_only=args.corner_only,
        cache_dir=None if args.no_cache else cache_dir,
    )

    # DataLoader — num_workers=0 因为数据已在内存，无需多进程 IO
    # pin_memory=True 让 CPU→GPU 传输更快
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)

    # Model
    if args.corner_only:
        model = CornerNet(num_outputs=8, num_orientations=0, pretrained=True, legacy_mode=False)
    else:
        model = CornerNet(num_outputs=8, pretrained=True, legacy_mode=False)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # Loss function — MSE (consistent with cnn-memo v1.0)
    criterion = nn.MSELoss()

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # Learning rate scheduler — ReduceLROnPlateau
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=args.lr_factor,
        patience=args.lr_patience,
        min_lr=args.lr_min,
    )
    print(f"LR scheduler: ReduceLROnPlateau(factor={args.lr_factor}, patience={args.lr_patience}, min_lr={args.lr_min})")
    print(f"Max epochs: {args.epochs}, Batch size: {args.batch_size}, LR: {args.lr}")

    # 混合精度 — bf16 无需 loss scaling, fp16 走 GradScaler; off 时 scaler 为空壳
    use_amp = args.amp_dtype != "off" and device.type == "cuda"
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(args.amp_dtype) if use_amp else None
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and args.amp_dtype == "fp16"))
    print(f"AMP: {args.amp_dtype if use_amp else 'off'} | cudnn.benchmark: on | TF32: on")

    # Training
    best_val_loss = float("inf")
    total_start = time.time()

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        epoch_start = time.time()

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                     corner_only=args.corner_only,
                                     scaler=scaler, amp_dtype=amp_dtype)
        val_loss, val_p95, val_pixel_err = validate(model, val_loader, criterion, device,
                                                     corner_only=args.corner_only,
                                                     amp_dtype=amp_dtype)

        current_lr = optimizer.param_groups[0]['lr']
        epoch_time = time.time() - epoch_start

        print(f"  Train Loss: {train_loss:.6f}")
        print(f"  Val Loss: {val_loss:.6f}  Val P95: {val_p95:.6f}")
        print(f"  Val Corner Error: {val_pixel_err:.2f} px")
        print(f"  LR: {current_lr:.6e}")
        print(f"  Epoch time: {epoch_time:.1f}s")

        # Save best model based on val_loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = checkpoint_dir / f"coarse_best{('_' + args.split_tag) if args.split_tag else ''}.pth"
            torch.save(model.state_dict(), best_path)
            print(f"  ★ Best model saved (val_loss={best_val_loss:.6f})")
        else:
            print(f"  No improvement (best val_loss={best_val_loss:.6f})")

        # Step scheduler (monitor val_loss)
        scheduler.step(val_loss)

    total_time = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Best val loss: {best_val_loss:.6f}")
    print(f"Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    ckpt_suffix = f"_{args.split_tag}" if args.split_tag else ""
    print(f"Checkpoint: {checkpoint_dir / f'coarse_best{ckpt_suffix}.pth'}")


if __name__ == "__main__":
    main()
