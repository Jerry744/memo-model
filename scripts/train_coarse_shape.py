"""
train_coarse_shape.py — rot0 消融 attempt 3: 可微形状损失精修 (shape-fidelity polish)

在 rot0 配方 (letterbox + rot0 split + hflip) 上, 于 train_coarse.py 的
MSE + 0.3*BCE 目标之外增加显式可微形状损失, 推高强透视桶的 keystone 传递:

  L_shape = mean( |k_p - k_g| + |dy_top_p - dy_top_g| + |dy_bot_p - dy_bot_g| )
  total   = corner_MSE + 0.3*ori_BCE + λ_shape * L_shape,   λ_shape = 2.0 (常数)

其中 (角点 [x0,y0,x1,y1,x2,y2,x3,y3] = TL,TR,BL,BR, 归一化 [0,1]):
  top_w = sqrt((x1-x0)^2 + (y1-y0)^2);  bot_w = sqrt((x3-x2)^2 + (y3-y2)^2)
  k      = (top_w - bot_w) / (top_w + bot_w + 1e-6)          # keystone
  dy_top = |y1 - y0|;  dy_bot = |y3 - y2|                     # pair-tilt

配方与 scripts/train_coarse.py 完全一致:
- Adam lr=1e-3 weight_decay=1e-4, ReduceLROnPlateau(patience=5, factor=0.5, min_lr=1e-6)
- 50 epochs, batch 16, bf16 autocast 仅前向, 全部 loss 在 autocast 外以 fp32 计算
  (BCE 在 autocast 下不安全; 回归量级小, 低精度损失角点/形状精度)
- 按 val_loss (复合损失) 保存 best → models/checkpoints/coarse_best_rot0shape.pth

用法:
  $env:PYTHONIOENCODING='utf-8'; cd 'C:\\Users\\Jerry\\Documents\\Development\\memo-model-v1.5';
  C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe scripts/train_coarse_shape.py
"""

import sys
import time
import types
from pathlib import Path

# --- stub label_studio_ml SDK (同 probe_shape_representation.py), 保证 backend 可导入 ---
_stub = types.ModuleType("label_studio_ml")
_sm = types.ModuleType("label_studio_ml.model")
_sr = types.ModuleType("label_studio_ml.response")


class LabelStudioMLBase:
    pass


class ModelResponse:
    def __init__(self, predictions=None):
        self.predictions = predictions


_sm.LabelStudioMLBase = LabelStudioMLBase
_sr.ModelResponse = ModelResponse
sys.modules["label_studio_ml"] = _stub
sys.modules["label_studio_ml.model"] = _sm
sys.modules["label_studio_ml.response"] = _sr

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.optim as optim  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from torch.optim.lr_scheduler import ReduceLROnPlateau  # noqa: E402

from train_coarse import CoarseDataset  # noqa: E402  (复用缓存/增广实现)
from deployment.label_studio_backend.corner_net import CornerNet  # noqa: E402

LAMBDA_SHAPE = 2.0
CKPT_NAME = "coarse_best_rot0shape.pth"


# ============================================================
# 形状损失 (fp32, autocast 外)
# ============================================================
def _edge_len(xa, ya, xb, yb):
    # +1e-6 保护 sqrt 在退化边 (宽度→0) 时的梯度; 量级 ≥0.05 时可忽略
    return torch.sqrt((xb - xa) ** 2 + (yb - ya) ** 2 + 1e-6)


def shape_terms(c8: torch.Tensor):
    """c8: (B,8) [x0,y0,x1,y1,x2,y2,x3,y3] = TL,TR,BL,BR → (k, dy_top, dy_bot)"""
    x0, y0, x1, y1, x2, y2, x3, y3 = c8.unbind(dim=1)
    top_w = _edge_len(x0, y0, x1, y1)
    bot_w = _edge_len(x2, y2, x3, y3)
    k = (top_w - bot_w) / (top_w + bot_w + 1e-6)
    dy_top = (y1 - y0).abs()
    dy_bot = (y3 - y2).abs()
    return k, dy_top, dy_bot


def shape_loss(pred_f: torch.Tensor, gt_f: torch.Tensor) -> torch.Tensor:
    """L_shape = mean(|k_p-k_g| + |dy_top_p-dy_top_g| + |dy_bot_p-dy_bot_g|)"""
    k_p, dy_t_p, dy_b_p = shape_terms(pred_f)
    k_g, dy_t_g, dy_b_g = shape_terms(gt_f)
    return ((k_p - k_g).abs() + (dy_t_p - dy_t_g).abs() + (dy_b_p - dy_b_g).abs()).mean()


# ============================================================
# 训练 / 验证循环 (镜像 train_coarse.py, 加复合形状项)
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer, device,
                    scaler=None, amp_dtype=None):
    model.train()
    running_loss = 0.0
    running_corner = 0.0
    running_shape = 0.0
    num_batches = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        corners_gt = batch["corners"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            outputs = model(images)
            corners_pred = outputs["corners"]

        # 全部 loss 在 autocast 外以 fp32 计算 (BCE unsafe under autocast;
        # 回归/形状量级小, 低精度损失精度)
        pred_f = corners_pred.float()
        corner_loss = criterion(pred_f, corners_gt)
        loss = corner_loss

        ori_loss_val = 0.0
        if "orientation" in outputs and outputs["orientation"].numel() > 0:
            ori_gt = batch["orientation"].to(device, non_blocking=True)
            ori_loss = nn.functional.binary_cross_entropy(
                outputs["orientation"].float(), ori_gt)
            loss = loss + 0.3 * ori_loss
            ori_loss_val = ori_loss.item()

        l_shape = shape_loss(pred_f, corners_gt)
        loss = loss + LAMBDA_SHAPE * l_shape

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        running_corner += corner_loss.item()
        running_shape += l_shape.item()
        num_batches += 1

    n = max(num_batches, 1)
    return running_loss / n, running_corner / n, running_shape / n


@torch.no_grad()
def validate(model, loader, criterion, device, amp_dtype=None):
    model.eval()
    running_loss = 0.0
    running_corner = 0.0
    running_shape = 0.0
    num_batches = 0
    all_per_sample_loss = []
    all_k_pred, all_k_gt = [], []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        corners_gt = batch["corners"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            outputs = model(images)
            corners_pred = outputs["corners"]

        pred_f = corners_pred.float()
        corner_loss = criterion(pred_f, corners_gt)
        loss = corner_loss

        if "orientation" in outputs and outputs["orientation"].numel() > 0:
            ori_gt = batch["orientation"].to(device, non_blocking=True)
            ori_loss = nn.functional.binary_cross_entropy(
                outputs["orientation"].float(), ori_gt)
            loss = loss + 0.3 * ori_loss

        l_shape = shape_loss(pred_f, corners_gt)
        loss = loss + LAMBDA_SHAPE * l_shape

        running_loss += loss.item()
        running_corner += corner_loss.item()
        running_shape += l_shape.item()
        num_batches += 1

        per_sample_mse = ((pred_f - corners_gt) ** 2).mean(dim=1)
        all_per_sample_loss.append(per_sample_mse.cpu())

        k_p, _, _ = shape_terms(pred_f)
        k_g, _, _ = shape_terms(corners_gt)
        all_k_pred.append(k_p.abs().cpu())
        all_k_gt.append(k_g.abs().cpu())

    n = max(num_batches, 1)
    if all_per_sample_loss:
        all_errors = torch.cat(all_per_sample_loss, dim=0)
        p95_loss = torch.quantile(all_errors, 0.95).item()
        avg_corner_pixel_err = torch.sqrt(all_errors).mean().item() * 256.0
        mean_k_pred = torch.cat(all_k_pred).mean().item()
        mean_k_gt = torch.cat(all_k_gt).mean().item()
    else:
        p95_loss = 0.0
        avg_corner_pixel_err = 0.0
        mean_k_pred = mean_k_gt = 0.0

    return {
        "loss": running_loss / n,
        "corner": running_corner / n,
        "shape": running_shape / n,
        "p95": p95_loss,
        "pixel_err": avg_corner_pixel_err,
        "mean_k_pred": mean_k_pred,
        "mean_k_gt": mean_k_gt,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} "
          f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    epochs, batch_size, lr = 50, 16, 1e-3
    img_size = 256
    splits_dir = PROJECT / "data" / "splits"
    images_dir = str(PROJECT / "data" / "raw_letterbox")
    checkpoint_path = PROJECT / "models" / "checkpoints" / CKPT_NAME
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Mode: corner + orientation + shape | dataset: letterbox | split: rot0 | hflip: on")
    print(f"lambda_shape: {LAMBDA_SHAPE}  ckpt: {checkpoint_path}")

    # 注解路径用绝对路径 (与 train_coarse.py main 一致) → 命中已有 uint8 .pt 缓存
    train_ds = CoarseDataset(
        images_dir, str(splits_dir / "letterbox_rot0_train.json"),
        img_size=img_size, augment=True,
        corner_only=False, hflip=True,
        cache_dir=str(splits_dir),
    )
    val_ds = CoarseDataset(
        images_dir, str(splits_dir / "letterbox_rot0_val.json"),
        img_size=img_size, augment=False,
        corner_only=False, hflip=False,
        cache_dir=str(splits_dir),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)

    # 默认 num_pose_classes=1 → 经典单 fc 角点头 (不传, 见任务约束)
    model = CornerNet(num_outputs=8, num_orientations=1, pretrained=True,
                      legacy_mode=False)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                  patience=5, min_lr=1e-6)
    print(f"LR scheduler: ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-6)")
    print(f"Max epochs: {epochs}, Batch size: {batch_size}, LR: {lr}")

    # bf16 autocast 仅前向; GradScaler 在 bf16 下为 no-op (同 train_coarse.py)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    print(f"AMP: {'bf16' if amp_dtype else 'off'} | losses: fp32 outside autocast")

    best_val_loss = float("inf")
    total_start = time.time()

    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        epoch_start = time.time()

        train_loss, train_corner, train_shape = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler=scaler, amp_dtype=amp_dtype)
        val = validate(model, val_loader, criterion, device, amp_dtype=amp_dtype)

        current_lr = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - epoch_start

        print(f"  Train Loss: {train_loss:.6f}  (corner {train_corner:.6f} + "
              f"{LAMBDA_SHAPE}*shape {train_shape:.6f})")
        print(f"  Val Loss: {val['loss']:.6f}  Val P95: {val['p95']:.6f}  "
              f"(corner {val['corner']:.6f} + {LAMBDA_SHAPE}*shape {val['shape']:.6f})")
        print(f"  Val Corner Error: {val['pixel_err']:.2f} px")
        print(f"  Val |k| mean: pred {val['mean_k_pred']:.4f} vs GT {val['mean_k_gt']:.4f}")
        print(f"  LR: {current_lr:.6e}")
        print(f"  Epoch time: {epoch_time:.1f}s")

        if val["loss"] < best_val_loss:
            best_val_loss = val["loss"]
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  ★ Best model saved (val_loss={best_val_loss:.6f})")
        else:
            print(f"  No improvement (best val_loss={best_val_loss:.6f})")

        scheduler.step(val["loss"])

    total_time = time.time() - total_start
    print(f"\n{'=' * 60}")
    print(f"Training complete!")
    print(f"Best val loss: {best_val_loss:.6f}")
    print(f"Total time: {total_time:.0f}s ({total_time / 60:.1f} min)")
    print(f"Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
