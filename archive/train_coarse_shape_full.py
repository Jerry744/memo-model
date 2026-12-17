"""
train_coarse_shape_full.py — 全量4旋转 + 形状损失 (方案A修正: 形状梯度直补)

背景 (2026-10-04):
- pose4 (旋转条件化4头) 否定性结果: keystone 斜率仅 0.08 —— 根因不是头被
  旋转符号抵消, 而是 backbone 不编码形状幅值 (多任务干扰下形状通道最先被挤掉)
- 对方 rot0+形状损失: 斜率 0.61 —— 形状损失是唯一验证有效的杠杆
本实验: 保留全量 4 旋转数据 (旋转鲁棒性), 加可微形状损失 (形状可学性)。

L_shape (与 scripts/train_coarse_shape.py 同定义):
  k = (top_w - bot_w) / (top_w + bot_w + 1e-6)     # keystone
  dy_top = |y1-y0|; dy_bot = |y3-y2|                # 对倾斜
  L_shape = mean(|k_p-k_g| + |dy_top_p-dy_top_g| + |dy_bot_p-dy_bot_g|)
  total = corner_MSE + 0.3*ori_BCE + 2.0*L_shape

best 按 corner_MSE + λ*L_shape 选取; 权重名含 init/λ (消融参数进文件名)。

用法:
  $env:PYTHONIOENCODING='utf-8'; ... python scripts/train_coarse_shape_full.py [--lam 2.0] [--init ckpt]
"""

import argparse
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

from train_coarse import CoarseDataset  # noqa: E402  (只读复用)
from deployment.label_studio_backend.corner_net import CornerNet  # noqa: E402


class WrapDataset(Dataset):
    def __init__(self, base: CoarseDataset):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        return self.base[idx]


def shape_loss(corners_pred, corners_gt):
    """可微形状项 (论文口径与 train_coarse_shape.py 一致)"""
    def parts(c):
        x0, y0, x1, y1, x2, y2, x3, y3 = (c[:, i] for i in range(8))
        top_w = torch.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + 1e-12)
        bot_w = torch.sqrt((x3 - x2) ** 2 + (y3 - y2) ** 2 + 1e-12)
        k = (top_w - bot_w) / (top_w + bot_w + 1e-6)
        return k, (y1 - y0).abs(), (y3 - y2).abs()
    kp, dt_p, db_p = parts(corners_pred)
    kg, dt_g, db_g = parts(corners_gt)
    return ((kp - kg).abs() + (dt_p - dt_g).abs() + (db_p - db_g).abs()).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=2.0)
    ap.add_argument("--init", type=str, default=None,
                    help="warm-start checkpoint (MSE 预训练权重)")
    ap.add_argument("--epochs", type=int, default=50)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"lambda_shape: {args.lam}  init: {args.init}")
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
    train_ds, val_ds = WrapDataset(train_base), WrapDataset(val_base)
    print(f"train={len(train_ds)}  val={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False,
                            num_workers=0, pin_memory=True)

    model = CornerNet(num_outputs=8, num_orientations=1, pretrained=True,
                      legacy_mode=False).to(device)
    if args.init:
        st = torch.load(PROJECT / args.init, map_location=device, weights_only=True)
        st = {k.removeprefix("module."): v for k, v in st.items()}
        model.load_state_dict(st, strict=False)
        print(f"warm-start from {args.init}")
    lam_tag = f"lam{args.lam:g}"
    init_tag = Path(args.init).stem if args.init else "scratch"
    ckpt = PROJECT / "models" / "checkpoints" / f"coarse_fullshape_{init_tag}_{lam_tag}.pth"
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}  -> {ckpt.name}")

    corner_crit = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                  patience=5, min_lr=1e-6)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else None

    best_val = float("inf")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_total, tr_n = 0.0, 0
        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            corners = batch["corners"].to(device, non_blocking=True)
            ori = batch["orientation"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(images)
            cp = out["corners"].float()
            c_loss = corner_crit(cp, corners)
            s_loss = shape_loss(cp, corners)
            o_loss = F.binary_cross_entropy(out["orientation"].float(), ori)
            loss = c_loss + args.lam * s_loss + 0.3 * o_loss
            loss.backward()
            optimizer.step()
            tr_total += loss.item()
            tr_n += 1

        model.eval()
        va_sel, va_n = 0.0, 0
        l1_sum, n_tot = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device, non_blocking=True)
                corners = batch["corners"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = model(images)
                cp = out["corners"].float()
                c_loss = corner_crit(cp, corners)
                s_loss = shape_loss(cp, corners)
                va_sel += (c_loss + args.lam * s_loss).item()
                va_n += 1
                l1_sum += (cp - corners).abs().mean(dim=1).sum().item()
                n_tot += corners.size(0)

        va = va_sel / max(va_n, 1)
        l1 = l1_sum / max(n_tot, 1) * 256
        print(f"Epoch {epoch:2d}/{args.epochs}  train {tr_total / max(tr_n, 1):.6f}  "
              f"val {va:.6f}  L1 {l1:.2f}px  lr {optimizer.param_groups[0]['lr']:.2e}")
        if va < best_val:
            best_val = va
            torch.save(model.state_dict(), ckpt)
            print(f"  ★ saved -> {ckpt.name} (val={best_val:.6f})")
        scheduler.step(va)

    print(f"\nDone in {(time.time() - t0) / 60:.1f} min  best_val={best_val:.6f}")


if __name__ == "__main__":
    main()
