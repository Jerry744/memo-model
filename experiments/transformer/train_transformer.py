"""
train_transformer.py — HeatmapCornerNet-T 训练 (配方与 train_heatmap.py 逐项一致)

唯一变量 = 瓶颈注意力 (transformer_model.T1 / T1s)。数据/增广/优化器/epoch/best 选取
全部沿用 heatmap-v1 配方, 保证可比性。checkpoint 名含变体 (教训: 消融参数进文件名)。

用法:
  $env:PYTHONIOENCODING='utf-8'; python experiments/transformer/train_transformer.py T1
  $env:PYTHONIOENCODING='utf-8'; python experiments/transformer/train_transformer.py T1s
"""

import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))
sys.path.insert(0, str(PROJECT / "experiments" / "heatmap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_coarse import CoarseDataset  # noqa: E402  (只读复用)
from heatmap_model import (decode_corners, heatmap_bce_loss,  # noqa: E402
                           offset_loss, render_targets)
from transformer_model import build_variant  # noqa: E402

EPOCHS = 50
BATCH = 16


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "T1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    splits_dir = PROJECT / "data" / "splits"
    images_dir = str(PROJECT / "data" / "raw_letterbox")

    train_ds = CoarseDataset(
        images_dir, str(splits_dir / "letterbox_train.json"),
        img_size=256, augment=True, corner_only=False,
        hflip=True, cache_dir=str(splits_dir))
    val_ds = CoarseDataset(
        images_dir, str(splits_dir / "letterbox_val.json"),
        img_size=256, augment=False, corner_only=False,
        cache_dir=str(splits_dir))
    print(f"variant {variant}  train={len(train_ds)}  val={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False,
                            num_workers=0, pin_memory=True)

    model = build_variant(variant, pretrained=True).to(device)
    ckpt = PROJECT / "models" / "checkpoints" / f"coarse_best_ht_{variant.lower()}.pth"
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}  -> {ckpt.name}")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                  patience=5, min_lr=1e-6)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else None

    best_l1 = float("inf")
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr = {"hm": 0.0, "off": 0.0, "ori": 0.0, "n": 0}
        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            corners = batch["corners"].to(device, non_blocking=True)
            ori = batch["orientation"].to(device, non_blocking=True)
            heat_gt, peak_idx, off_gt = render_targets(corners)
            heat_gt = heat_gt.to(device, non_blocking=True)
            peak_idx = peak_idx.to(device, non_blocking=True)
            off_gt = off_gt.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(images)
            # 损失在 fp32 域计算 (offset/热图量级敏感)
            f_loss = heatmap_bce_loss(out["heatmap"].float(), heat_gt)
            o_loss = offset_loss(out["offset"].float(), off_gt, peak_idx)
            r_loss = F.binary_cross_entropy(out["orientation"].float(), ori)
            loss = f_loss + o_loss + 0.3 * r_loss
            loss.backward()
            optimizer.step()
            tr["hm"] += f_loss.item()
            tr["off"] += o_loss.item()
            tr["ori"] += r_loss.item()
            tr["n"] += 1

        model.eval()
        l1_sum, n_tot = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device, non_blocking=True)
                corners = batch["corners"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = model(images)
                cp = decode_corners(out)
                l1_sum += (cp - corners).abs().mean(dim=1).sum().item()
                n_tot += corners.size(0)

        l1 = l1_sum / max(n_tot, 1) * 256
        n = max(tr["n"], 1)
        print(f"Epoch {epoch:2d}/{EPOCHS}  "
              f"hm {tr['hm'] / n:.4f}  off {tr['off'] / n:.4f}  "
              f"ori {tr['ori'] / n:.4f}  val_L1 {l1:.2f}px  "
              f"lr {optimizer.param_groups[0]['lr']:.2e}", flush=True)
        if l1 < best_l1:
            best_l1 = l1
            torch.save(model.state_dict(), ckpt)
            print(f"  ★ saved -> {ckpt.name} (val_L1={best_l1:.2f}px)", flush=True)
        scheduler.step(l1)

    print(f"\nDone in {(time.time() - t0) / 60:.1f} min  best_val_L1={best_l1:.2f}px")


if __name__ == "__main__":
    main()
