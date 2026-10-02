# ============================================================
# 评估脚本 — coarse model (CornerNet)
# memo-model-v1.5
# ============================================================

import os
import json
import argparse
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageEnhance, ImageOps
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deployment.label_studio_backend.corner_net import CornerNet


# ============================================================
# 评估指标
# ============================================================
def compute_corner_metrics(pred_corners: np.ndarray, gt_corners: np.ndarray,
                           img_size: int = 256) -> dict:
    """
    计算角点定位误差（像素级，基于 img_size 尺度）

    Args:
        pred_corners: [N, 8] 预测角点（归一化坐标 [0,1]）
        gt_corners: [N, 8] 真实角点
        img_size: 图像尺寸

    Returns:
        dict with mean, median, std, p90, p95, max (in pixels)
    """
    # L2 error per sample (in pixels)
    errors = np.sqrt(np.sum((pred_corners - gt_corners) ** 2, axis=1)) * img_size

    return {
        "mean": float(np.mean(errors)),
        "median": float(np.median(errors)),
        "std": float(np.std(errors)),
        "p90": float(np.percentile(errors, 90)),
        "p95": float(np.percentile(errors, 95)),
        "max": float(np.max(errors)),
        "all": errors.tolist(),
    }


def compute_per_corner_metrics(pred_corners: np.ndarray, gt_corners: np.ndarray,
                               img_size: int = 256) -> dict:
    """
    计算每个角点的定位误差（L1 像素误差）

    Returns:
        dict: {corner_name: {"mean": ..., "median": ..., "errors": [...]}}
    """
    corner_names = ["↖TL", "↗TR", "↙BL", "↘BR"]
    results = {}
    for i, name in enumerate(corner_names):
        # per-corner L2 error in pixels
        errors = np.sqrt(
            (pred_corners[:, i * 2] - gt_corners[:, i * 2]) ** 2 +
            (pred_corners[:, i * 2 + 1] - gt_corners[:, i * 2 + 1]) ** 2
        ) * img_size
        results[name] = {
            "mean": float(np.mean(errors)),
            "median": float(np.median(errors)),
            "errors": errors.tolist(),
        }
    return results


# ============================================================
# 评估主函数
# ============================================================
def evaluate(config: dict, checkpoint_path: str, corner_only: bool = False,
             dataset: str = "letterbox", split: str = None):
    """
    评估 coarse model

    Args:
        config: 配置字典
        checkpoint_path: 模型检查点路径
        corner_only: 是否为纯角点模型（无朝向头）
        dataset: letterbox=全图letterbox数据集, cropped=旧正方形裁剪数据集
        split: splits 目录下的 split 文件名 (不含 .json), 默认 letterbox→letterbox_test / cropped→test
    """
    project_root = Path(__file__).resolve().parent.parent

    # --- 设备 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Evaluate] Using device: {device}")

    # --- 加载模型 ---
    num_orientations = 0 if corner_only else 1
    model = CornerNet(
        num_outputs=8,
        num_orientations=num_orientations,
        pretrained=False,
        legacy_mode=False,
    )

    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=False)
    model.eval().to(device)
    print(f"[Evaluate] Loaded checkpoint: {checkpoint_path}")

    # --- 数据集 ---
    if split:
        split_name = split
    else:
        split_name = "letterbox_test" if dataset == "letterbox" else "test"
    if dataset == "letterbox":
        images_dir = project_root / "data" / "raw_letterbox"
    else:
        images_dir = project_root / "data" / "raw_cropped"
    test_json = project_root / "data" / "splits" / f"{split_name}.json"

    with open(test_json, encoding="utf-8") as f:
        test_data = json.load(f)
    print(f"[Evaluate] Test samples: {len(test_data)}")

    img_size = config["train"]["img_size"] if "train" in config else 256

    # --- 推理 ---
    all_corners_pred = []
    all_corners_gt = []
    all_ori_pred = []
    all_ori_gt = []

    for sample in tqdm(test_data, desc="Evaluating"):
        img_path = images_dir / os.path.basename(sample["img"])
        image = Image.open(img_path).convert("RGB")
        image = ImageOps.exif_transpose(image)
        image = image.convert("L").convert("RGB")
        image = ImageEnhance.Contrast(image).enhance(1.3)
        image = image.resize((img_size, img_size), Image.BILINEAR)
        img_np = np.array(image).astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).unsqueeze(0).to(device)

        corners_gt = []
        for kp in sample["kp-1"][:4]:
            corners_gt.extend([kp["x"] / 100.0, kp["y"] / 100.0])
        ori_gt = float(sample.get("orientation", 0))

        with torch.no_grad():
            out = model(img_tensor)

        corners_pred = out["corners"][0].cpu().numpy()
        all_corners_pred.append(corners_pred)
        all_corners_gt.append(np.array(corners_gt))

        if "orientation" in out and out["orientation"].numel() > 0:
            all_ori_pred.append(out["orientation"][0].cpu().item())
            all_ori_gt.append(ori_gt)

    all_corners_pred = np.array(all_corners_pred)
    all_corners_gt = np.array(all_corners_gt)

    # --- 计算指标 ---
    corner_metrics = compute_corner_metrics(all_corners_pred, all_corners_gt, img_size)
    per_corner = compute_per_corner_metrics(all_corners_pred, all_corners_gt, img_size)

    # --- 创建结果目录 (YYMMDD-HHMM 格式) ---
    timestamp = datetime.now().strftime("%y%m%d-%H%M")
    results_dir = project_root / "evaluation" / f"results-{timestamp}-{Path(checkpoint_path).stem}-{split_name}"
    results_dir.mkdir(parents=True, exist_ok=True)

    # --- 打印结果 ---
    print(f"\n{'='*60}")
    print(f"Evaluation Results — {timestamp}")
    print(f"{'='*60}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Split: {split_name} ({dataset})")
    print(f"Test samples: {len(all_corners_gt)}")
    print(f"Corner-only: {corner_only}")
    print(f"Image scale: {img_size}px")
    print(f"\n--- Corner Error (L2, pixels) ---")
    print(f"  Mean:   {corner_metrics['mean']:.2f} px")
    print(f"  Median: {corner_metrics['median']:.2f} px")
    print(f"  Std:    {corner_metrics['std']:.2f} px")
    print(f"  P90:    {corner_metrics['p90']:.2f} px")
    print(f"  P95:    {corner_metrics['p95']:.2f} px")
    print(f"  Max:    {corner_metrics['max']:.2f} px")

    print(f"\n--- Per-Corner Error ---")
    for name, metrics in per_corner.items():
        print(f"  {name}: mean={metrics['mean']:.2f}px  median={metrics['median']:.2f}px")

    if all_ori_pred:
        ori_pred_labels = [1 if p > 0.5 else 0 for p in all_ori_pred]
        ori_acc = sum(p == g for p, g in zip(ori_pred_labels, all_ori_gt)) / len(all_ori_gt)
        print(f"\n--- Orientation ---")
        print(f"  Accuracy: {ori_acc:.4f} ({sum(p == g for p, g in zip(ori_pred_labels, all_ori_gt))}/{len(all_ori_gt)})")
    else:
        print(f"\n--- Orientation: skipped (corner-only model) ---")

    print(f"\n--- Error Distribution ---")
    errors = np.array(corner_metrics["all"])
    for threshold in [5, 10, 15, 20, 30, 50]:
        pct = (errors < threshold).mean() * 100
        print(f"  Samples < {threshold}px: {pct:.1f}%")

    # --- 保存 JSON 报告 ---
    report = {
        "timestamp": timestamp,
        "split": split_name,
        "dataset": dataset,
        "checkpoint": str(checkpoint_path),
        "corner_only": corner_only,
        "img_size": img_size,
        "num_samples": len(all_corners_gt),
        "corner_metrics": {k: v for k, v in corner_metrics.items() if k != "all"},
        "per_corner_metrics": {k: {kk: vv for kk, vv in v.items() if kk != "errors"}
                               for k, v in per_corner.items()},
        "error_distribution": {
            f"<{t}px": float((errors < t).mean() * 100) for t in [5, 10, 15, 20, 30, 50]
        },
    }
    if all_ori_pred:
        ori_pred_labels = [1 if p > 0.5 else 0 for p in all_ori_pred]
        report["orientation_accuracy"] = sum(p == g for p, g in zip(ori_pred_labels, all_ori_gt)) / len(all_ori_gt)

    report_path = results_dir / "eval_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nReport saved: {report_path}")

    # --- 保存可视化样本 ---
    n_vis = min(8, len(test_data))
    for i in range(n_vis):
        sample = test_data[i]
        img_path = images_dir / os.path.basename(sample["img"])
        image = Image.open(img_path).convert("RGB")
        image = ImageOps.exif_transpose(image)
        image = image.resize((img_size, img_size), Image.BILINEAR)

        gt_corners = all_corners_gt[i]
        pred_corners = all_corners_pred[i]

        from PIL import ImageDraw
        draw = ImageDraw.Draw(image)

        # Draw GT corners (green)
        for j in range(4):
            x_gt = int(gt_corners[j * 2] * img_size)
            y_gt = int(gt_corners[j * 2 + 1] * img_size)
            draw.ellipse([x_gt - 4, y_gt - 4, x_gt + 4, y_gt + 4], fill="green", outline="green")

        # Draw predicted corners (red)
        for j in range(4):
            x_pred = int(pred_corners[j * 2] * img_size)
            y_pred = int(pred_corners[j * 2 + 1] * img_size)
            draw.ellipse([x_pred - 4, y_pred - 4, x_pred + 4, y_pred + 4], fill="red", outline="red")

        vis_path = results_dir / f"eval_sample_{i}.jpg"
        image.save(vis_path, quality=85)

    print(f"Visualizations: {results_dir} ({n_vis} samples)")

    return report


# ============================================================
# 主入口
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate memo-model-v1.5 coarse model")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint (overrides config)")
    parser.add_argument("--corner-only", action="store_true",
                        help="Evaluate corner-only model (no orientation head)")
    parser.add_argument("--dataset", choices=["letterbox", "cropped"], default="letterbox",
                        help="letterbox=全图letterbox数据集, cropped=旧正方形裁剪数据集")
    parser.add_argument("--split", type=str, default=None,
                        help="split 文件名(不含 .json), 如 letterbox_test_wide")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent

    # 加载配置
    config_path = project_root / args.config
    if config_path.exists():
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    else:
        config = {"train": {"img_size": 256}}

    # 检查点路径
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        if not checkpoint_path.is_absolute():
            checkpoint_path = project_root / checkpoint_path
    else:
        checkpoint_path = project_root / "models" / "checkpoints" / "coarse_best.pth"

    # 开始评估
    evaluate(config, str(checkpoint_path), corner_only=args.corner_only,
             dataset=args.dataset, split=args.split)
