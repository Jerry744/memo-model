"""
eval_transformer.py — HeatmapCornerNet-T 验收

口径与 eval_heatmap.py 逐位对齐 (其 eval_split/eval_real_photos 直接复用), 外加:
  - 基线对照: 同一 test split 上同时评 heatmap-v1 (coarse_best_heatmap.pth) 与 T 变体
  - 难例子集: 基线最差 10% L1 样本上两模型对比 (PLAN.md §5 验收 4, 注意力主考场)

用法:
  $env:PYTHONIOENCODING='utf-8'; python experiments/transformer/eval_transformer.py T1
"""

import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT / "experiments" / "heatmap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import eval_heatmap as eh  # noqa: E402  (复用口径: eval_split/eval_real_photos/load 语义)
from transformer_model import build_variant  # noqa: E402

BASE_CKPT = PROJECT / "models/checkpoints/coarse_best_heatmap.pth"


def load_variant(variant):
    ckpt = PROJECT / "models" / "checkpoints" / f"coarse_best_ht_{variant.lower()}.pth"
    state = torch.load(ckpt, map_location=eh.device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    m = build_variant(variant, pretrained=False)
    m.load_state_dict(state)
    return m.eval().to(eh.device)


def load_base():
    state = torch.load(BASE_CKPT, map_location=eh.device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    m = eh.HeatmapCornerNet(num_corners=4, pretrained=False)
    m.load_state_dict(state)
    return m.eval().to(eh.device)


def hard_subset_compare(base_recs, var_recs):
    """基线最差 10% L1 样本上, 变体 vs 基线"""
    by_img = {r["img"]: r for r in var_recs}
    pairs = [(r, by_img.get(r["img"])) for r in base_recs]
    pairs = [(b, v) for b, v in pairs if v is not None]
    l1s = np.array([b["l1"] for b, _ in pairs])
    thr = np.quantile(l1s, 0.9)
    hard = [(b, v) for (b, v), l in zip(pairs, l1s) if l >= thr]
    bl = np.array([b["l1"] for b, _ in hard])
    vl = np.array([v["l1"] for _, v in hard])
    print(f"\n[hard subset] 基线最差10% (L1>= {thr:.2f}px, n={len(hard)})")
    print(f"  base  L1: mean {bl.mean():.2f}  median {np.median(bl):.2f}")
    print(f"  {args_variant} L1: mean {vl.mean():.2f}  median {np.median(vl):.2f}")
    win = (vl < bl).mean() * 100
    print(f"  变体更准的样本占比: {win:.0f}%   mean 变化 {(vl.mean() - bl.mean()):+.2f}px")


def main():
    global args_variant
    args_variant = sys.argv[1] if len(sys.argv) > 1 else "T1"
    print(f"device: {eh.device}  variant: {args_variant}")

    base = load_base()
    var = load_variant(args_variant)

    print(f"\n===== baseline heatmap-v1 ({BASE_CKPT.name}) =====")
    base_recs = eh.eval_split(base, "letterbox_test", "E1-base")
    print(f"\n===== variant {args_variant} =====")
    var_recs = eh.eval_split(var, "letterbox_test", f"E1-{args_variant}")
    eh.eval_split(var, "letterbox_rot0_test", f"E2-{args_variant}")
    hard_subset_compare(base_recs, var_recs)

    eh.OUT_DIR = PROJECT / "evaluation" / f"annotated_ht_{args_variant.lower()}"
    eh.eval_real_photos(var)


if __name__ == "__main__":
    main()
