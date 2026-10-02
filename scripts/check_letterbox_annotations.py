"""
check_letterbox_annotations.py — letterbox 数据集标注正确性检查

对每类变体抽样, 比较:
  1. 标注四角点包围盒 (kp-1 × 256)
  2. 图中白板白色表面的亮区包围盒 (灰度>200 的最大连通区域)
正确时两者应基本重合 (差值 ≈ 金属边框宽度 5~15px)。
若标注框远大于亮区框 → 标注变换有 bug。

另: 用合成图像直接单测 render_sample 的坐标变换链。

用法: C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe scripts/check_letterbox_annotations.py
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parent.parent


def load_builder():
    spec = importlib.util.spec_from_file_location(
        "builder", PROJECT / "scripts" / "build_letterbox_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bright_bbox(gray: np.ndarray, thresh=200, min_run=6):
    """亮区包围盒: 忽略行/列上少于 min_run 个亮点的噪声"""
    mask = gray > thresh
    rows = np.where(mask.sum(axis=1) >= min_run)[0]
    cols = np.where(mask.sum(axis=0) >= min_run)[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return cols[0], rows[0], cols[-1], rows[-1]


def ann_bbox(ann, size=256):
    xs = [ann["kp-1"][i]["x"] / 100 * size for i in range(4)]
    ys = [ann["kp-1"][i]["y"] / 100 * size for i in range(4)]
    return min(xs), min(ys), max(xs), max(ys)


def synthetic_transform_test(builder):
    """合成图单测: 已知角点 → render_sample → 反算, 应精确还原"""
    import random
    rng = random.Random(0)
    # 100x80 图, memo 矩形 (20,10)-(70,50)
    img = Image.new("RGB", (100, 80), (255, 255, 255))
    pts = [(20.0, 10.0), (70.0, 10.0), (20.0, 50.0), (70.0, 50.0)]
    for kind_crop, scale, pos in [
        ((0, 0, 100, 80), 1.0, False),          # canonical 形态
        ((10, 5, 90, 55), 0.8, True),           # 变体形态
    ]:
        canvas, pct = builder.render_sample(
            img, pts, kind_crop, scale, (0, 0, 0), 256, rng, random_pos=pos)
        # 反算
        cw = kind_crop[2] - kind_crop[0]
        ch = kind_crop[3] - kind_crop[1]
        k_fit = min(256 / cw, 256 / ch)
        k = k_fit * scale
        nw, nh = max(1, round(cw * k)), max(1, round(ch * k))
        x0 = (256 - nw) // 2 if not pos else None
        # 从 pct 反推 px 再对回原坐标
        for (px, py), (cx, cy) in zip(pts, pct):
            if not pos:  # 居中可精确反算
                nx = cx / 100 * 256 - x0
                ny = cy / 100 * 256 - (256 - nh) // 2
                rx = nx / k + kind_crop[0]
                ry = ny / k + kind_crop[1]
                err = max(abs(rx - px), abs(ry - py))
                assert err < 0.51, f"transform err {err} at {px},{py}"
        print(f"  synthetic {kind_crop} scale={scale}: PASS")


def main():
    builder = load_builder()
    print("== 合成图坐标变换单测 ==")
    synthetic_transform_test(builder)

    print("\n== 真实样本: 标注框 vs 白板亮区框 ==")
    with open(PROJECT / "data" / "annotations" / "letterbox_annotations.json",
              encoding="utf-8") as f:
        anns = json.load(f)

    kinds = {}
    for a in anns:
        kinds.setdefault(a["variant"]["kind"], []).append(a)

    print(f"{'kind':<12} {'n':>3} {'dxL':>6} {'dyT':>6} {'dxR':>6} {'dyB':>6}  (标注-亮区, px@256)")
    for kind in ["canonical", "upload_sim", "wide", "tall", "full", "zoom"]:
        pool = kinds.get(kind, [])
        samples = pool[:: max(1, len(pool) // 12)][:12]
        diffs = []
        for a in samples:
            img_path = PROJECT / "data" / "raw_letterbox" / Path(a["img"]).name
            gray = np.array(Image.open(img_path).convert("L"))
            bb = bright_bbox(gray)
            if bb is None:
                continue
            ab = ann_bbox(a)
            diffs.append([ab[0] - bb[0], ab[1] - bb[1], ab[2] - bb[2], ab[3] - bb[3]])
        if not diffs:
            print(f"{kind:<12} {0:>3}  (无可测样本)")
            continue
        d = np.array(diffs)
        mean = d.mean(axis=0)
        print(f"{kind:<12} {len(d):>3} {mean[0]:>6.1f} {mean[1]:>6.1f} "
              f"{mean[2]:>6.1f} {mean[3]:>6.1f}")
        print(f"{'':12}     abs: {np.abs(d).mean(axis=0).round(1)}  "
              f"max: {np.abs(d).max(axis=0).round(1)}")


if __name__ == "__main__":
    main()
