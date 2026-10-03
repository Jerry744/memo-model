"""
check_rotation_labels.py — 旋转样本标签与图像的一致性检查

两部分:
  V1 叠图目检: 每个旋转各画一张 label 点叠加图, 存 logs/overlay_check/
  V2 边缘对齐评分: 标签四边形的边应落在图像梯度带上。
     对照组: 同一样本把标签点绕板中心旋转 90/180/270 的"错标签"。
     若真标签得分显著高于对照, 说明标签与图像一致; 若某个 rotation 的
     真标签不如其对照, 说明该旋转的标签变换算错了。

用法: C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe scripts/check_rotation_labels.py
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT = Path(__file__).resolve().parent.parent
OUR_SYMBOLS = {"\u2196": 0, "\u2197": 1, "\u2199": 2, "\u2198": 3}


def parse_quad(kp_list):
    corners = [None] * 4
    for kp in kp_list:
        labels = kp.get("keypointlabels", [])
        if not labels:
            continue
        s = labels[0].strip()
        if len(s) > 1:
            s = s[0]
        if s in OUR_SYMBOLS:
            corners[OUR_SYMBOLS[s]] = (kp["x"] / 100.0, kp["y"] / 100.0)
    return corners if all(c is not None for c in corners) else None


def edge_gradient_score(gray, p, n_samples=64):
    """沿四边形四条边采样, 取 |法向梯度| 均值 (边应落在明暗交界上)"""
    g = gray.astype(np.float32)
    h, w = g.shape
    total, cnt = 0.0, 0
    for i in range(4):
        x0, y0 = p[i]
        x1, y1 = p[(i + 1) % 4]
        for t in np.linspace(0.05, 0.95, n_samples // 4):
            x = (x0 + (x1 - x0) * t) * w
            y = (y0 + (y1 - y0) * t) * h
            # 边方向
            dx, dy = (x1 - x0) * w, (y1 - y0) * h
            L = math.hypot(dx, dy) + 1e-9
            # 法向偏移 ±2px 采样梯度
            nx, ny = -dy / L, dx / L
            xs, ys = x + nx * 2, y + ny * 2
            xd, yd = x - nx * 2, y - ny * 2
            if not (2 <= xs < w - 2 and 2 <= ys < h - 2 and 2 <= xd < w - 2 and 2 <= yd < h - 2):
                continue
            a = g[int(ys), int(xs)]
            b = g[int(yd), int(xd)]
            total += abs(a - b)
            cnt += 1
    return total / max(cnt, 1)


def flip_quad_v(p):
    """绕质心垂直翻转: 顶/底宽互换 = keystone 反号 (对照)"""
    cy = sum(q[1] for q in p) / 4
    return [(x, 2 * cy - y) for x, y in p]


def flip_quad_h(p):
    """绕质心水平翻转 (对照)"""
    cx = sum(q[0] for q in p) / 4
    return [(2 * cx - x, y) for x, y in p]


def main():
    anns = json.load(open(PROJECT / "data/annotations/letterbox_annotations.json", encoding="utf-8"))

    # 挑2个强梯形源, 各取 rot0/90/180/270 canonical
    by_src = {}
    for a in anns:
        if a["variant"]["kind"] != "canonical":
            continue
        by_src.setdefault(a["source"], {})[a["rotation"]] = a
    strong = []
    for src, rots in by_src.items():
        if set(rots) == {0, 90, 180, 270}:
            q = parse_quad(rots[0]["kp-1"])
            if q is None:
                continue
            tw = math.dist(q[0], q[1])
            bw = math.dist(q[2], q[3])
            k = abs((tw - bw) / (tw + bw + 1e-9))
            if k >= 0.1:
                strong.append((k, src, rots))
    strong.sort(reverse=True)
    print(f"强梯形源(可凑齐4旋转): {len(strong)}")

    # ---------- V1 叠图 ----------
    out_dir = PROJECT / "logs/overlay_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, src, rots in strong[:2]:
        for rot in [0, 90, 180, 270]:
            a = rots[rot]
            img = Image.open(PROJECT / "data/raw_letterbox" / Path(a["img"]).name).convert("RGB")
            q = parse_quad(a["kp-1"])
            d = ImageDraw.Draw(img)
            cols = ["red", "lime", "blue", "yellow"]  # TL TR BL BR
            pts = [(x * 256, y * 256) for x, y in q]
            d.polygon(pts, outline="white")
            for (x, y), c in zip(pts, cols):
                d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=c)
            fn = out_dir / f"ov_{src[:12]}_rot{rot}.png"
            img.save(fn)
        print(f"  [overlay] {src}  -> logs/overlay_check/ov_{src[:12]}_rot*.png")

    # ---------- V2 边缘对齐评分 ----------
    rng = np.random.default_rng(0)
    pool = [a for a in anns if a["variant"]["kind"] in ("canonical", "sqcrop", "fill")]
    picks = [pool[i] for i in rng.choice(len(pool), 400, replace=False)]
    rows_abs = {0: [], 90: [], 180: [], 270: []}
    rows_dec = {0: [], 90: [], 180: [], 270: []}
    for a in picks:
        q = parse_quad(a["kp-1"])
        if q is None:
            continue
        img_path = PROJECT / "data/raw_letterbox" / Path(a["img"]).name
        if not img_path.exists():
            continue
        gray = np.asarray(Image.open(img_path).convert("L"))
        s_true = edge_gradient_score(gray, q)
        rows_abs[a["rotation"]].append(s_true)
        tw = math.dist(q[0], q[1])
        bw = math.dist(q[2], q[3])
        k = abs((tw - bw) / (tw + bw + 1e-9))
        if k >= 0.06:
            # 梯形样本: 真标签 应显著优于 "keystone 反号" 对照
            s_dec = edge_gradient_score(gray, flip_quad_v(q))
            rows_dec[a["rotation"]].append((s_true, s_dec))

    print("\nV2a 绝对边缘对齐分 (按旋转; 若某旋转标签变换算错, 分数会塌):")
    for rot, rs in rows_abs.items():
        if not rs:
            continue
        t = np.array(rs)
        print(f"  rot{rot:3d}: n={len(rs):4d}  mean={t.mean():6.2f}  median={np.median(t):6.2f}")

    print("\nV2b 梯形样本 (|k|>=6%): 真标签 vs keystone反号对照:")
    print(f"  {'rot':>5s} {'n':>4s} {'真标签':>8s} {'反号对照':>8s} {'胜率':>6s}")
    for rot, rs in rows_dec.items():
        if not rs:
            continue
        t = np.array([r[0] for r in rs])
        d = np.array([r[1] for r in rs])
        win = float((t > d).mean())
        print(f"  {rot:5d} {len(rs):4d} {t.mean():8.2f} {d.mean():8.2f} {win:6.0%}")


if __name__ == "__main__":
    main()
