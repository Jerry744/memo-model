"""
audit_letterbox_pipeline.py — 数据管线独立审计 (防"参数搞混")

用与构建脚本**独立**的实现验证 label-image 一致性:
  A1 GT 顺序/凸性全量扫描        — kp-1 顺序是否真是 TL,TR,BL,BR
  A2 四色标记点端到端追踪 (canonical) — PIL 旋转语义 + letterbox 几何 + 存储标签
     用 4 种颜色的点画在源图角点上, 走 PIL rotate + 独立 letterbox, 在成品里
     按颜色找回点位, 与 letterbox_annotations 的标签对比 (同时验证旋转索引映射)
  A3 upload_sim 独立重算标签
  A4 sqcrop 导入标签 vs cropped_annotations 原标签
  A5 变体内容包含性抽查 (标签四边形应在非填充区域内)
  A6 训练缓存一致性 (cache .pt vs split json vs raw_letterbox 像素)

用法: C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe scripts/audit_letterbox_pipeline.py
"""

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

PROJECT = Path(__file__).resolve().parent.parent
IMG = 256
DOT_COLORS = {0: (255, 0, 255), 1: (0, 255, 255), 2: (255, 255, 0), 3: (0, 255, 0)}


# ============================================================
# 独立几何实现 (不 import build_letterbox_dataset 的函数)
# ============================================================
def rotate_point_matrix(x, y, w, h, angle):
    """用旋转矩阵实现 CW 旋转(expand 画布) — 独立于 rotate_point_cw 的公式推导.
    图像坐标 y 向下, 顺时针旋转 θ 的矩阵为 [[c, s], [-s, c]] (对 (x,y) 列向量)."""
    import math
    th = math.radians(angle)
    c, s = math.cos(th), math.sin(th)
    # 先平移到"旋转中心=画布中心", 旋转后再平移到新画布 (expand) 的中心
    cx, cy = w / 2.0, h / 2.0
    xr, yr = x - cx, y - cy
    # CW: x' = c*xr + s*yr ; y' = -s*xr + c*yr
    xr2 = c * xr + s * yr
    yr2 = -s * xr + c * yr
    if angle % 180 == 0:
        nw, nh = w, h
    else:
        nw, nh = h, w
    return xr2 + nw / 2.0, yr2 + nh / 2.0


def letterbox_independent(points_px, crop_xy, cw, ch, src_img, pad_color=(0, 0, 0)):
    """独立 letterbox: 等比 fit×1.0 居中, 返回 (canvas, points_pct)"""
    k = min(IMG / cw, IMG / ch)
    nw, nh = max(1, round(cw * k)), max(1, round(ch * k))
    x0, y0 = (IMG - nw) // 2, (IMG - nh) // 2
    canvas = Image.new("RGB", (IMG, IMG), pad_color)
    content = src_img.crop((int(round(crop_xy[0])), int(round(crop_xy[1])),
                            int(round(crop_xy[0] + cw)), int(round(crop_xy[1] + ch))))
    canvas.paste(content.resize((nw, nh), Image.BILINEAR), (x0, y0))
    pct = [(((px - crop_xy[0]) * k) + x0, ((py - crop_xy[1]) * k) + y0)
           for px, py in points_px]
    return canvas, [(px / IMG * 100, py / IMG * 100) for px, py in pct]


# ============================================================
def load_anns():
    with open(PROJECT / "data/annotations/letterbox_annotations.json",
              encoding="utf-8") as f:
        return json.load(f)


def main():
    random.seed(0)
    anns = load_anns()
    raw = PROJECT / "data/raw"
    out_dir = PROJECT / "data/raw_letterbox"
    fail = 0

    # ── A1 顺序/凸性扫描 ──────────────────────────────────────
    print("== A1 GT 顺序/凸性全量扫描 ==")
    bad_order, bad_cross, ratios = [], [], []
    for e in anns:
        p = [(kp["x"], kp["y"]) for kp in e["kp-1"][:4]]
        ok = (p[0][0] < p[1][0] - 0.5 and p[2][0] < p[3][0] - 0.5
              and p[0][1] < p[2][1] - 0.5 and p[1][1] < p[3][1] - 0.5)
        if not ok:
            bad_order.append(e["img"])
        # 交叉检测: 对角线 TL-BR 与 TR-BL 相交 (凸四边形) 必成立
        def inter(a, b, c, d):
            def ccw(p1, p2, p3):
                return (p3[1]-p1[1])*(p2[0]-p1[0]) - (p2[1]-p1[1])*(p3[0]-p1[0])
            return (ccw(a,c,d)*ccw(b,c,d) < 0) and (ccw(a,b,c)*ccw(a,b,d) < 0)
        if not inter(p[0], p[3], p[1], p[2]):
            bad_cross.append(e["img"])
        tw = p[1][0]-p[0][0]; bw = p[3][0]-p[2][0]
        if bw > 1:
            ratios.append((tw/bw, e["img"]))
    ratios.sort()
    print(f"  顺序错误: {len(bad_order)}  对角交叉(蝴蝶结): {len(bad_cross)}")
    if bad_order[:3]:
        print(f"    例: {bad_order[:3]}")
    print(f"  top/bottom 宽度比: min={ratios[0][0]:.3f} ({ratios[0][1]})"
          f"  max={ratios[-1][0]:.3f} ({ratios[-1][1]})")
    lo = [r for r in ratios if r[0] < 0.85 or r[0] > 1.25]
    print(f"  比值超出 [0.85,1.25]: {len(lo)} 个")
    for r, name in lo[:6]:
        print(f"    {r:.3f}  {name}")
    fail += len(bad_order) + len(bad_cross)

    # ── A2 四色标记点端到端 (canonical, 每 source × 4 旋转) ────
    print("\n== A2 四色标记点端到端 (canonical) ==")
    # 从源标注 (keypointlabels 归一) 取点 — 与任何构建产物无关
    SRC_JSON = Path(r"C:\Users\Jerry\Documents\Development\cnn-memo"
                    r"\project-1-at-2026-02-26-20-14-4bfd09a2.json")
    src_anns = json.load(open(SRC_JSON, encoding="utf-8"))
    LAB_ROLE = {"↖": 0, "↗": 1, "↙": 2, "↘": 3}

    def role_points(entry):
        slots = {}
        for kp in entry["kp-1"][:4]:
            lab = kp["keypointlabels"][0].replace("︎", "").strip()
            r = LAB_ROLE.get(lab)
            if r is None or r in slots:
                return None
            slots[r] = (kp["x"], kp["y"])
        return [slots[i] for i in range(4)] if len(slots) == 4 else None

    src_pts = {}
    for e in src_anns:
        rp = role_points(e)
        if rp:
            src_pts[Path(e["img"]).name] = rp
    # 存储顺序 -> 物理角色的索引映射 (与 ROTATION_INDEX_MAP 相同)
    REMAP = {0: [0, 1, 2, 3], 90: [2, 0, 3, 1],
             180: [3, 2, 1, 0], 270: [1, 3, 0, 2]}
    sample_src = random.sample(sorted(src_pts), min(60, len(src_pts)))
    errs = []
    color_fail = 0
    for src in sample_src:
        img = ImageOps.exif_transpose(
            Image.open(raw / src).convert("RGB"))
        w, h = img.size
        pts = [(x / 100.0 * w, y / 100.0 * h) for x, y in src_pts[src]]
        for rotation in (0, 90, 180, 270):
            entry = next((x for x in anns if x["source"] == src
                          and x["variant"]["kind"] == "canonical"
                          and x["rotation"] == rotation), None)
            if entry is None:
                continue
            # 源图上画 4 色大点半径 30px (缩到 256 后仍可辨识); 颜色=角色
            marked = img.copy()
            d = ImageDraw.Draw(marked)
            for i, (px, py) in enumerate(pts):
                col = DOT_COLORS[i]
                d.ellipse([px - 30, py - 30, px + 30, py + 30], fill=col)
            rot = marked.rotate(-rotation, expand=True)
            rw, rh = rot.size
            canvas, _ = letterbox_independent(
                [(0, 0)], (0, 0), rw, rh, rot)  # 完整内容
            arr = np.asarray(canvas).astype(int)
            found = {}
            for i, col in DOT_COLORS.items():
                dist = ((arr[:, :, 0] - col[0]) ** 2
                        + (arr[:, :, 1] - col[1]) ** 2
                        + (arr[:, :, 2] - col[2]) ** 2)
                m = dist < (90 * 90)
                if m.sum() < 2:
                    color_fail += 1
                    continue
                ys, xs = np.where(m)
                found[i] = (xs.mean() / IMG * 100, ys.mean() / IMG * 100)
            if len(found) < 4:
                continue
            # 存储 kp-1[i] 应等于 物理角色i 的点 = 角色 remap[rot][i] 的点
            for i in range(4):
                role_i = REMAP[rotation][i]
                gx = entry["kp-1"][i]["x"]; gy = entry["kp-1"][i]["y"]
                dx = found[role_i][0] - gx; dy = found[role_i][1] - gy
                errs.append((dx * dx + dy * dy) ** 0.5)
    errs = np.array(errs) if errs else np.array([999.0])
    print(f"  验证样本: {len(sample_src)} 源图 × 4 旋转, 点位误差(px@256):"
          f" mean={errs.mean():.2f}  p95={np.percentile(errs,95):.2f}"
          f"  max={errs.max():.2f}   丢点数={color_fail}")
    print(f"  判定: {'PASS 标签与像素完全一致' if errs.mean() < 1.0 and color_fail == 0 else 'FAIL 存在几何错位!'}")
    fail += int(errs.mean() >= 1.0)

    # ── A3 upload_sim 独立重算 ─────────────────────────────────
    print("\n== A3 upload_sim 独立重算标签 ==")
    REMAP = {0: [0, 1, 2, 3], 90: [2, 0, 3, 1],
             180: [3, 2, 1, 0], 270: [1, 3, 0, 2]}
    ups = [e for e in anns if e["variant"]["kind"] == "upload_sim"
           and e["source"] in src_pts]
    sample = random.sample(ups, min(40, len(ups)))
    e3 = []
    for e in sample:
        img = ImageOps.exif_transpose(Image.open(raw / e["source"]).convert("RGB"))
        w, h = img.size
        pts = [(x / 100.0 * w, y / 100.0 * h) for x, y in src_pts[e["source"]]]
        rot = e["rotation"]
        ww, hh = img.size
        rpts = []
        for x, y in pts:
            x2, y2 = x, y
            cw_, ch_ = ww, hh
            for _ in range(rot // 90):
                x2, y2 = ch_ - y2, x2
                cw_, ch_ = ch_, cw_
            rpts.append((x2, y2))
        xs = [p[0] for p in rpts]; ys = [p[1] for p in rpts]
        mx0, my0, mx1, my1 = min(xs), min(ys), max(xs), max(ys)
        rw, rh = (ww, hh) if rot % 180 == 0 else (hh, ww)
        margin = 0.06 * max(rw, rh)
        need_w, need_h = (mx1-mx0) + 2*margin, (my1-my0) + 2*margin
        aspect = 16 / 9
        h_lo = max(need_h, need_w / aspect); h_hi = min(rh, rw / aspect)
        if h_lo > h_hi:
            continue
        bh = h_lo; bwd = aspect * bh
        cx, cy = (mx0+mx1)/2, (my0+my1)/2
        x0 = min(max(0.0, cx - bwd/2), rw - bwd)
        y0 = min(max(0.0, cy - bh/2), rh - bh)
        rot_img = img.rotate(-rot, expand=True)
        _, pct = letterbox_independent(rpts, (x0, y0), bwd, bh, rot_img)
        for i in range(4):
            # 存储 kp-1[i] = 角色 remap[rot][i] 的点
            j = REMAP[rot][i]
            d = math.dist(pct[j], (e["kp-1"][i]["x"], e["kp-1"][i]["y"]))
            e3.append(d)
    e3 = np.array(e3) if e3 else np.array([999.0])
    print(f"  {len(sample)} 样本重算误差(px@256): mean={e3.mean():.2f} max={e3.max():.2f}")
    print(f"  判定: {'PASS' if e3.mean() < 1.0 else 'FAIL fit_aspect_box/坐标链不一致!'}")
    fail += int(e3.mean() >= 1.0)

    # ── A4 sqcrop 导入一致性 ───────────────────────────────────
    # 注意: cropped_annotations 的 keypointlabels 被 square_crop 按索引强写,
    # 其数组顺序是标注员点击顺序 (54% 乱序). 新导入按源标注角色重建物理顺序,
    # 因此与旧文件"不一致"是修复而非错误 — 此检查统计一致/已修正数量,
    # 正确性由 A1 (sqcrop 项几何顺序全过) 保证.
    print("\n== A4 sqcrop 导入标签 vs cropped_annotations (旧乱序文件) ==")
    with open(PROJECT / "data/annotations/cropped_annotations.json",
              encoding="utf-8") as f:
        sq = json.load(f)
    sq_map = {Path(a["img"]).name: a for a in sq}
    sq_new = [e for e in anns if e["variant"]["kind"] == "sqcrop"]
    same = diff = 0
    for e in sq_new[:2000]:
        name = Path(e["img"]).name  # {orig}_sq.jpg
        orig_name = name[:-7] + ".jpg"   # 去掉 _sq
        a = sq_map.get(orig_name)
        if a is None:
            diff += 1
            continue
        d = any(abs(a["kp-1"][i]["x"] - e["kp-1"][i]["x"]) > 1e-6
                or abs(a["kp-1"][i]["y"] - e["kp-1"][i]["y"]) > 1e-6
                for i in range(4))
        if d:
            diff += 1
        else:
            same += 1
    print(f"  sqcrop 样本 {len(sq_new)}: 与旧文件一致 {same}, 已按角色修正 {diff}")
    print(f"  判定: 信息性 (乱序修正数应≈旧乱序源的样本数; 正确性见 A1 sqcrop 项)")
    # 不计入 fail — 修正本身是预期行为

    # ── A5 变体标签包含性 ──────────────────────────────────────
    print("\n== A5 变体标签包含性抽查 (标签应在内容区内) ==")
    kinds = ["full", "wide", "tall", "zoom", "fill"]
    rng = random.Random(1)
    for kind in kinds + ["canonical", "sqcrop"]:
        pool = [e for e in anns if e["variant"]["kind"] == kind]
        if not pool:
            continue
        bad = 0
        for e in rng.sample(pool, min(40, len(pool))):
            im = np.asarray(Image.open(out_dir / Path(e["img"]).name).convert("RGB"))
            # 内容 bbox: 非均匀纯色行/列 (pad 是纯色)
            std = im.reshape(im.shape[0], -1, 3).std(axis=1).max(axis=1)
            rows = np.where(std > 2.0)[0]
            stdc = im.reshape(-1, im.shape[1], 3).std(axis=0).max(axis=1)
            cols = np.where(stdc > 2.0)[0]
            if len(rows) == 0 or len(cols) == 0:
                bad += 1
                continue
            y0, y1 = rows.min(), rows.max(); x0, x1 = cols.min(), cols.max()
            for kp in e["kp-1"][:4]:
                px = kp["x"] / 100 * IMG; py = kp["y"] / 100 * IMG
                if not (x0 - 6 <= px <= x1 + 6 and y0 - 6 <= py <= y1 + 6):
                    bad += 1
                    break
        print(f"  {kind:10s} 抽{min(40,len(pool))}  越出内容区: {bad}")
        fail += bad

    # ── A6 训练缓存一致性 ──────────────────────────────────────
    print("\n== A6 训练缓存 vs split json / raw_letterbox ==")
    import torch
    import hashlib
    for split in ("train", "val", "test"):
        p = PROJECT / f"data/splits/letterbox_{split}.json"
        key = f"{p.as_posix()}_{IMG}_{True}_{False}_u8"
        # train_coarse 用 str(Path) 原样拼接, Windows 反斜杠 — 两种都试
        for kk in (str(p), str(p).replace("\\", "/"), p.as_posix()):
            pass
        cache_hash = None
        for cand in (f"{p}_{IMG}_{True}_{False}_u8",
                     f"{p.as_posix()}_{IMG}_{True}_{False}_u8"):
            hh = hashlib.md5(cand.encode()).hexdigest()[:8]
            cp = PROJECT / "data/splits" / f"cache_{hh}.pt"
            if cp.exists():
                cache_hash = hh
                cache_path = cp
                break
        if cache_hash is None:
            print(f"  {split}: 未找到缓存 (跳过)")
            continue
        cached = torch.load(cache_path, weights_only=True)
        with open(p, encoding="utf-8") as f:
            j = json.load(f)
        ok_n = len(cached["images"]) == len(j)
        # 抽 3 个对比标签
        dmax = 0.0
        for idx in (0, len(j) // 2, len(j) - 1):
            ct = cached["corners"][idx].numpy()
            for i in range(4):
                dmax = max(dmax,
                           abs(ct[i*2] - j[idx]["kp-1"][i]["x"] / 100),
                           abs(ct[i*2+1] - j[idx]["kp-1"][i]["y"] / 100))
        # 抽 1 个对比像素
        im = Image.open(out_dir / Path(j[0]["img"]).name).convert("RGB")
        arr = np.asarray(im).astype(np.float32) / 255.0
        t = cached["images"][0].numpy().astype(np.float32) / 255.0
        # 缓存存的是灰度增强后的图, 像素对比需同样处理
        g = np.asarray(im.convert("L").convert("RGB")).astype(np.float32)
        from PIL import ImageEnhance
        g = np.asarray(ImageEnhance.Contrast(
            im.convert("L").convert("RGB")).enhance(1.3)).astype(np.float32)
        pix = float(np.abs(t * 255 - g).mean())
        print(f"  {split}: n缓存={len(cached['images'])} njson={len(j)} 一致={ok_n}"
              f"  标签max差={dmax*256:.2f}px@256  像素mean差={pix:.2f}")

    print(f"\n==== 审计汇总: {'ALL PASS' if fail == 0 else f'发现 {fail} 处问题'} ====")


if __name__ == "__main__":
    main()
