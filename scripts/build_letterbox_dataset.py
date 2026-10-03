"""
build_letterbox_dataset.py — letterbox 全图数据集构建脚本

思路（与部署对齐，消除"训练时按角点裁剪"的标签泄漏）:
1. 读取 Label Studio 导出的标注 JSON + data/raw 原始图片（不做产品居中裁剪）
2. 对每张图生成 4 个旋转版本 (0°/90°/180°/270°，顺时针)，角点按 ROTATION_INDEX_MAP
   重排，保证 ↖↗↙↘ 物理位置正确
3. 每个旋转版本生成:
   - canonical: 完整照片内容等比放入正方形画布居中（= 部署时 letterbox 的精确几何）
   - K 个随机变体: 随机内容裁切(full/wide/tall/zoom) × 随机缩放 s∈[0.5,1.0]
     × 随机位置 × 少量填充色变化 —— 覆盖"用户上传时产品任意位置/大小/画幅"
4. 输出 256×256 letterbox 图片 + 归一化角点标注（含溯源字段）

所有输出写入新路径, 不修改/覆盖 raw、raw_cropped、旧 splits、旧 annotations。

用法:
    C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe scripts/build_letterbox_dataset.py

参数见 argparse (--img-size / --variants-per-rotation / --seed 等)。
用固定 --seed 可完全复现。
"""

import argparse
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
from tqdm import tqdm

# 与 square_crop.py 相同: 旋转后重排角点, 保持 ↖↗↙↘ 物理位置顺序
# remap[i] = 新顺序第 i 个点取自旋转前的第几个
ROTATION_INDEX_MAP = {
    0:   [0, 1, 2, 3],
    90:  [2, 0, 3, 1],
    180: [3, 2, 1, 0],
    270: [1, 3, 0, 2],
}

CORNER_LABELS = ["↖︎", "↗︎", "↙︎", "↘︎"]

# 角点角色归一: Label Studio 导出的 kp-1 数组顺序随标注员点击顺序而变
# (实测 491 张源标注: 267 张顺时针 ↖↗↘↙ / 222 张 ↖↗↙↘ / 2 张杂序),
# 必须按 keypointlabels 归一到 [↖,↗,↙,↘], 否则角色错位污染全部派生样本
LABEL_ROLE = {"↖": 0, "↗": 1, "↙": 2, "↘": 3}


def normalize_kp_order(kp_list):
    """按 keypointlabels 归一为 [TL,TR,BL,BR] 顺序; 标签缺失/重复返回 None"""
    if not kp_list or len(kp_list) < 4:
        return None
    slots = {}
    for kp in kp_list[:4]:
        lab = kp.get("keypointlabels", [""])[0].replace("︎", "").strip()
        r = LABEL_ROLE.get(lab)
        if r is None or r in slots:
            return None
        slots[r] = kp
    return [slots[i] for i in range(4)]


def assign_physical_roles(points_pct):
    """把任意槽位顺序的 4 点归到物理 [TL,TR,BL,BR] (样本帧, 部署语义)。

    角色一律以**样本帧几何**为准, 不依赖来源文件的槽位/标签约定
    (cropped_annotations 的约定随生成器版本而变: 旧版按点击序 remap 存储,
    新版按物理序; 槽位/标签都不可信, 几何是唯一真值)。

    主判定 = reorder_corners_physical 算法 (中点 y 最小的边为顶边, 再按 x 分左右);
    交叉校验 = x+y 启发式 (TL=argmin(x+y), BR=argmax(x+y),
    TR=argmax(x-y), BL=argmin(x-y))。两者不一致 (极端滚转/退化形状) 返回 None。
    """
    p = list(points_pct)
    cx = sum(q[0] for q in p) / 4.0
    cy = sum(q[1] for q in p) / 4.0
    cyc = sorted(range(4), key=lambda i: math.atan2(p[i][1] - cy, p[i][0] - cx))
    best_e, best_y = 0, float("inf")
    for e in range(4):
        my = (p[cyc[e]][1] + p[cyc[(e + 1) % 4]][1]) / 2.0
        if my < best_y:
            best_y, best_e = my, e
    a, b = cyc[best_e], cyc[(best_e + 1) % 4]
    tl, tr = (a, b) if p[a][0] <= p[b][0] else (b, a)
    a, b = cyc[(best_e + 2) % 4], cyc[(best_e + 3) % 4]
    bl, br = (a, b) if p[a][0] <= p[b][0] else (b, a)
    s = [q[0] + q[1] for q in p]
    d = [q[0] - q[1] for q in p]
    heu = (s.index(min(s)), d.index(max(d)), d.index(min(d)), s.index(max(s)))
    if heu != (tl, tr, bl, br):
        return None
    return [p[tl], p[tr], p[bl], p[br]]

# 变体内容类型及概率:
#   full = 整张照片内容;   wide = 全宽横条 (模拟 16:9/21:9 画幅)
#   tall = 全高竖条 (模拟 3:4/9:16 画幅); zoom = 产品特写 (memo+小边距)
#   fill = memo 撑满画布 (贴边/撑满构图, 修复横向塌缩)
VARIANT_KINDS = ["full", "wide", "tall", "zoom", "fill"]
VARIANT_WEIGHTS = [0.22, 0.33, 0.15, 0.15, 0.15]

# 填充色: 黑为主 (与部署 letterbox 一致), 少量灰/白增强边缘对比鲁棒性
PAD_COLORS = [((0, 0, 0), 0.80), ((128, 128, 128), 0.10), ((255, 255, 255), 0.10)]


# ============================================================
# 几何工具
# ============================================================
def rotate_point_cw(x: float, y: float, w: float, h: float, angle: int):
    """连续坐标 (x,y) 在 w×h 画布中顺时针旋转 angle 度 (expand 画布)."""
    if angle == 0:
        return x, y
    if angle == 90:
        return h - y, x          # 新画布 h×w
    if angle == 180:
        return w - x, h - y
    if angle == 270:
        return y, w - x          # 新画布 h×w
    raise ValueError(f"不支持的旋转角度: {angle}")


def memo_bbox(points_px):
    xs = [p[0] for p in points_px]
    ys = [p[1] for p in points_px]
    return min(xs), min(ys), max(xs), max(ys)


def fit_aspect_box(bbox, img_w, img_h, aspect, margin):
    """
    求包含 memo bbox+margin、宽高比≈aspect 的最大可用裁切框。
    返回 (box, actual_aspect, ok)。ok=False 表示 aspect 约束不可行(已退化为 memo 紧致框)。
    """
    mx0, my0, mx1, my1 = bbox
    bw, bh = mx1 - mx0, my1 - my0
    need_w = bw + 2 * margin
    need_h = bh + 2 * margin

    # 可行性: 存在 w/h=aspect 且 w∈[need_w,W] h∈[need_h,H]
    h_lo = max(need_h, need_w / aspect)
    h_hi = min(img_h, img_w / aspect)
    if h_lo <= h_hi:
        h = h_lo
        w = aspect * h
        ok = True
    else:
        # 退化: 以 memo 紧致框为准 (尽量保持 aspect)
        w = min(img_w, max(need_w, need_h * aspect))
        h = min(img_h, max(need_h, w / aspect))
        w = max(w, min(img_w, h * aspect))  # 再贴近 aspect
        ok = False

    # 放置: 保证 memo 在框内, 其余随机
    cx, cy = (mx0 + mx1) / 2, (my0 + my1) / 2
    x0 = min(max(0.0, cx - w / 2), img_w - w)
    y0 = min(max(0.0, cy - h / 2), img_h - h)
    box = (x0, y0, x0 + w, y0 + h)
    return box, w / h, ok


def choose_pad_color(rng: random.Random):
    r = rng.random()
    acc = 0.0
    for color, p in PAD_COLORS:
        acc += p
        if r < acc:
            return color
    return PAD_COLORS[0][0]


# ============================================================
# 样本渲染
# ============================================================
def render_sample(img, points_px, crop_box, scale, pad_color, img_size, rng,
                  random_pos: bool):
    """
    从照片裁出 crop_box 内容, 等比缩放 scale×fit 后放入 img_size² 画布。
    random_pos=False 时居中 (canonical); True 时随机位置。
    返回 (canvas_image, points_pct)。
    """
    # 浮点框向外取整 (floor/ceil), 裁剪与坐标换算用同一取整框:
    # 只会外扩不会内缩, memo 必在框内, 且像素与标注一致
    crop_box = (math.floor(crop_box[0]), math.floor(crop_box[1]),
                math.ceil(crop_box[2]), math.ceil(crop_box[3]))
    cw = crop_box[2] - crop_box[0]
    ch = crop_box[3] - crop_box[1]

    k_fit = min(img_size / cw, img_size / ch)
    k = k_fit * scale
    new_w = max(1, round(cw * k))
    new_h = max(1, round(ch * k))

    content = img.crop(crop_box).resize((new_w, new_h), Image.BILINEAR)

    if random_pos:
        x0 = rng.randint(0, img_size - new_w) if img_size > new_w else 0
        y0 = rng.randint(0, img_size - new_h) if img_size > new_h else 0
    else:
        x0 = (img_size - new_w) // 2
        y0 = (img_size - new_h) // 2

    canvas = Image.new("RGB", (img_size, img_size), pad_color)
    canvas.paste(content, (x0, y0))

    # 角点: 裁切偏移 → 缩放 → 平移 → 归一化百分比
    points_pct = []
    for px, py in points_px:
        nx = ((px - crop_box[0]) * k) + x0
        ny = ((py - crop_box[1]) * k) + y0
        points_pct.append((nx / img_size * 100.0, ny / img_size * 100.0))

    return canvas, points_pct


def compute_orientation(points_pct):
    xs = [p[0] for p in points_pct]
    ys = [p[1] for p in points_pct]
    return 1 if (max(ys) - min(ys)) >= (max(xs) - min(xs)) else 0


def build_entry(img_filename, entry_id, points_pct, orientation, orig_entry,
                source, rotation, variant_meta, source_size):
    kp_list = []
    for i, (px, py) in enumerate(points_pct):
        kp_list.append({
            "x": px,
            "y": py,
            "width": 0.31859816806053365,
            "keypointlabels": [CORNER_LABELS[i]],
            "original_width": 0,
            "original_height": 0,
        })
    return {
        "img": f"/data/upload/1/{img_filename}",
        "id": entry_id,
        "kp-1": kp_list,
        "orientation": orientation,
        "source": source,
        "source_size": list(source_size),
        "rotation": rotation,
        "variant": variant_meta,
        "annotator": orig_entry.get("annotator"),
        "annotation_id": orig_entry.get("annotation_id"),
        "created_at": orig_entry.get("created_at"),
        "updated_at": orig_entry.get("updated_at"),
        "lead_time": orig_entry.get("lead_time"),
    }


# ============================================================
# 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="构建 letterbox 全图数据集")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--annotations", default=(
        r"C:\Users\Jerry\Documents\Development\cnn-memo"
        r"\project-1-at-2026-02-26-20-14-4bfd09a2.json"))
    parser.add_argument("--out-images", default="data/raw_letterbox")
    parser.add_argument("--out-json", default="data/annotations/letterbox_annotations.json")
    parser.add_argument("--discarded-json", default="data/annotations/letterbox_discarded.json")
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--variants-per-rotation", type=int, default=2,
                        help="每个旋转版本的随机变体数 (不含 canonical)")
    parser.add_argument("--scale-min", type=float, default=0.5,
                        help="变体内容缩放下限 (相对 fit 尺寸)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jpg-quality", type=int, default=95)
    parser.add_argument("--import-sqcrop", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="导入旧正方形裁剪样本(fills≈0.85-1.0 撑满 regime, 只读不改旧数据)")
    parser.add_argument("--preview-dir", default="data/preview_letterbox")
    parser.add_argument("--preview-count", type=int, default=24)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / args.raw_dir
    out_dir = project_root / args.out_images
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = project_root / args.preview_dir
    preview_dir.mkdir(parents=True, exist_ok=True)

    with open(args.annotations, encoding="utf-8") as f:
        annotations = json.load(f)
    print(f"标注条目: {len(annotations)}")

    rng = random.Random(args.seed)
    output_annotations = []
    discarded = []
    entry_id = 0
    preview_pool = []  # (img_path, entry) 供预览抽样

    for entry in tqdm(annotations, desc="构建样本"):
        basename = Path(entry["img"]).name
        stem = Path(basename).stem
        img_path = raw_dir / basename

        if not img_path.exists():
            discarded.append({"img": entry["img"], "reason": "图片文件不存在"})
            continue

        kp_list = normalize_kp_order(entry.get("kp-1", []))
        if kp_list is None:
            discarded.append({"img": entry["img"],
                              "reason": "角点角色标签缺失/重复 (标注错误)"})
            continue

        try:
            img = Image.open(img_path)
            img = ImageOps.exif_transpose(img).convert("RGB")
        except Exception as e:
            discarded.append({"img": entry["img"], "reason": f"无法打开: {e}"})
            continue

        img_w, img_h = img.size
        points_px = [(kp["x"] / 100.0 * img_w, kp["y"] / 100.0 * img_h) for kp in kp_list]

        for rotation in [0, 90, 180, 270]:
            # ── 顺时针旋转照片内容 (expand, 不裁切) ──
            rotated = img.rotate(-rotation, expand=True)
            if rotation == 0 or rotation == 180:
                rw, rh = img_w, img_h
            else:
                rw, rh = img_h, img_w

            remap = ROTATION_INDEX_MAP[rotation]
            rot_points = [rotate_point_cw(px, py, img_w, img_h, rotation)
                          for px, py in points_px]
            rot_points = [rot_points[i] for i in remap]
            bbox = memo_bbox(rot_points)

            # ── canonical: 完整内容等比居中, 黑填充 (部署 letterbox 精确一致) ──
            full_box = (0.0, 0.0, float(rw), float(rh))
            canvas, pct = render_sample(
                rotated, rot_points, full_box, 1.0, (0, 0, 0),
                args.img_size, rng, random_pos=False)
            entry_id += 1
            fname = f"{stem}_rot{rotation}_canonical.jpg"
            canvas.save(out_dir / fname, quality=args.jpg_quality)
            out = build_entry(fname, entry_id, pct, compute_orientation(pct),
                              entry, basename, rotation,
                              {"kind": "canonical", "scale": 1.0, "pad": [0, 0, 0],
                               "content_aspect": rw / rh, "aspect_ok": True},
                              (img_w, img_h))
            output_annotations.append(out)
            preview_pool.append((out_dir / fname, out))

            # ── upload_sim: 确定性 16:9 上传模拟 ──
            # 16:9 等比裁切框 (memo+6% 边距, 模拟常规拍摄取景) + 满尺寸居中
            # 黑填充 letterbox = 部署时用户上传 16:9 照片的精确几何。
            # memo 装不进 16:9 框时跳过 (该照片的 16:9 等效由 wide 变体的
            # 缩小放置覆盖)。
            box, casp, ok = fit_aspect_box(
                bbox, rw, rh, 16 / 9, margin=0.06 * max(rw, rh))
            if ok:
                canvas, pct = render_sample(
                    rotated, rot_points, box, 1.0, (0, 0, 0),
                    args.img_size, rng, random_pos=False)
                entry_id += 1
                fname = f"{stem}_rot{rotation}_upload_sim.jpg"
                canvas.save(out_dir / fname, quality=args.jpg_quality)
                out = build_entry(fname, entry_id, pct, compute_orientation(pct),
                                  entry, basename, rotation,
                                  {"kind": "upload_sim", "scale": 1.0,
                                   "pad": [0, 0, 0], "content_aspect": casp,
                                   "aspect_ok": True},
                                  (img_w, img_h))
                output_annotations.append(out)
                preview_pool.append((out_dir / fname, out))

            # ── 随机变体 ──
            for vi in range(args.variants_per_rotation):
                kind = rng.choices(VARIANT_KINDS, weights=VARIANT_WEIGHTS, k=1)[0]
                aspect_ok = True

                if kind == "full":
                    crop_box = full_box
                    content_aspect = rw / rh
                elif kind == "wide":
                    aspect = rng.uniform(1.5, 2.3)   # 16:9 ~ 21:9 画幅
                    crop_box, content_aspect, aspect_ok = fit_aspect_box(
                        bbox, rw, rh, aspect, margin=rng.uniform(0.02, 0.12) * rw)
                elif kind == "tall":
                    aspect = rng.uniform(0.45, 0.72)  # 9:16 ~ 3:4 画幅
                    crop_box, content_aspect, aspect_ok = fit_aspect_box(
                        bbox, rw, rh, aspect, margin=rng.uniform(0.02, 0.12) * rh)
                elif kind == "zoom":
                    mx0, my0, mx1, my1 = bbox
                    m = rng.uniform(0.02, 0.35) * max(mx1 - mx0, my1 - my0)
                    crop_box = (max(0.0, mx0 - m), max(0.0, my0 - m),
                                min(float(rw), mx1 + m), min(float(rh), my1 + m))
                    content_aspect = ((crop_box[2] - crop_box[0]) /
                                      (crop_box[3] - crop_box[1]))
                else:  # fill: memo 撑满画布 (scale 固定 1.0)
                    mx0, my0, mx1, my1 = bbox
                    m = rng.uniform(0.0, 0.04) * max(mx1 - mx0, my1 - my0)
                    crop_box = (max(0.0, mx0 - m), max(0.0, my0 - m),
                                min(float(rw), mx1 + m), min(float(rh), my1 + m))
                    content_aspect = ((crop_box[2] - crop_box[0]) /
                                      (crop_box[3] - crop_box[1]))

                scale = 1.0 if kind == "fill" else rng.uniform(args.scale_min, 1.0)
                pad_color = choose_pad_color(rng)
                canvas, pct = render_sample(
                    rotated, rot_points, crop_box, scale, pad_color,
                    args.img_size, rng, random_pos=True)

                for px, py in pct:
                    assert 0.0 <= px <= 100.0 and 0.0 <= py <= 100.0, \
                        f"坐标越界: {basename} rot{rotation} {kind} ({px},{py})"

                entry_id += 1
                fname = f"{stem}_rot{rotation}_v{vi}.jpg"
                canvas.save(out_dir / fname, quality=args.jpg_quality)
                out = build_entry(fname, entry_id, pct, compute_orientation(pct),
                                  entry, basename, rotation,
                                  {"kind": kind, "scale": scale,
                                   "pad": list(pad_color),
                                   "content_aspect": content_aspect,
                                   "aspect_ok": aspect_ok},
                                  (img_w, img_h))
                output_annotations.append(out)
                preview_pool.append((out_dir / fname, out))

    # ── 导入旧正方形裁剪样本 (撑满 regime, 覆盖"产品贴边/撑满"构图) ──
    if args.import_sqcrop:
        sq_ann_path = project_root / "data" / "annotations" / "cropped_annotations.json"
        if sq_ann_path.exists():
            with open(sq_ann_path, encoding="utf-8") as f:
                sq_anns = json.load(f)
            stem_to_src = {p.stem: p.name for p in raw_dir.iterdir() if p.is_file()}
            src_sizes = {a["source"]: a["source_size"] for a in output_annotations}
            # 源条目仅作门禁 (角色完整性与主路径一致), 不参与角色推断:
            # cropped_annotations 的槽位/标签约定随生成器版本而变 (旧版按点击序
            # remap 存储, 新版按物理序), 一律按样本帧几何归一到物理
            # [TL,TR,BL,BR], 见 assign_physical_roles
            src_by_name = {Path(e["img"]).name: e for e in annotations}
            sq_dir = project_root / "data" / "raw_cropped"
            n_sq = 0
            for a in tqdm(sq_anns, desc="导入 sqcrop"):
                name = Path(a["img"]).name          # {stem}_rot{r}.jpg
                if "_rot" not in name:
                    continue
                stem, rot_s = name.rsplit("_rot", 1)
                rotation = int(rot_s.split(".")[0])
                src_name = stem_to_src.get(stem)
                src_entry = src_by_name.get(src_name)
                src_img = sq_dir / name
                if src_entry is None or src_img.exists() is False:
                    continue
                # 与主路径同源门禁: 角色标签缺失/重复的源不进数据集
                if normalize_kp_order(src_entry.get("kp-1", [])) is None:
                    continue
                pts = [(kp["x"], kp["y"]) for kp in a["kp-1"][:4]]
                slots = assign_physical_roles(pts)
                if slots is None:
                    discarded.append({"img": a["img"],
                                      "reason": "sqcrop 角色几何判定歧义 (跳过)"})
                    continue
                pct = [slots[i] for i in range(4)]
                # 裁剪图是 3000px 级方图, 存 256² 与训练分辨率一致
                im = Image.open(src_img).convert("RGB")
                im = im.resize((args.img_size, args.img_size), Image.BILINEAR)
                out_name = f"{name[:-4]}_sq.jpg"
                im.save(out_dir / out_name, quality=args.jpg_quality)
                entry_id += 1
                output_annotations.append(build_entry(
                    out_name, entry_id, pct, a.get("orientation", 0), a, src_name,
                    rotation,
                    {"kind": "sqcrop", "scale": 1.0, "pad": [0, 0, 0],
                     "content_aspect": 1.0, "aspect_ok": True},
                    src_sizes.get(src_name, (args.img_size, args.img_size))))
                n_sq += 1
            print(f"sqcrop 导入: {n_sq} 样本")

    # ── 全量语义校验: 槽 i 必须是样本帧物理角色 i (x+y 最小点 = TL) ──
    # 违反 = 构建逻辑错误, 中止写出; 几何歧义 (极端滚转) 样本保留
    # (其标签来自源标注角色变换, 优于几何判定), 仅计数报告
    n_viol = n_amb = 0
    for out in output_annotations:
        pts = [(kp["x"], kp["y"]) for kp in out["kp-1"][:4]]
        slots = assign_physical_roles(pts)
        if slots is None:
            n_amb += 1
            continue
        if any(abs(slots[i][0] - pts[i][0]) > 1e-6 or abs(slots[i][1] - pts[i][1]) > 1e-6
               for i in range(4)):
            n_viol += 1
            print(f"  [角色违反] {Path(out['img']).name}: {pts}")
    print(f"语义校验: 物理角色违反 {n_viol} / {len(output_annotations)}, "
          f"几何歧义 {n_amb} (保留)")
    assert n_viol == 0, f"物理角色违反 {n_viol} 条 — 数据集语义不一致, 中止写出"

    # ── 写标注 ──
    out_json_path = project_root / args.out_json
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(output_annotations, f, ensure_ascii=False, indent=1)

    discarded_path = project_root / args.discarded_json
    with open(discarded_path, "w", encoding="utf-8") as f:
        json.dump(discarded, f, ensure_ascii=False, indent=1)

    # ── 统计 ──
    kinds = {}
    for a in output_annotations:
        k = a["variant"]["kind"]
        kinds[k] = kinds.get(k, 0) + 1
    h = sum(1 for a in output_annotations if a["orientation"] == 0)
    v = len(output_annotations) - h
    print(f"\n输出样本: {len(output_annotations)}  (丢弃 {len(discarded)})")
    print(f"变体分布: {kinds}")
    print(f"朝向: 横={h}  竖={v}")
    print(f"图片目录: {out_dir}")
    print(f"标注文件: {out_json_path}")

    # ── 预览 (画 GT 角点 + 内容边框) ──
    rng2 = random.Random(args.seed + 1)
    previews = preview_pool[:12] + rng2.sample(
        preview_pool, min(args.preview_count, len(preview_pool)))
    for i, (img_path, ann) in enumerate(previews):
        im = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(im)
        s = args.img_size
        for j, kp in enumerate(ann["kp-1"][:4]):
            x, y = kp["x"] / 100.0 * s, kp["y"] / 100.0 * s
            draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill="green", outline="white")
        kind = ann["variant"]["kind"]
        draw.text((6, 4), f"{kind} rot{ann['rotation']} ori={ann['orientation']}",
                  fill="yellow")
        im.save(preview_dir / f"preview_{i:02d}_{kind}.jpg", quality=88)
    print(f"预览: {preview_dir} ({len(previews)} 张)")


if __name__ == "__main__":
    main()
