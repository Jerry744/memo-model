"""
square_crop.py — 正方形裁剪 + 旋转增强脚本

功能:
1. 读取 Label Studio 导出的标注 JSON 和原始图片
2. 根据四个角点标注，将竖版图片裁剪为正方形（以宽度为边长）
3. 对裁剪后的正方形图片生成 4 个旋转版本 (0°/90°/180°/270°)
4. 更新标注坐标，输出新的标注 JSON
"""

import json
import math
import os
from pathlib import Path

from PIL import Image, ImageOps
from tqdm import tqdm

# ── 路径配置 ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANNOTATION_PATH = Path(r"C:\Users\Jerry\Documents\Development\cnn-memo\project-1-at-2026-02-26-20-14-4bfd09a2.json")
RAW_IMG_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_IMG_DIR = PROJECT_ROOT / "data" / "raw_cropped"
OUTPUT_ANNOTATION_PATH = PROJECT_ROOT / "data" / "annotations" / "cropped_annotations.json"
DISCARDED_PATH = PROJECT_ROOT / "data" / "annotations" / "discarded.json"

# JPG 输出质量
JPG_QUALITY = 95

# 四个角点的识别顺序标签（必须与原始标注一致）
CORNER_LABELS = ["↖︎", "↗︎", "↙︎", "↘︎"]

# 角点角色归一: Label Studio 导出的 kp-1 数组顺序随标注员点击顺序而变
# (实测 491 张源标注: 267 张顺时针 ↖↗↘↙ / 222 张 ↖↗↙↘), 必须按 keypointlabels
# 归一到 [↖,↗,↙,↘], 否则角色错位污染全部派生样本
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

# 旋转索引重映射表: rotation_remap[angle] = [新顺序中第i个点取自原始的第几个]
# 确保旋转后 ↖↗↙↘ 的物理位置正确，识别顺序保持不变
# (原始 = normalize_kp_order 归一后的 [TL,TR,BL,BR])
ROTATION_INDEX_MAP = {
    0:   [0, 1, 2, 3],  # 无变化
    90:  [2, 0, 3, 1],  # 90° CW: ↖←↙, ↗←↖, ↙←↘, ↘←↗
    180: [3, 2, 1, 0],  # 180°: ↖←↘, ↗←↙, ↙←↗, ↘←↖
    270: [1, 3, 0, 2],  # 270° CW: ↖←↗, ↗←↘, ↙←↖, ↘←↙
}

# 输出约定: kp-1 数组槽 i = 样本帧物理角色 i ([TL,TR,BL,BR]),
# keypointlabels 按槽强写 (与数组一致)。
# 注意: 磁盘上的 data/annotations/cropped_annotations.json 是**旧版**(无 normalize)
# 的产物, 槽位随点击序 remap 存储、不可信; 下游 build_letterbox_dataset.py 的
# sqcrop 导入按 assign_physical_roles 几何归一读取, 不依赖本约定。
# 用现行 square_crop.py 重新生成中间文件时下游无需改造 (几何归一两种约定通吃),
# 但请按"老数据保留"原则不要直接覆盖旧中间文件/旧 raw_cropped。


def extract_basename(img_path: str) -> str:
    """从 /data/upload/1/xxx.jpeg 这样的路径中提取文件名"""
    return os.path.basename(img_path)


def convert_pct_to_pixels(kp_list, orig_width, orig_height):
    """将百分比坐标转换为绝对像素坐标"""
    points = []
    for kp in kp_list:
        px = kp["x"] / 100.0 * orig_width
        py = kp["y"] / 100.0 * orig_height
        points.append((px, py))
    return points


def find_square_crop_y(points, img_width, img_height):
    """
    寻找最优的裁剪 y_start，使得 W×W 正方形包含所有四个角点。
    返回 (y_start, reason)，若无法裁剪则 reason 非空。
    """
    ys = [p[1] for p in points]
    min_y = min(ys)
    max_y = max(ys)

    # 四个点的垂直跨度超过宽度，无法放入正方形
    if (max_y - min_y) > img_width:
        return None, f"垂直跨度 {max_y - min_y:.1f} > 宽度 {img_width}"

    # 居中放置
    y_center = (min_y + max_y) / 2.0
    y_start = y_center - img_width / 2.0

    # 边界限制
    y_start = max(0, min(y_start, img_height - img_width))

    # 验证所有点都在裁剪区域内
    y_end = y_start + img_width
    for px, py in points:
        if not (0 <= px <= img_width and y_start <= py <= y_end):
            # 尝试微调
            if py < y_start:
                y_start = max(0, py)
            elif py > y_end:
                y_start = min(py - img_width, img_height - img_width)
            y_end = y_start + img_width
            # 再次验证
            ok = all(
                0 <= p[0] <= img_width and y_start <= p[1] <= y_end
                for p in points
            )
            if not ok:
                return None, "微调后仍有角点在裁剪区域外"
            break

    return y_start, ""


def rotate_point(x, y, side, angle):
    """
    在正方形图像中旋转点坐标。
    返回旋转后的 (x_px, y_px)。
    """
    if angle == 0:
        return x, y
    elif angle == 90:
        # (x,y) → (S-y, x)
        return side - y, x
    elif angle == 180:
        # (x,y) → (S-x, S-y)
        return side - x, side - y
    elif angle == 270:
        # (x,y) → (y, S-x)
        return y, side - x
    else:
        raise ValueError(f"不支持的旋转角度: {angle}")


def compute_orientation(points_px, side):
    """
    根据四个角点的包围盒判断白板方向。
    0 = 横向 (bbox 宽 > 高), 1 = 纵向 (bbox 高 >= 宽)
    """
    xs = [p[0] for p in points_px]
    ys = [p[1] for p in points_px]
    bbox_w = max(xs) - min(xs)
    bbox_h = max(ys) - min(ys)
    return 1 if bbox_h >= bbox_w else 0


def build_annotation_entry(img_filename, new_id, points_pct, orientation, orig_entry):
    """构建一条新的标注记录"""
    kp_list = []
    for i, (px_pct, py_pct) in enumerate(points_pct):
        kp_list.append({
            "x": px_pct,
            "y": py_pct,
            "width": 0.31859816806053365,  # 保持原始标注宽度
            "keypointlabels": [CORNER_LABELS[i]],
            "original_width": 0,  # 将在下方填充
            "original_height": 0,
        })
    return {
        "img": f"/data/upload/1/{img_filename}",
        "id": new_id,
        "kp-1": kp_list,
        "orientation": orientation,
        "annotator": orig_entry.get("annotator"),
        "annotation_id": orig_entry.get("annotation_id"),
        "created_at": orig_entry.get("created_at"),
        "updated_at": orig_entry.get("updated_at"),
        "lead_time": orig_entry.get("lead_time"),
    }


def main():
    # ── 加载标注 ──────────────────────────────────────────────────────────
    with open(ANNOTATION_PATH, "r", encoding="utf-8") as f:
        annotations = json.load(f)
    print(f"共加载 {len(annotations)} 条标注")

    # ── 创建输出目录 ──────────────────────────────────────────────────────
    OUTPUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_ANNOTATION_PATH.parent.mkdir(parents=True, exist_ok=True)

    # ── 处理每张图片 ──────────────────────────────────────────────────────
    output_annotations = []
    discarded = []
    total = len(annotations)
    valid_count = 0
    output_count = 0

    for entry in tqdm(annotations, desc="处理图片"):
        basename = extract_basename(entry["img"])
        img_path = RAW_IMG_DIR / basename
        stem = Path(basename).stem  # 不含扩展名的文件名

        # 检查图片是否存在
        if not img_path.exists():
            discarded.append({
                "img": entry["img"],
                "reason": f"图片文件不存在: {img_path}",
            })
            continue

        # ── 读取图片并修正 EXIF 方向 ────────────────────────────────────
        try:
            img = Image.open(img_path)
            img = ImageOps.exif_transpose(img)
        except Exception as e:
            discarded.append({
                "img": entry["img"],
                "reason": f"无法打开图片: {e}",
            })
            continue

        img_w, img_h = img.size
        kp_list = normalize_kp_order(entry.get("kp-1", []))
        if kp_list is None:
            discarded.append({
                "img": entry["img"],
                "reason": "角点角色标签缺失/重复 (标注错误)",
            })
            continue

        # ── 坐标转换: 百分比 → 像素 ────────────────────────────────────
        points_px = convert_pct_to_pixels(kp_list, img_w, img_h)

        # ── 寻找正方形裁剪区域 ─────────────────────────────────────────
        y_start, reason = find_square_crop_y(points_px, img_w, img_h)
        if y_start is None:
            discarded.append({
                "img": entry["img"],
                "reason": reason,
            })
            continue

        # ── 裁剪正方形 ─────────────────────────────────────────────────
        square = img.crop((0, y_start, img_w, y_start + img_w))
        side = img_w  # 正方形边长 = 原图宽度

        # ── 计算裁剪后的像素坐标（相对于正方形） ──────────────────────
        cropped_points_px = [(px, py - y_start) for px, py in points_px]

        valid_count += 1

        # ── 生成 4 个旋转版本 ──────────────────────────────────────────
        for angle in [0, 90, 180, 270]:
            # 旋转图片
            if angle == 0:
                rotated_img = square
            else:
                # PIL rotate 是逆时针，所以负值 = 顺时针
                rotated_img = square.rotate(-angle, expand=False)

            # 旋转后的新坐标（像素）
            rotated_points_px = [
                rotate_point(px, py, side, angle)
                for px, py in cropped_points_px
            ]

            # 根据旋转角度重映射索引，保持 ↖↗↙↘ 识别顺序
            remap = ROTATION_INDEX_MAP[angle]
            remapped_points_px = [rotated_points_px[i] for i in remap]

            # 判断方向
            orientation = compute_orientation(remapped_points_px, side)

            # 转回百分比
            points_pct = [
                (px / side * 100.0, py / side * 100.0)
                for px, py in remapped_points_px
            ]

            # 构建标注条目
            out_filename = f"{stem}_rot{angle}.jpg"
            new_id = output_count + 1
            ann_entry = build_annotation_entry(
                out_filename, new_id, points_pct, orientation, entry,
            )
            # 更新 original_width / original_height 为裁剪后的正方形尺寸
            for kp in ann_entry["kp-1"]:
                kp["original_width"] = side
                kp["original_height"] = side

            output_annotations.append(ann_entry)
            output_count += 1

            # 保存图片
            out_img_path = OUTPUT_IMG_DIR / out_filename
            rotated_img.save(str(out_img_path), "JPEG", quality=JPG_QUALITY)

    # ── 保存标注文件 ──────────────────────────────────────────────────────
    with open(OUTPUT_ANNOTATION_PATH, "w", encoding="utf-8") as f:
        json.dump(output_annotations, f, ensure_ascii=False, indent=2)

    # ── 保存丢弃记录 ─────────────────────────────────────────────────────
    with open(DISCARDED_PATH, "w", encoding="utf-8") as f:
        json.dump(discarded, f, ensure_ascii=False, indent=2)

    # ── 输出统计 ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("处理完成！统计信息:")
    print(f"  输入总数:        {total}")
    print(f"  有效图片数:      {valid_count}")
    print(f"  丢弃数:          {len(discarded)}")
    print(f"  输出图片数:      {output_count}  (≈{valid_count}×4 = {valid_count * 4})")
    print(f"  输出标注数:      {len(output_annotations)}")
    print("=" * 60)
    print(f"裁剪图片目录:      {OUTPUT_IMG_DIR}")
    print(f"标注文件:          {OUTPUT_ANNOTATION_PATH}")
    print(f"丢弃记录:          {DISCARDED_PATH}")


if __name__ == "__main__":
    main()
