"""
inference.py — memo coarse heatmap-v1 参考推理实现
=================================================

本文件是 Flutter + ONNX 移植的**权威规格**: 每个函数的算术细节都必须
在 Dart 侧一字不差地对应实现。随包附带 testdata/ 黄金测试向量用于验证。

**与 v1.5 的关系: 预处理/后处理完全相同, 输出契约完全相同。**
若 App 已完成 v1.5 (letterbox 管线) 集成, 本次只需替换 .onnx 模型文件。
热图解码 (argmax 峰 + offset) 已烘焙在主模型图内, 图输出就是
8 维角点 + orientation, 与 v1.5 逐字段一致。

管线 (与训练完全一致):
    原图 -> EXIF 转正 -> 灰度增强(contrast 1.3) -> letterbox 256x256 (黑填充)
         -> ONNX 前向 -> 画布归一化角点 -> 逆 letterbox -> 物理顺序重排
         -> 原图归一化/像素坐标 [TL,TR,BL,BR]

依赖: numpy, pillow, onnxruntime
用法: python inference.py <image.jpg> --model coarse_heatmap_v1.onnx [--json]
"""

import argparse
import json

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

IMG_SIZE = 256
CONTRAST_FACTOR = 1.3


# ============================================================
# 1. 预处理
# ============================================================
def preprocess(image: Image.Image):
    """
    返回 (input_tensor, letterbox_meta)

    input_tensor: float32 (1,3,256,256), NCHW RGB, 值域 [0,1]
    letterbox_meta: (pad_x, pad_y, content_w, content_h)  单位=画布像素

    步骤 (顺序不可变):
      a) EXIF 转正 (手机竖拍照片的原始像素是横的, 必须先转正)
      b) 转 RGB
      c) 灰度增强: 灰度化后转回三通道, 再做对比度增强
         out = (px - mean) * 1.3 + mean   (clamp 0..255)
         mean = 灰度图的均值 (三通道相同)
      d) letterbox: scale = min(256/w, 256/h)
         content_w = round(w*scale), content_h = round(h*scale)   (四舍五入)
         内容等比缩放到 (content_w, content_h) (双线性), 居中贴到 256x256 黑画布
         pad_x = (256 - content_w) // 2   (整数除法, 画布像素)
         pad_y = (256 - content_h) // 2
      e) 张量: uint8/255 -> float32, HWC -> CHW, 加 batch 维
    """
    image = ImageOps.exif_transpose(image).convert("RGB")

    gray = image.convert("L").convert("RGB")
    image = ImageEnhance.Contrast(gray).enhance(CONTRAST_FACTOR)

    w, h = image.size
    scale = min(IMG_SIZE / w, IMG_SIZE / h)
    content_w = max(1, round(w * scale))
    content_h = max(1, round(h * scale))
    content = image.resize((content_w, content_h), Image.BILINEAR)

    canvas = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (0, 0, 0))
    pad_x = (IMG_SIZE - content_w) // 2
    pad_y = (IMG_SIZE - content_h) // 2
    canvas.paste(content, (pad_x, pad_y))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = arr.transpose(2, 0, 1)[None]           # (1,3,256,256)
    return tensor, (pad_x, pad_y, content_w, content_h)


# ============================================================
# 2. 后处理
# ============================================================
def unletterbox_corners(corners, meta):
    """
    画布归一化角点 -> 原图归一化角点 [0,1] (EXIF 转正后的图)

    x_orig = (x_canvas * 256 - pad_x) / content_w
    y_orig = (y_canvas * 256 - pad_y) / content_h
    结果 clamp 到 [0,1]
    """
    pad_x, pad_y, content_w, content_h = meta
    out = []
    for i in range(4):
        x = (corners[i * 2] * IMG_SIZE - pad_x) / content_w
        y = (corners[i * 2 + 1] * IMG_SIZE - pad_y) / content_h
        out.append(min(max(x, 0.0), 1.0))
        out.append(min(max(y, 0.0), 1.0))
    return out


def reorder_corners_physical(corners):
    """
    4 角点按物理位置重排为 [TL, TR, BL, BR] (只改顺序, 不动点位)。

    模型输出的索引顺序在退化情形可能同水平对内左右互换, 此重排保证
    输出多边形永远是简单四边形 (不出现蝴蝶结)。heatmap-v1 训练标签已归一,
    正常情况下是恒等操作, 但作为防御必须保留。

    算法:
      1. 求 4 点质心 (cx, cy)
      2. 按 atan2(y-cy, x-cx) 绕质心循环排序 (注意屏幕坐标 y 向下)
      3. 4 条循环边中, 取中点 y 最小的边为"顶边"
      4. 顶边两端按 x 分左/右 -> TL, TR; 剩余两点按 x 分 -> BL, BR
    """
    import math
    pts = [(corners[i * 2], corners[i * 2 + 1]) for i in range(4)]
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    cyc = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))

    best_e, best_y = 0, float("inf")
    for e in range(4):
        my = (cyc[e][1] + cyc[(e + 1) % 4][1]) / 2.0
        if my < best_y:
            best_y, best_e = my, e

    a, b = cyc[best_e], cyc[(best_e + 1) % 4]
    top_left, top_right = (a, b) if a[0] <= b[0] else (b, a)
    a, b = cyc[(best_e + 2) % 4], cyc[(best_e + 3) % 4]
    bot_left, bot_right = (a, b) if a[0] <= b[0] else (b, a)

    out = []
    for p in (top_left, top_right, bot_left, bot_right):
        out.extend(p)
    return out


# ============================================================
# 3. 端到端推理
# ============================================================
def predict(session, image: Image.Image) -> dict:
    """完整管线。返回 dict (字段定义见 docs/MODEL_SPEC.md)"""
    import onnxruntime as ort  # noqa: F401  (类型提示用)
    tensor, meta = preprocess(image)
    corners_canvas, orientation = session.run(
        None, {"input": tensor})
    corners_canvas = corners_canvas[0].tolist()
    orientation_val = float(orientation[0][0])

    corners_norm = unletterbox_corners(corners_canvas, meta)
    corners_norm = reorder_corners_physical(corners_norm)

    W, H = ImageOps.exif_transpose(image.convert("RGB")).size
    corners_px = [[corners_norm[i * 2] * W, corners_norm[i * 2 + 1] * H]
                  for i in range(4)]
    return {
        "corners_normalized": [[corners_norm[i * 2], corners_norm[i * 2 + 1]]
                               for i in range(4)],   # [TL,TR,BL,BR] 原图归一化
        "corners_px": corners_px,                    # [TL,TR,BL,BR] 原图像素 (EXIF 转正后)
        "orientation": orientation_val,              # 1=竖向 0=横向 (可选)
        "letterbox_meta": list(meta),                # [pad_x, pad_y, content_w, content_h]
        "corners_canvas_raw": corners_canvas,        # 模型原始输出 (画布归一化, 重排前)
    }


def main():
    ap = argparse.ArgumentParser(description="memo coarse heatmap-v1 reference inference")
    ap.add_argument("image")
    ap.add_argument("--model", default="coarse_heatmap_v1.onnx")
    ap.add_argument("--json", action="store_true", help="只输出 JSON")
    args = ap.parse_args()

    import onnxruntime as ort
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    img = Image.open(args.image)
    result = predict(sess, img)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"corners [TL,TR,BL,BR] (px): "
              f"{[[round(x,1), round(y,1)] for x, y in result['corners_px']]}")
        print(f"orientation: {result['orientation']:.3f}")
        print(f"letterbox meta: {result['letterbox_meta']}")


if __name__ == "__main__":
    main()
