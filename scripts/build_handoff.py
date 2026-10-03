"""
build_handoff.py — 组装 Flutter+ONNX 交接包并生成黄金测试向量

流程:
  1. 用 dist/handoff/code/inference.py (随包参考实现) 对两条测试图跑完整管线
  2. 保存模型输入画布 (canvas PNG) 与期望输出 expected_outputs.json
  3. 拷贝 corner_net.py / export_onnx.py / PyTorch 权重
  4. 打包 dist/memo-model-v1.5-handoff.zip

用法: C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe scripts/build_handoff.py
"""

import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parent.parent
HANDOFF = PROJECT / "dist" / "handoff"
MODEL = HANDOFF / "model" / "coarse_v1.5.onnx"

sys.path.insert(0, str(HANDOFF / "code"))
import inference  # noqa: E402  (随包参考实现 = 生成期望值的同一份代码)


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])

    HANDOFF.mkdir(parents=True, exist_ok=True)
    (HANDOFF / "testdata").mkdir(exist_ok=True)
    (HANDOFF / "code").mkdir(exist_ok=True)

    # 测试图: A=9:16 竖图 (原尺寸), B=3:4 (半尺寸控制包体积)
    img_a_src = PROJECT / "evaluation/7a114443-11f5-481b-aa24-c6b181c4c4d8.JPG"
    img_b_src = PROJECT / "evaluation/IMG_2649.JPG"
    a = Image.open(img_a_src)
    b = Image.open(img_b_src)
    b = b.resize((b.size[0] // 2, b.size[1] // 2), Image.LANCZOS)

    vectors = []
    for name, im, fname in (
        ("vector_a_portrait_9x16", a, "vector_a_portrait_9x16.jpg"),
        ("vector_b_3x4", b, "vector_b_3x4.jpg"),
    ):
        im.convert("RGB").save(HANDOFF / "testdata" / fname, quality=92)
        img = Image.open(HANDOFF / "testdata" / fname)
        result = inference.predict(sess, img)

        # 模型输入画布 (float tensor * 255 = 原 uint8 画布)
        tensor, meta = inference.preprocess(img)
        canvas = (tensor[0].transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
        canvas_png = name.replace("vector_", "vector_") + "_canvas.png"
        Image.fromarray(canvas).save(HANDOFF / "testdata" / canvas_png)

        vectors.append({
            "name": name,
            "image_file": fname,
            "image_size": list(img.size),
            "canvas_png": canvas_png,
            "letterbox_meta": result["letterbox_meta"],
            "corners_canvas_raw": [round(v, 6) for v in result["corners_canvas_raw"]],
            "corners_normalized": [[round(x, 6), round(y, 6)]
                                   for x, y in result["corners_normalized"]],
            "corners_px": [[round(x, 2), round(y, 2)]
                           for x, y in result["corners_px"]],
            "orientation": round(result["orientation"], 6),
        })
        print(f"[vector] {name}: px={[list(map(lambda v: round(v, 1), p)) for p in result['corners_px']]}")

    with open(HANDOFF / "testdata" / "expected_outputs.json", "w", encoding="utf-8") as f:
        json.dump({
            "model": "coarse_v1.5.onnx",
            "tolerance": {
                "corners_canvas_raw_max_abs": 1e-4,
                "corners_px_per_point": 2.0,
            },
            "vectors": vectors,
        }, f, ensure_ascii=False, indent=2)
    print("[vector] expected_outputs.json saved")

    # 拷贝代码与权重
    shutil.copy2(PROJECT / "deployment/label_studio_backend/corner_net.py",
                 HANDOFF / "code/corner_net.py")
    shutil.copy2(PROJECT / "scripts/export_onnx.py", HANDOFF / "code/export_onnx.py")
    shutil.copy2(PROJECT / "models/checkpoints/memo-coarse-v1.5.pth",
                 HANDOFF / "model/memo-coarse-v1.5.pth")
    print("[copy] corner_net.py / export_onnx.py / memo-coarse-v1.5.pth")

    # 打包
    zip_path = PROJECT / "dist" / "memo-model-v1.5-handoff.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(HANDOFF.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(HANDOFF.parent).as_posix())
    size_mb = zip_path.stat().st_size / 1e6
    print(f"[zip] {zip_path}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
