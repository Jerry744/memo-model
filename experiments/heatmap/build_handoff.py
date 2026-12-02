"""
build_handoff.py — 组装 heatmap-v1 Flutter+ONNX 交接包并生成黄金测试向量

流程:
  1. 拷贝 code (inference.py / heatmap_model.py / export_onnx.py) 与模型产物
  2. 用**随包 inference.py** (= 生成期望值的同一份代码) 对两条固定测试图跑完整管线
     (测试图与 v1.5 交接包相同, 便于开发同事 A/B 对照旧集成)
  3. 保存模型输入画布 (canvas PNG) 与 expected_outputs.json (含热图峰/offset 调试字段)
  4. 拷贝 docs/, 打包 dist/memo-heatmap-v1-handoff.zip

前置: 先跑 experiments/heatmap/export_onnx.py 生成 ONNX (含数值校验)
用法: C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe experiments/heatmap/build_handoff.py
"""

import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
HANDOFF = PROJECT / "dist" / "handoff_heatmap"
MODEL = HANDOFF / "model" / "coarse_heatmap_v1.onnx"
MODEL_RAW = HANDOFF / "model" / "coarse_heatmap_v1_raw.onnx"
ZIP_PATH = PROJECT / "dist" / "memo-heatmap-v1-handoff.zip"
ZIP_PREFIX = "memo-heatmap-v1-handoff"


def main():
    import onnxruntime as ort

    if not MODEL.exists():
        sys.exit(f"[error] 先跑 export_onnx.py 生成 {MODEL}")
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    sess_raw = ort.InferenceSession(str(MODEL_RAW), providers=["CPUExecutionProvider"])

    for sub in ("testdata", "code", "model", "docs"):
        (HANDOFF / sub).mkdir(parents=True, exist_ok=True)

    # ── 1. 拷贝代码 (先拷贝, 再 import 随包副本生成期望值) ──
    for name in ("inference.py", "heatmap_model.py", "export_onnx.py"):
        shutil.copy2(HERE / name, HANDOFF / "code" / name)
    shutil.copy2(PROJECT / "models/checkpoints/coarse_best_heatmap.pth",
                 HANDOFF / "model/coarse_best_heatmap.pth")
    for name in ("README.md", "MODEL_SPEC.md", "CHANGES_heatmap_v1.md"):
        shutil.copy2(HERE / "docs" / name, HANDOFF / "docs" / name)
    print("[copy] code/ + model/ + docs/")

    sys.path.insert(0, str(HANDOFF / "code"))
    import inference  # noqa: E402  (随包参考实现 = 生成期望值的同一份代码)

    # ── 2. 黄金测试向量 (与 v1.5 交接包相同的两条测试图) ──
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

        # 模型输入画布 (float tensor * 255 = 原 uint8 画布, 纯模型测试用)
        tensor, meta = inference.preprocess(img)
        canvas = (tensor[0].transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
        canvas_png = name + "_canvas.png"
        Image.fromarray(canvas).save(HANDOFF / "testdata" / canvas_png)

        # 热图峰/offset 调试字段 (raw 图): 排查解码差异时逐步对照
        hm, off, _ = sess_raw.run(None, {"input": tensor})
        peaks, offsets = [], []
        for c in range(4):
            idx = int(hm[0, c].reshape(-1).argmax())
            iy, ix = divmod(idx, 64)
            peaks.append([ix, iy])
            offsets.append([round(float(off[0, 2 * c, iy, ix]), 6),
                            round(float(off[0, 2 * c + 1, iy, ix]), 6)])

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
            "heatmap_peaks": peaks,        # 调试: 各通道 argmax 峰 (ix, iy) @64x64
            "heatmap_offsets": offsets,    # 调试: 峰位 (dx, dy), 解码 x=(ix+dx)/64
        })
        print(f"[vector] {name}: px={[[round(v, 1) for v in p] for p in result['corners_px']]}")

    with open(HANDOFF / "testdata" / "expected_outputs.json", "w", encoding="utf-8") as f:
        json.dump({
            "model": "coarse_heatmap_v1.onnx",
            "tolerance": {
                "corners_canvas_raw_max_abs": 1e-4,
                "corners_px_per_point": 2.0,
            },
            "vectors": vectors,
        }, f, ensure_ascii=False, indent=2)
    print("[vector] expected_outputs.json saved")

    # ── 3. 打包 ──
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(HANDOFF.rglob("*")):
            if p.is_file():
                rel = p.relative_to(HANDOFF).as_posix()
                z.write(p, f"{ZIP_PREFIX}/{rel}")
    size_mb = ZIP_PATH.stat().st_size / 1e6
    print(f"[zip] {ZIP_PATH}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
