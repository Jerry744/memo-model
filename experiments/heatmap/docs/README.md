# memo coarse heatmap-v1 — Flutter + ONNX 交接包

交付日期: 2026-10-04　|　模型版本: **heatmap-v1**（架构换代，接替 v1.5）

## 这是什么

memo 产品定位（4 角点检测）模型的架构换代版本。**模型接口与 v1.5 完全一致**：若 App 已完成 v1.5（letterbox 管线）集成，本次**只需替换 .onnx 模型文件**，预处理/后处理一行都不用改。相对 v1.5 的变化全部在模型内部：角点从全局向量回归改为**空间热图解码**，修复了 v1.5 的已知限制 #1（真实透视梯形被压平成矩形），精度大幅提升。改动说明与性能对照见 `docs/CHANGES_heatmap_v1.md`；张量接口与算法的精确定义见 `docs/MODEL_SPEC.md`（移植时以该文档 + `code/inference.py` 为准）。

## 目录

```
memo-heatmap-v1-handoff/
├── README.md                     本文件
├── docs/
│   ├── CHANGES_heatmap_v1.md     改动说明 (先读这个)
│   └── MODEL_SPEC.md             接口规格 / 算法定义 / 容差
├── model/
│   ├── coarse_heatmap_v1.onnx        ONNX 模型, 解码已烘焙 (opset 17, 已与 PyTorch 数值校验)
│   ├── coarse_heatmap_v1_raw.onnx    原始热图/offset 三头 (仅调试用)
│   ├── coarse_best_heatmap.pth       PyTorch 权重 (备用/重新导出)
│   └── onnx_io_summary.json          输入输出摘要
├── code/
│   ├── inference.py              参考推理实现 (权威规格, onnxruntime 后端)
│   ├── heatmap_model.py          模型架构定义 (与训练一致)
│   └── export_onnx.py            ONNX 导出脚本 (含数值自校验)
└── testdata/
    ├── vector_a_portrait_9x16.jpg    黄金测试向量 A (9:16 竖图, 与 v1.5 包同图)
    ├── vector_b_3x4.jpg              黄金测试向量 B (3:4, 与 v1.5 包同图)
    ├── vector_*_canvas.png           对应的模型输入画布 (纯模型测试用)
    └── expected_outputs.json         两条向量的完整期望输出 (含热图峰/offset 调试字段)
```

## 快速验证 (Python, 5 分钟)

```bash
pip install onnxruntime pillow numpy
cd code
python inference.py ../testdata/vector_a_portrait_9x16.jpg \
    --model ../model/coarse_heatmap_v1.onnx --json
# 输出与 ../testdata/expected_outputs.json 对照 (容差见 MODEL_SPEC.md)
```

## 移植验收标准

1. **纯模型**: `vector_*_canvas.png` / 255 作为 `input` 前向，`corners_canvas_raw` 与期望差 < 1e-4；
2. **全管线**: 原图经完整预处理+后处理，`corners_px` 与期望差 ≤ 2 px（重实现双线性缩放的正常差异）；
3. 8 张真实上传照片的四边形均为简单四边形（无蝴蝶结、无塌缩）；**带透视的照片顶/底宽比应明显偏离 1.00**（本版特性：梯形保形，不再矩形化）。

> v1.5 集成过的同事注意：测试向量与 v1.5 包是**同两张图**，可直接 A/B 对照旧实现的输出差异（预期：角点误差更小、透视照片不再是完美矩形）。
