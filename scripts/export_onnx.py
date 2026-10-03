"""
export_onnx.py — 导出 coarse v1.5 模型为 ONNX (Flutter/移动端用)

- 输入:  models/checkpoints/memo-coarse-v1.5.pth (或 --checkpoint 指定)
- 输出:  --out 指定的 .onnx (默认 dist/handoff/model/coarse_v1.5.onnx)
         附带 onnx_io_summary.json (I/O 摘要)
- 校验:  onnxruntime 与 PyTorch 在随机/全零输入上前向对比, 最大绝对差 < 1e-5

图结构: input (1,3,256,256) float32 [0,1] NCHW RGB
        -> MobileNetV2 backbone -> AdaptiveAvgPool2d(1) -> fc
        -> sigmoid
输出:   corners     (1,8)  [x0,y0,...,x3,y3] 归一化到 letterbox 画布 [0,1]
        orientation (1,1)  sigmoid, 1=竖向(产品高>=宽) 0=横向

用法: C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe scripts/export_onnx.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "deployment" / "label_studio_backend"))
from corner_net import CornerNet  # noqa: E402


def load_model(ckpt_path: Path) -> CornerNet:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    n_ori = (state["orientation_head.2.weight"].shape[0]
             if "orientation_head.2.weight" in state else 0)
    model = CornerNet(num_outputs=8, num_orientations=n_ori,
                      pretrained=False, legacy_mode=False)
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser(description="Export coarse model to ONNX")
    ap.add_argument("--checkpoint",
                    default=str(PROJECT / "models/checkpoints/memo-coarse-v1.5.pth"))
    ap.add_argument("--out",
                    default=str(PROJECT / "dist/handoff/model/coarse_v1.5.onnx"))
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = load_model(Path(args.checkpoint))
    dummy = torch.rand(1, 3, 256, 256)

    torch.onnx.export(
        model, dummy, str(out_path),
        input_names=["input"],
        output_names=["corners", "orientation"],
        opset_version=args.opset,
        dynamo=False,
    )
    print(f"[export] ONNX saved: {out_path}")

    # ── 数值校验: onnxruntime vs PyTorch ──
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    for seed in (0, 1, 2):
        g = torch.Generator().manual_seed(seed)
        x = torch.rand(1, 3, 256, 256, generator=g)
        if seed == 2:
            x = torch.zeros(1, 3, 256, 256)
        with torch.no_grad():
            ref = model(x)
        ort_out = sess.run(None, {"input": x.numpy()})
        d1 = np.abs(ort_out[0] - ref["corners"].numpy()).max()
        d2 = (np.abs(ort_out[1] - ref["orientation"].numpy()).max()
              if ref["orientation"].numel() else 0.0)
        max_diff = max(max_diff, float(d1), float(d2))
    print(f"[verify] max |onnxruntime - pytorch| = {max_diff:.2e}  "
          f"{'PASS' if max_diff < 1e-5 else 'FAIL'}")

    summary = {
        "model": out_path.name,
        "input": {"name": "input", "shape": [1, 3, 256, 256],
                  "dtype": "float32", "layout": "NCHW",
                  "value_range": "[0,1] (uint8/255)",
                  "color": "RGB", "preprocess": "见 docs/MODEL_SPEC.md (灰度增强+letterbox)"},
        "outputs": {
            "corners": {"shape": [1, 8],
                        "semantics": "归一化到 letterbox 画布 [0,1]; [x0,y0,x1,y1,x2,y2,x3,y3];"
                                     " 训练语义=物理 [TL,TR,BL,BR], 推理端仍建议做物理顺序重排"},
            "orientation": {"shape": [1, 1],
                            "semantics": "sigmoid; 1=竖向(产品高>=宽), 0=横向; 可选消费"},
        },
        "opset": args.opset,
        "verify_max_abs_diff": max_diff,
    }
    with open(out_path.parent / "onnx_io_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[export] IO summary: {out_path.parent / 'onnx_io_summary.json'}")


if __name__ == "__main__":
    main()
