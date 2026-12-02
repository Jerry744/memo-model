"""
export_onnx.py — 导出 HeatmapCornerNet (heatmap-v1) 为 ONNX (Flutter/移动端用)

两个产物:
  1. coarse_heatmap_v1.onnx      烘焙解码的主模型 —— 输出契约与 v1.5 **完全一致**
     corners (1,8) + orientation (1,1), App 侧可直接替换 .onnx 文件
  2. coarse_heatmap_v1_raw.onnx  原始三头 (heatmap/offset/orientation) —— 调试用

图结构: input (1,3,256,256) float32 [0,1] NCHW RGB
        -> MobileNetV2 FPN-lite -> heatmap(4ch)/offset(8ch)/ori
        -> [烘焙] argmax 峰 + offset 亚像素 -> sigmoid? -> clamp -> corners (1,8)
输出:   corners     (1,8)  [x0,y0,...,x3,y3] 归一化到 letterbox 画布 [0,1]
        orientation (1,1)  sigmoid, 1=竖向 0=横向

校验: onnxruntime vs PyTorch 在随机/全零/真实画布输入上对比, 最大绝对差 < 1e-5

用法: C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe experiments/heatmap/export_onnx.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
sys.path.insert(0, str(HERE))

from heatmap_model import HeatmapCornerNet, decode_corners  # noqa: E402


class HeatmapExportWrapper(nn.Module):
    """把热图解码 (argmax 峰 + offset) 烘焙进图, 输出契约与 CornerNet v1.5 一致"""

    def __init__(self, net: HeatmapCornerNet):
        super().__init__()
        self.net = net

    def forward(self, x):
        out = self.net(x)
        corners = decode_corners(out)
        return corners, out["orientation"]


def load_model(ckpt_path: Path) -> HeatmapCornerNet:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model = HeatmapCornerNet(num_corners=4, pretrained=False)
    model.load_state_dict(state)
    model.eval()
    return model


def verify(sess_path, ref_fn, inputs, names):
    import onnxruntime as ort
    sess = ort.InferenceSession(str(sess_path), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    for x in inputs:
        ref = ref_fn(x)
        ort_out = sess.run(None, {"input": x.numpy()})
        for o, r, nm in zip(ort_out, ref, names):
            d = float(np.abs(o - r.numpy()).max()) if r.numel() else 0.0
            max_diff = max(max_diff, d)
            if d >= 1e-5:
                print(f"  [warn] {nm}: max diff {d:.2e}")
    return max_diff


def main():
    ap = argparse.ArgumentParser(description="Export heatmap-v1 model to ONNX")
    ap.add_argument("--checkpoint",
                    default=str(PROJECT / "models/checkpoints/coarse_best_heatmap.pth"))
    ap.add_argument("--out-dir",
                    default=str(PROJECT / "dist/handoff_heatmap/model"))
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_main = out_dir / "coarse_heatmap_v1.onnx"
    out_raw = out_dir / "coarse_heatmap_v1_raw.onnx"

    model = load_model(Path(args.checkpoint))
    wrapper = HeatmapExportWrapper(model).eval()
    dummy = torch.rand(1, 3, 256, 256)

    torch.onnx.export(
        wrapper, dummy, str(out_main),
        input_names=["input"],
        output_names=["corners", "orientation"],
        opset_version=args.opset,
        dynamo=False,
    )
    print(f"[export] ONNX (decode baked): {out_main}")

    torch.onnx.export(
        model, dummy, str(out_raw),
        input_names=["input"],
        output_names=["heatmap", "offset", "orientation"],
        opset_version=args.opset,
        dynamo=False,
    )
    print(f"[export] ONNX (raw heads):    {out_raw}")

    # ── 数值校验: onnxruntime vs PyTorch ──
    g = torch.Generator().manual_seed(0)
    inputs = [torch.rand(1, 3, 256, 256, generator=g),
              torch.rand(1, 3, 256, 256, generator=torch.Generator().manual_seed(1)),
              torch.zeros(1, 3, 256, 256)]
    # 真实画布 (若 testdata 已生成则纳入校验)
    canvas_dir = PROJECT / "dist/handoff_heatmap/testdata"
    for p in sorted(canvas_dir.glob("*_canvas.png")):
        from PIL import Image
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        inputs.append(torch.from_numpy(arr.transpose(2, 0, 1)[None]))
        print(f"[verify] + real canvas {p.name}")

    def ref_main(x):
        with torch.no_grad():
            c, o = wrapper(x)
        return [c, o]

    def ref_raw(x):
        with torch.no_grad():
            out = model(x)
        return [out["heatmap"], out["offset"], out["orientation"]]

    d_main = verify(out_main, ref_main, inputs, ["corners", "orientation"])
    d_raw = verify(out_raw, ref_raw, inputs, ["heatmap", "offset", "orientation"])
    print(f"[verify] baked : max |ort - torch| = {d_main:.2e}  "
          f"{'PASS' if d_main < 1e-5 else 'FAIL'}")
    print(f"[verify] raw   : max |ort - torch| = {d_raw:.2e}  "
          f"{'PASS' if d_raw < 1e-5 else 'FAIL'}")

    summary = {
        "model": out_main.name,
        "model_raw": out_raw.name,
        "input": {"name": "input", "shape": [1, 3, 256, 256],
                  "dtype": "float32", "layout": "NCHW",
                  "value_range": "[0,1] (uint8/255)",
                  "color": "RGB", "preprocess": "与 v1.5 相同 (灰度增强+letterbox), 见 docs/MODEL_SPEC.md"},
        "outputs": {
            "corners": {"shape": [1, 8],
                        "semantics": "归一化到 letterbox 画布 [0,1]; [x0,y0,x1,y1,x2,y2,x3,y3];"
                                     " 训练语义=物理 [TL,TR,BL,BR], 推理端仍建议做物理顺序重排;"
                                     " 热图解码已烘焙在图内 (argmax 峰+offset)"},
            "orientation": {"shape": [1, 1],
                            "semantics": "sigmoid; 1=竖向(产品高>=宽), 0=横向; 可选消费"},
        },
        "raw_outputs (debug)": {
            "heatmap": {"shape": [1, 4, 64, 64], "semantics": "角点热图 logits, 通道=↖↗↙↘"},
            "offset": {"shape": [1, 8, 64, 64], "semantics": "峰值亚像素偏移 (dx,dy) 各角"},
        },
        "opset": args.opset,
        "verify_max_abs_diff": {"baked": d_main, "raw": d_raw},
        "decode": "x=(ix+dx)/64, y=(iy+dy)/64 (argmax 峰 + offset, clamp[0,1]); 已含在主模型图内",
    }
    with open(out_dir / "onnx_io_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[export] IO summary: {out_dir / 'onnx_io_summary.json'}")


if __name__ == "__main__":
    main()
