# ============================================================
# ONNX 导出脚本
# memo-model-v2
# ============================================================
# 
# 将训练好的 PyTorch 模型导出为 ONNX 格式
# 用于 Label Studio ML Backend 和生产环境部署
#
# 使用方式：
#   python deployment/onnx_export.py \
#       --checkpoint models/checkpoints/memo-v2-checkpoint_best.pth \
#       --output deployment/models/memo-v2.onnx \
#       --img-size 256
# ============================================================

import os
import argparse
import torch
from pathlib import Path

from models.mobilenetv3_unet import MobileNetV3UNet


def export_to_onnx(
    checkpoint_path: str,
    output_path: str,
    img_size: int = 256,
    opset_version: int = 17,
    simplify: bool = True
):
    """
    导出模型到 ONNX
    
    Args:
        checkpoint_path: PyTorch 检查点路径
        output_path: ONNX 输出路径
        img_size: 输入图像尺寸
        opset_version: ONNX opset 版本
        simplify: 是否使用 onnx-simplifier 简化模型
    """
    # --- 加载模型 ---
    print(f"[ONNX Export] Loading checkpoint: {checkpoint_path}")
    model = MobileNetV3UNet(backbone="mobilenetv3_large_100", pretrained=False)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()
    
    # --- 创建虚拟输入 ---
    dummy_input = torch.randn(1, 3, img_size, img_size)
    
    # --- 导出 ---
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"[ONNX Export] Exporting to {output_path}...")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["heatmap", "presence", "offset"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "heatmap": {0: "batch_size"},
            "presence": {0: "batch_size"},
            "offset": {0: "batch_size"}
        }
    )
    
    print(f"[ONNX Export] Export complete: {output_path}")
    
    # --- 简化（可选）---
    if simplify:
        try:
            import onnx
            from onnxsim import simplify
            
            print("[ONNX Export] Simplifying model...")
            onnx_model = onnx.load(str(output_path))
            simplified_model, check = simplify(onnx_model)
            
            if check:
                onnx.save(simplified_model, str(output_path))
                print("[ONNX Export] Simplification complete.")
            else:
                print("[ONNX Export] Simplification failed, using original model.")
        except ImportError:
            print("[ONNX Export] onnx-simplifier not installed, skipping simplification.")
    
    # --- 打印模型信息 ---
    import onnxruntime as ort
    session = ort.InferenceSession(str(output_path))
    print(f"\n[ONNX Export] Model Info:")
    print(f"  Input: {session.get_inputs()[0].name} (shape={session.get_inputs()[0].shape})")
    for i, out in enumerate(session.get_outputs()):
        print(f"  Output {i}: {out.name} (shape={out.shape})")


def main():
    parser = argparse.ArgumentParser(description="Export memo-model-v2 to ONNX")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to PyTorch checkpoint")
    parser.add_argument("--output", type=str, required=True, help="Output ONNX file path")
    parser.add_argument("--img-size", type=int, default=256, help="Input image size")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument("--no-simplify", action="store_true", help="Disable ONNX simplification")
    args = parser.parse_args()
    
    export_to_onnx(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        img_size=args.img_size,
        opset_version=args.opset,
        simplify=not args.no_simplify
    )


if __name__ == "__main__":
    main()
