"""
bench_perf.py — 体积/时延基准: heatmap-v1 基线 vs T 变体 (PLAN.md §5 验收 6)

- 参数量 / ONNX 体积 (fp32)
- ONNX 导出 (复用 heatmap 的 HeatmapExportWrapper, 烘焙解码, 输出契约一致)
- ORT CPU 时延: 单线程 + 多线程各 100 次取中位数 (与 MODEL_SPEC 18.8ms 口径同机可比)

用法:
  $env:PYTHONIOENCODING='utf-8'; python experiments/transformer/bench_perf.py T1
"""

import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT / "experiments" / "heatmap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from export_onnx import HeatmapExportWrapper  # noqa: E402
from heatmap_model import HeatmapCornerNet  # noqa: E402
from transformer_model import build_variant  # noqa: E402

OUT_DIR = PROJECT / "models" / "checkpoints"


def load_state(p):
    state = torch.load(p, map_location="cpu", weights_only=True)
    return state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state


def export(model, path):
    m = HeatmapExportWrapper(model).eval()
    torch.onnx.export(
        m, torch.randn(1, 3, 256, 256), path,
        input_names=["input"], output_names=["corners", "orientation"],
        opset_version=17, dynamo=False)
    return path


def bench_onnx(path, threads, n=100, warmup=10):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    x = np.random.rand(1, 3, 256, 256).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"input": x})
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        sess.run(None, {"input": x})
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "T1"
    targets = [("baseline", None), (variant, variant)]
    results = {}
    for name, v in targets:
        if v is None:
            model = HeatmapCornerNet(4, pretrained=False)
            model.load_state_dict(load_state(PROJECT / "models/checkpoints/coarse_best_heatmap.pth"))
        else:
            model = build_variant(v, pretrained=False)
            model.load_state_dict(load_state(PROJECT / "models/checkpoints" / f"coarse_best_ht_{v.lower()}.pth"))
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        onnx_path = OUT_DIR / f"bench_{name}.onnx"
        export(model, onnx_path)
        size_mb = onnx_path.stat().st_size / 1e6
        t1 = bench_onnx(onnx_path, threads=1)
        t4 = bench_onnx(onnx_path, threads=4)
        results[name] = (n_params, size_mb, t1, t4)
        print(f"[{name}] params={n_params:,}  onnx={size_mb:.1f}MB  "
              f"ort_cpu 1thread {t1:.1f}ms  4thread {t4:.1f}ms", flush=True)

    b, v = results["baseline"], results[variant]
    print(f"\n[{variant} vs baseline]")
    print(f"  params:  {v[0] / b[0] * 100 - 100:+.1f}%")
    print(f"  onnx:    {v[1] / b[1] * 100 - 100:+.1f}%")
    print(f"  1thread: {v[2] / b[2] * 100 - 100:+.1f}%")
    print(f"  4thread: {v[3] / b[3] * 100 - 100:+.1f}%")


if __name__ == "__main__":
    main()
