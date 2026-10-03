"""
eval_shape_slope.py — 形状保持度验收: 输出 keystone 对 GT 的回归斜率

口径与 analyze_perspective_distribution.py D2 一致 (过原点回归):
  斜率 ≈ 1 = 保形;  斜率 ≈ 0 = 压平成矩形。
同时报告 dy_top/dy_bot (水平对 y 差, 旋转不变的另一形状量) 与 L1 角点误差。

用途: 消融验证 (coarse_best_rot0.pth) vs v1.5 vs prod 的形状可学性对照。

用法:
  python scripts/eval_shape_slope.py --checkpoint models/checkpoints/coarse_best_rot0.pth
  python scripts/eval_shape_slope.py --checkpoint models/checkpoints/memo-coarse-v1.5.pth --split letterbox_test
"""

import argparse
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

_stub = types.ModuleType("label_studio_ml")
_sm = types.ModuleType("label_studio_ml.model")
_sr = types.ModuleType("label_studio_ml.response")


class LabelStudioMLBase:
    pass


class ModelResponse:
    def __init__(self, predictions=None):
        self.predictions = predictions


_sm.LabelStudioMLBase = LabelStudioMLBase
_sr.ModelResponse = ModelResponse
sys.modules["label_studio_ml"] = _stub
sys.modules["label_studio_ml.model"] = _sm
sys.modules["label_studio_ml.response"] = _sr

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "deployment" / "label_studio_backend"))

import torch  # noqa: E402
from torchvision import transforms  # noqa: E402

from corner_net import CornerNet  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUR_SYMBOLS = {"↖": 0, "↗": 1, "↙": 2, "↘": 3}


def parse_quad(kp_list):
    corners = [None] * 4
    for kp in kp_list:
        labels = kp.get("keypointlabels", [])
        if not labels:
            continue
        s = labels[0].strip()
        if len(s) > 1:
            s = s[0]
        if s in OUR_SYMBOLS:
            corners[OUR_SYMBOLS[s]] = (kp["x"] / 100.0, kp["y"] / 100.0)
    return corners if all(c is not None for c in corners) else None


def load(ckpt):
    state = torch.load(PROJECT / ckpt, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    w = state.get("orientation_head.2.weight")
    num_ori = int(w.shape[0]) if w is not None else 0
    m = CornerNet(num_outputs=8, num_orientations=num_ori, pretrained=False,
                  legacy_mode=False)
    m.load_state_dict(state, strict=False)
    return m.eval().to(device)


def gray_enhance(img):
    image = ImageOps.exif_transpose(img).convert("RGB")
    image = image.convert("L").convert("RGB")
    return ImageEnhance.Contrast(image).enhance(1.3)


@torch.no_grad()
def predict(model, canvas_img):
    t = transforms.ToTensor()(gray_enhance(canvas_img.resize((256, 256), Image.BILINEAR)))
    out = model(t.unsqueeze(0).to(device))
    c = out["corners"] if isinstance(out, dict) else out
    return c[0].detach().cpu().numpy()


def shape(q):
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = q
    tw = math.hypot(x1 - x0, y1 - y0)
    bw = math.hypot(x3 - x2, y3 - y2)
    k = (tw - bw) / (tw + bw + 1e-9) * 2.0
    dy_top = abs(y1 - y0) * 100
    dy_bot = abs(y3 - y2) * 100
    return k, dy_top, dy_bot


def slope0(g, o):
    g, o = np.asarray(g), np.asarray(o)
    denom = float((g * g).sum())
    return float((g * o).sum() / denom) if denom > 1e-6 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="letterbox_test")
    ap.add_argument("--limit", type=int, default=0, help="0=全量")
    args = ap.parse_args()

    print(f"device: {device}  checkpoint: {args.checkpoint}  split: {args.split}")
    model = load(args.checkpoint)

    anns = json.load(open(PROJECT / "data" / "splits" / f"{args.split}.json",
                          encoding="utf-8"))
    if args.limit and len(anns) > args.limit:
        idx = np.random.default_rng(0).choice(len(anns), args.limit, replace=False)
        anns = [anns[i] for i in idx]

    gk, ok, gdy_t, gdy_b, ody_t, ody_b, l1 = [], [], [], [], [], [], []
    n = 0
    for a in anns:
        q = parse_quad(a["kp-1"])
        if q is None:
            continue
        img_path = PROJECT / "data/raw_letterbox" / Path(a["img"]).name
        if not img_path.exists():
            continue
        c8 = predict(model, Image.open(img_path))
        oq = [(c8[i * 2], c8[i * 2 + 1]) for i in range(4)]
        g_k, g_dt, g_db = shape(q)
        o_k, o_dt, o_db = shape(oq)
        gk.append(g_k); ok.append(o_k)
        gdy_t.append(g_dt); gdy_b.append(g_db)
        ody_t.append(o_dt); ody_b.append(o_db)
        l1.append(float(np.mean(np.abs(np.array(oq) - np.array(q)))) * 256)
        n += 1

    gk, ok = np.array(gk), np.array(ok)
    print(f"\nn={n}")
    print(f"keystone 回归斜率 (过原点, 1=保形 0=压平): {slope0(gk, ok):+.2f}")
    print(f"  GT |k| mean={np.abs(gk).mean():.3f}   pred |k| mean={np.abs(ok).mean():.3f}")
    print(f"  keystone 相关: {np.corrcoef(gk, ok)[0, 1]:+.2f}")
    print(f"dy_top 斜率: {slope0(gdy_t, ody_t):+.2f}   (GT mean {np.mean(gdy_t):.1f}% -> pred {np.mean(ody_t):.1f}%)")
    print(f"dy_bot 斜率: {slope0(gdy_b, ody_b):+.2f}   (GT mean {np.mean(gdy_b):.1f}% -> pred {np.mean(ody_b):.1f}%)")
    print(f"L1 角点误差: mean={np.mean(l1):.2f}px  median={np.median(l1):.2f}px @256")

    # 按 |k| 分桶看传递
    print("\n按 GT |k| 分桶:")
    for lo, hi in [(0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 9.9)]:
        sel = (np.abs(gk) >= lo) & (np.abs(gk) < hi)
        if sel.sum() < 5:
            continue
        print(f"  |k|[{lo:.2f},{hi:.2f}): n={sel.sum():4d}  "
              f"GT {gk[sel].mean():+.3f} -> pred {ok[sel].mean():+.3f}  "
              f"斜率={slope0(gk[sel], ok[sel]):+.2f}")


if __name__ == "__main__":
    main()
