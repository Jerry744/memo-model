"""
eval_pose_shape.py — 方案A (旋转条件化解码) 验收

对 coarse_best_pose4.pth:
  E1 分割集 (letterbox_test 全量): 总体 L1 + keystone/dy 斜率 + 按旋转分桶斜率
  E2 旋转分类准确率 (argmax vs annotation rotation//90)
  E3 8 张真实照片 (部署语义管线): top/bot 比值 + 边角度, 对照 v1.5 的"全≈1.00/全≈0°"

验收线:
  - 各旋转桶 keystone 斜率 > 0.5 (rot0-ablation 同口径 0.57; v1.5 为 0.00)
  - 全量 L1 <= 5.5px @256 (v1.5 4.78; ablation 全量 12.41)
  - 旋转分类 acc > 0.98

用法:
  $env:PYTHONIOENCODING='utf-8'; ... python scripts/eval_pose_shape.py
"""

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
from model import (_preprocess_image, _reorder_corners_physical,  # noqa: E402
                   _unletterbox_corners)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUR_SYMBOLS = {"↖": 0, "↗": 1, "↙": 2, "↘": 3}

CKPT = PROJECT / "models/checkpoints/coarse_best_pose4.pth"
UPLOADS = Path(r"C:\Users\Jerry\Downloads\evaluate-images")
OUT_DIR = PROJECT / "evaluation" / "annotated_pose4"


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


def load_pose4():
    state = torch.load(CKPT, map_location=device, weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    assert "fc.0.weight" in state, "not a pose4 checkpoint (missing fc.0.weight)"
    n_pose = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("fc.")
                     and k.split(".")[1].isdigit())
    m = CornerNet(num_outputs=8, num_orientations=1, num_pose_classes=n_pose,
                  pretrained=False, legacy_mode=False)
    missing, unexpected = m.load_state_dict(state, strict=False)
    assert not missing, f"missing keys: {missing}"
    assert not unexpected, f"unexpected keys: {unexpected}"
    return m.eval().to(device)


def gray_enhance(img):
    image = ImageOps.exif_transpose(img).convert("RGB")
    image = image.convert("L").convert("RGB")
    return ImageEnhance.Contrast(image).enhance(1.3)


@torch.no_grad()
def predict_canvas(model, canvas_path):
    t = transforms.ToTensor()(gray_enhance(
        Image.open(canvas_path).resize((256, 256), Image.BILINEAR)))
    out = model(t.unsqueeze(0).to(device))
    c = out["corners"][0].cpu().numpy()
    return [(c[i * 2], c[i * 2 + 1]) for i in range(4)], out


def shape(q):
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = q
    tw = math.hypot(x1 - x0, y1 - y0)
    bw = math.hypot(x3 - x2, y3 - y2)
    k = (tw - bw) / (tw + bw + 1e-9) * 2
    return k, abs(y1 - y0) * 100, abs(y3 - y2) * 100


def slope0(g, o):
    g, o = np.asarray(g), np.asarray(o)
    d = float((g * g).sum())
    return float((g * o).sum() / d) if d > 1e-6 else float("nan")


def main():
    print(f"device: {device}")
    model = load_pose4()
    print(f"checkpoint: {CKPT.name}")

    # ---------- E1/E2 分割集 ----------
    anns = json.load(open(PROJECT / "data/splits/letterbox_test.json",
                          encoding="utf-8"))
    recs = []
    for a in anns:
        q = parse_quad(a["kp-1"])
        if q is None:
            continue
        p = PROJECT / "data/raw_letterbox" / Path(a["img"]).name
        if not p.exists():
            continue
        oq, out = predict_canvas(model, p)
        gk, gdt, gdb = shape(q)
        ok, odt, odb = shape(oq)
        recs.append({
            "gk": gk, "ok": ok, "gdt": gdt, "gdb": gdb, "odt": odt, "odb": odb,
            "l1": float(np.mean(np.abs(np.array(oq) - np.array(q)))) * 256,
            "rot": a["rotation"], "pose_ok": bool(
                out["rotation_logits"].argmax(1).item() == a["rotation"] // 90),
        })

    gk = np.array([r["gk"] for r in recs])
    ok = np.array([r["ok"] for r in recs])
    print(f"\nE1  letterbox_test  n={len(recs)}")
    print(f"  keystone slope: {slope0(gk, ok):+.2f}   (1=keep shape, 0=flatten)")
    print(f"  GT |k| mean {np.abs(gk).mean():.3f} -> pred {np.abs(ok).mean():.3f}")
    print(f"  dy_top slope: {slope0([r['gdt'] for r in recs], [r['odt'] for r in recs]):+.2f}"
          f"   dy_bot slope: {slope0([r['gdb'] for r in recs], [r['odb'] for r in recs]):+.2f}")
    l1s = np.array([r["l1"] for r in recs])
    print(f"  L1: mean {l1s.mean():.2f}px  median {np.median(l1s):.2f}px  <20px {(l1s < 20).mean() * 100:.0f}%")

    print("\n  按旋转分桶:")
    for rot in (0, 90, 180, 270):
        sel = [r for r in recs if r["rot"] == rot]
        sk = slope0([r["gk"] for r in sel], [r["ok"] for r in sel])
        l1r = np.mean([r["l1"] for r in sel])
        print(f"    rot{rot:3d}: n={len(sel):3d}  keystone slope {sk:+.2f}  L1 {l1r:.2f}px")

    acc = sum(r["pose_ok"] for r in recs) / len(recs)
    print(f"\nE2  rotation classification acc: {acc:.3f}")
    bad = [r for r in recs if not r["pose_ok"]]
    if bad:
        print(f"  misclassified: {len(bad)}")

    # ---------- E3 真实照片 ----------
    print("\nE3  8 real photos (deploy semantics)")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    files = sorted({p for p in UPLOADS.iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png")})
    for path in files:
        img = ImageOps.exif_transpose(Image.open(path).convert("RGB"))
        W, H = img.size
        tensor, lb = _preprocess_image(img, True)
        with torch.no_grad():
            out = model(tensor.to(device))
        raw = _unletterbox_corners(out["corners"][0].cpu().tolist(), lb)
        c8 = _reorder_corners_physical(raw)
        p = [(c8[i * 2] * 100, c8[i * 2 + 1] * 100) for i in range(4)]
        (x1, y1), (x2, y2), (x3, y3), (x4, y4) = p
        rt = (x2 - x1) / (x4 - x3) if abs(x4 - x3) > 1e-9 else float("nan")
        top_ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        bot_ang = math.degrees(math.atan2(y4 - y3, x4 - x3))
        print(f"  {path.name[:26]:26s} top/bot={rt:.3f}  top_ang {top_ang:+6.2f}  bot_ang {bot_ang:+6.2f}")
        records.append({"file": path.name, "size": [W, H],
                        "corners_pct": [[round(x, 2), round(y, 2)] for x, y in p],
                        "ratio_top_bot": rt, "top_angle_deg": top_ang,
                        "bot_angle_deg": bot_ang})
    with open(OUT_DIR / "predictions.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)
    print(f"\n[saved] {OUT_DIR / 'predictions.json'}")


if __name__ == "__main__":
    main()
