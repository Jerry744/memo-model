"""
eval_heatmap.py — HeatmapCornerNet 验收 (口径与 eval_shape_slope / eval_pose_shape 逐位对齐)

  E1 letterbox_test 全量: L1 + keystone/dy 斜率 + 按旋转分桶 + 按 |k| 分桶 + orientation acc
  E2 letterbox_rot0_test: rot0 域对照 (champion=coarse_best_rot0 斜率 0.57 / L1 3.7)
  E3 8 张真实照片 (部署语义管线): top/bot 比 + 边角 + 叠图 -> evaluation/annotated_heatmap/

验收线 (PLAN.md §4):
  全量 L1 <= 4.0px 且四旋转桶均匀;  keystone 斜率 >= 0.55 (争取 mild/mod >= 0.7);
  orientation acc >= 0.95;  真实照片 top/bot 明显非 1.00。
  强桶 (|k|>=0.2, n 小) 不设硬指标。

用法:
  $env:PYTHONIOENCODING='utf-8'; python experiments/heatmap/eval_heatmap.py
"""

import json
import math
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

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

PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT / "deployment" / "label_studio_backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from torchvision import transforms  # noqa: E402

from model import (_preprocess_image, _reorder_corners_physical,  # noqa: E402
                   _unletterbox_corners)
from heatmap_model import HeatmapCornerNet, decode_corners  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUR_SYMBOLS = {"↖": 0, "↗": 1, "↙": 2, "↘": 3}
CKPT = PROJECT / "models/checkpoints/coarse_best_heatmap.pth"
UPLOADS = PROJECT / "evaluation"
OUT_DIR = PROJECT / "evaluation" / "annotated_heatmap"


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


def load():
    state = torch.load(CKPT, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    m = HeatmapCornerNet(num_corners=4, pretrained=False)
    m.load_state_dict(state)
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
    c8 = decode_corners(out)[0].cpu().numpy()
    ori = out["orientation"][0].cpu().item()
    return [(c8[i * 2], c8[i * 2 + 1]) for i in range(4)], ori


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


def eval_split(model, split, tag):
    anns = json.load(open(PROJECT / f"data/splits/{split}.json", encoding="utf-8"))
    recs = []
    for a in anns:
        q = parse_quad(a["kp-1"])
        if q is None:
            continue
        p = PROJECT / "data/raw_letterbox" / Path(a["img"]).name
        if not p.exists():
            continue
        oq, ori = predict_canvas(model, p)
        gk, gdt, gdb = shape(q)
        ok, odt, odb = shape(oq)
        recs.append({
            "img": Path(a["img"]).name,
            "gk": gk, "ok": ok, "gdt": gdt, "gdb": gdb, "odt": odt, "odb": odb,
            "l1": float(np.mean(np.abs(np.array(oq) - np.array(q)))) * 256,
            "rot": a["rotation"],
            "ori_ok": bool((ori > 0.5) == bool(a.get("orientation", 0))),
        })

    gk = np.array([r["gk"] for r in recs])
    ok = np.array([r["ok"] for r in recs])
    l1s = np.array([r["l1"] for r in recs])
    print(f"\n[{tag}] {split}  n={len(recs)}")
    print(f"  keystone slope: {slope0(gk, ok):+.2f}   (1=keep shape, 0=flatten)")
    print(f"  GT |k| mean {np.abs(gk).mean():.3f} -> pred {np.abs(ok).mean():.3f}"
          f"   corr {np.corrcoef(gk, ok)[0, 1]:+.2f}")
    print(f"  dy_top slope: {slope0([r['gdt'] for r in recs], [r['odt'] for r in recs]):+.2f}"
          f"   dy_bot slope: {slope0([r['gdb'] for r in recs], [r['odb'] for r in recs]):+.2f}")
    print(f"  L1: mean {l1s.mean():.2f}px  median {np.median(l1s):.2f}px  "
          f"<20px {(l1s < 20).mean() * 100:.0f}%")
    print(f"  orientation acc: {sum(r['ori_ok'] for r in recs) / len(recs):.3f}")

    print("  按旋转分桶:")
    for rot in (0, 90, 180, 270):
        sel = [r for r in recs if r["rot"] == rot]
        if not sel:
            continue
        sk = slope0([r["gk"] for r in sel], [r["ok"] for r in sel])
        print(f"    rot{rot:3d}: n={len(sel):3d}  keystone slope {sk:+.2f}  "
              f"L1 {np.mean([r['l1'] for r in sel]):.2f}px")

    print("  按 GT |k| 分桶:")
    for lo, hi in [(0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 9.9)]:
        selm = (np.abs(gk) >= lo) & (np.abs(gk) < hi)
        if selm.sum() < 5:
            continue
        print(f"    |k|[{lo:.2f},{hi:.2f}): n={selm.sum():4d}  "
              f"GT {gk[selm].mean():+.3f} -> pred {ok[selm].mean():+.3f}  "
              f"斜率={slope0(gk[selm], ok[selm]):+.2f}")
    return recs


def eval_real_photos(model):
    print("\n[real] 8 photos (deploy semantics)")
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
        raw = _unletterbox_corners(decode_corners(out)[0].cpu().tolist(), lb)
        c8 = _reorder_corners_physical(raw)
        p = [(c8[i * 2] * 100, c8[i * 2 + 1] * 100) for i in range(4)]
        (x1, y1), (x2, y2), (x3, y3), (x4, y4) = p
        rt = (x2 - x1) / (x4 - x3) if abs(x4 - x3) > 1e-9 else float("nan")
        top_ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        bot_ang = math.degrees(math.atan2(y4 - y3, x4 - x3))
        print(f"  {path.name[:26]:26s} top/bot={rt:.3f}  top_ang {top_ang:+6.2f}  "
              f"bot_ang {bot_ang:+6.2f}")
        records.append({"file": path.name, "size": [W, H],
                        "corners_pct": [[round(x, 2), round(y, 2)] for x, y in p],
                        "ratio_top_bot": rt, "top_angle_deg": top_ang,
                        "bot_angle_deg": bot_ang})

        draw = ImageDraw.Draw(img)
        pts = [(x / 100 * W, y / 100 * H) for x, y in p]
        draw.polygon(pts, outline=(0, 255, 0), width=4)
        for i, (px, py) in enumerate(pts):
            r = 8
            draw.ellipse((px - r, py - r, px + r, py + r), fill=(255, 0, 0))
            draw.text((px + 10, py + 10), str(i), fill=(255, 255, 0))
        img.save(OUT_DIR / path.name)

    with open(OUT_DIR / "predictions.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)
    print(f"[saved] {OUT_DIR / 'predictions.json'} + overlays")


def main():
    print(f"device: {device}  checkpoint: {CKPT.name}")
    model = load()
    eval_split(model, "letterbox_test", "E1")
    eval_split(model, "letterbox_rot0_test", "E2")
    eval_real_photos(model)


if __name__ == "__main__":
    main()
