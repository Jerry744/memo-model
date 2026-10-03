"""
eval_real_photos_shape.py — one-off: rot0-ablation vs v1.5 shape recovery on real photos

Product-facing regression test: does coarse_best_rot0.pth express perspective
(keystone ratio != 1, edge slopes != 0) on the 8 real photos in evaluation/,
instead of flattening every trapezoid to a rectangle like v1.5?

Pipeline is EXACTLY the deployment semantic path (reuses deployment/label_studio_backend
model.py helpers via the same stub as scripts/predict_uploads.py):
  EXIF transpose -> RGB -> grayscale enhance (contrast 1.3) -> letterbox 256x256 black pad
  -> CornerNet forward -> unletterbox to original-image normalized coords
  -> reorder_corners_physical -> pixel coords.

Per photo x model metrics (original-image px, post-EXIF):
  corners [TL,TR,BL,BR], top/bottom width + ratio, top/bottom edge slopes,
  left/right side heights.

Outputs (evaluation/annotated_rot0_ablation/):
  <photo_stem>_rot0.jpg   overlay for coarse_best_rot0.pth
  <photo_stem>_v15.jpg    overlay for memo-coarse-v1.5.pth
  predictions.json        all corners + metrics

Usage:
  PYTHONIOENCODING=utf-8 C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe \
      scripts/eval_real_photos_shape.py
"""

import json
import math
import sys
import types
from pathlib import Path

# --- stub label_studio_ml SDK so deployment model.py imports cleanly (same as predict_uploads) ---
_stub_ml = types.ModuleType("label_studio_ml")
_stub_model = types.ModuleType("label_studio_ml.model")
_stub_resp = types.ModuleType("label_studio_ml.response")


class LabelStudioMLBase:
    pass


class ModelResponse:
    def __init__(self, predictions=None):
        self.predictions = predictions


_stub_model.LabelStudioMLBase = LabelStudioMLBase
_stub_resp.ModelResponse = ModelResponse
sys.modules["label_studio_ml"] = _stub_ml
sys.modules["label_studio_ml.model"] = _stub_model
sys.modules["label_studio_ml.response"] = _stub_resp

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "deployment" / "label_studio_backend"))

import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont, ImageOps  # noqa: E402

from model import _preprocess_image, _unletterbox_corners, _reorder_corners_physical  # noqa: E402
from corner_net import CornerNet  # noqa: E402

EVAL_DIR = PROJECT / "evaluation"
OUT_DIR = EVAL_DIR / "annotated_rot0_ablation"
HULL_ORDER = [0, 1, 3, 2]  # TL->TR->BR->BL contour (0-1-2-3 would bowtie)

MODELS = [
    ("rot0", PROJECT / "models/checkpoints/coarse_best_rot0.pth", (80, 220, 80)),
    ("v15", PROJECT / "models/checkpoints/memo-coarse-v1.5.pth", (255, 60, 60)),
]

CORNER_LABELS = ["TL", "TR", "BL", "BR"]


def load_model(ckpt_path: Path, device):
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    n_ori = (state["orientation_head.2.weight"].shape[0]
             if "orientation_head.2.weight" in state else 0)
    model = CornerNet(num_outputs=8, num_orientations=n_ori, pretrained=False,
                      legacy_mode=False)
    model.load_state_dict(state, strict=False)
    model.eval().to(device)
    return model


def predict_corners(model, img: Image.Image, device):
    """Deploy-semantic prediction. Returns (corners_norm [TL,TR,BL,BR], pts_px)."""
    W, H = img.size
    tensor, lb_meta = _preprocess_image(img, True)
    with torch.no_grad():
        out = model(tensor.to(device))
    raw = out["corners"][0].cpu().tolist()
    corners = _reorder_corners_physical(_unletterbox_corners(raw, lb_meta))
    pts = [(corners[i * 2] * W, corners[i * 2 + 1] * H) for i in range(4)]
    return corners, pts, raw


def metrics(pts):
    """pts = [(x,y)] x4 in [TL,TR,BL,BR] original-image pixel order."""
    (tlx, tly), (trx, try_), (blx, bly), (brx, bry) = pts

    def dist(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    top_w = dist(pts[0], pts[1])
    bot_w = dist(pts[2], pts[3])
    left_h = dist(pts[0], pts[2])
    right_h = dist(pts[1], pts[3])
    top_slope = abs(try_ - tly)
    bot_slope = abs(bry - bly)
    # shoelace area (sanity: collapse detection)
    area = 0.5 * abs(
        (tlx * try_ + trx * bry + brx * bly + blx * tly)
        - (trx * tly + brx * try_ + blx * bry + tlx * bly)
    )
    return {
        "top_width": round(top_w, 1),
        "bottom_width": round(bot_w, 1),
        "top_bot_ratio": round(top_w / bot_w, 4) if bot_w > 1e-6 else None,
        "top_slope_px": round(top_slope, 1),
        "bottom_slope_px": round(bot_slope, 1),
        "left_height_px": round(left_h, 1),
        "right_height_px": round(right_h, 1),
        "quad_area_px": round(area, 0),
    }


def draw_overlay(img: Image.Image, pts, color, tag: str, m, out_path: Path):
    vis = img.copy()
    draw = ImageDraw.Draw(vis)
    W, H = img.size
    r = max(8, round(max(W, H) * 0.006))
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf",
                              size=max(18, round(max(W, H) * 0.016)))
    hull = [pts[i] for i in HULL_ORDER] + [pts[HULL_ORDER[0]]]
    draw.line(hull, fill=color, width=max(3, r // 3))
    for i, (x, y) in enumerate(pts):
        draw.ellipse([x - r, y - r, x + r, y + r], fill=color,
                     outline=(255, 255, 255), width=2)
        tb = draw.textbbox((x + r + 4, y - r - 4), CORNER_LABELS[i], font=font)
        draw.rectangle([tb[0] - 4, tb[1] - 2, tb[2] + 4, tb[3] + 2], fill=(0, 0, 0))
        draw.text((x + r + 4, y - r - 4), CORNER_LABELS[i],
                  fill=(255, 255, 0), font=font)
    caption = (f"{tag}  top/bot={m['top_bot_ratio']:.3f}  "
               f"slopeT={m['top_slope_px']:.0f}px slopeB={m['bottom_slope_px']:.0f}px")
    tb = draw.textbbox((20, 20), caption, font=font)
    draw.rectangle([tb[0] - 8, tb[1] - 6, tb[2] + 8, tb[3] + 6], fill=(0, 0, 0))
    draw.text((20, 20), caption, fill=color, font=font)
    vis.save(out_path, quality=92)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {tag: (load_model(path, device), color, path.name)
              for tag, path, color in MODELS}

    files = sorted(p for p in EVAL_DIR.iterdir()
                   if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    print(f"device={device}  photos={len(files)}  models={list(models)}")

    records = []
    for path in files:
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        W, H = img.size
        for tag, (model, color, ckpt_name) in models.items():
            corners, pts, raw = predict_corners(model, img, device)
            m = metrics(pts)
            out_path = OUT_DIR / f"{path.stem}_{tag}.jpg"
            draw_overlay(img, pts, color, f"{tag} ({ckpt_name})", m, out_path)
            rec = {
                "photo": path.name,
                "size": [W, H],
                "model": tag,
                "checkpoint": ckpt_name,
                "corners_px": [[round(x, 1), round(y, 1)] for x, y in pts],
                **m,
            }
            records.append(rec)
            print(f"  {path.name:48s} {tag:4s} ratio={m['top_bot_ratio']} "
                  f"slopeT={m['top_slope_px']} slopeB={m['bottom_slope_px']} "
                  f"L={m['left_height_px']} R={m['right_height_px']}")

    with open(OUT_DIR / "predictions.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)

    # summary block
    for tag in models:
        rs = [r["top_bot_ratio"] for r in records if r["model"] == tag]
        st = [r["top_slope_px"] for r in records if r["model"] == tag]
        sb = [r["bottom_slope_px"] for r in records if r["model"] == tag]
        print(f"\n[{tag}] ratio min={min(rs):.3f} max={max(rs):.3f} "
              f"mean={sum(rs)/len(rs):.3f}")
        print(f"[{tag}] top_slope px min={min(st):.0f} max={max(st):.0f} "
              f"mean={sum(st)/len(st):.1f} | "
              f"bot_slope px min={min(sb):.0f} max={max(sb):.0f} "
              f"mean={sum(sb)/len(sb):.1f}")
    print(f"\nannotated: {OUT_DIR}")


if __name__ == "__main__":
    main()
