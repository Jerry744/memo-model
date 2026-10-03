"""
predict_uploads.py — 对无标注上传照片跑部署管线, 标注预测角点供人工复核

与部署 (deployment/label_studio_backend/model.py) 完全一致的路径:
exif转正 → 灰度增强 → letterbox(等比+黑填充) → CornerNet → 逆letterbox回原图坐标。

输出:
  <out-dir>/<原文件名>.jpg   原图 + 预测角点(红) + 角点编号 + 轮廓线
  <out-dir>/predictions.json 预测坐标 (原图像素 + 百分比)

角点模型输出顺序: 1=↖TL  2=↗TR  3=↙BL  4=↘BR (相对照片的物理方位)。
轮廓线连接顺序 TL→TR→BR→BL (画框时勿用 0-1-2-3 顺序, 会成蝴蝶结)。

用法:
  C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe scripts/predict_uploads.py \
      --images-dir "C:/Users/Jerry/Downloads/evaluate-images" \
      --checkpoint models/checkpoints/coarse_best.pth
"""

import argparse
import json
import sys
import types
from pathlib import Path

# 导入部署 model.py 的预处理/逆变换 (stub 掉 label_studio_ml SDK, 保证部署路径一致)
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

CORNER_LABELS = ["1 TL (left-top)", "2 TR (right-top)",
                 "3 BL (left-bottom)", "4 BR (right-bottom)"]
# 轮廓连接顺序: TL→TR→BR→BL
HULL_ORDER = [0, 1, 3, 2]


def main():
    parser = argparse.ArgumentParser(description="标注上传照片的预测角点")
    parser.add_argument("--images-dir",
                        default=r"C:\Users\Jerry\Downloads\evaluate-images")
    parser.add_argument("--out-dir", default=None,
                        help="默认 <images-dir>/annotated")
    parser.add_argument("--checkpoint", default="models/checkpoints/coarse_best.pth")
    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    out_dir = Path(args.out_dir) if args.out_dir else images_dir / "annotated"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(PROJECT / args.checkpoint, map_location=device,
                       weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    # 按 checkpoint 自适应朝向头宽度 (0=corner-only 存根, 1=带朝向头)
    n_ori = (state["orientation_head.2.weight"].shape[0]
             if "orientation_head.2.weight" in state else 0)
    model = CornerNet(num_outputs=8, num_orientations=n_ori, pretrained=False,
                      legacy_mode=False)
    model.load_state_dict(state, strict=False)
    model.eval().to(device)
    print(f"checkpoint: {args.checkpoint}  device: {device}  ori_head: {n_ori}")

    files = sorted(p for p in images_dir.iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    print(f"图片: {len(files)} 张")

    records = []
    for path in files:
        img = Image.open(path)
        img = ImageOps.exif_transpose(img).convert("RGB")
        W, H = img.size

        tensor, lb_meta = _preprocess_image(img, True)
        with torch.no_grad():
            out = model(tensor.to(device))
        raw_corners = _unletterbox_corners(out["corners"][0].cpu().tolist(), lb_meta)
        # 物理顺序重排 (TL,TR,BL,BR): 修正模型在倾斜/新视角下同一水平对内
        # 左右互换的顺序错误 (点位不动, 只重排编号)
        corners = _reorder_corners_physical(raw_corners)

        # 绘制 (在原图全分辨率上)
        vis = img.copy()
        draw = ImageDraw.Draw(vis)
        r = max(8, round(max(W, H) * 0.006))
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf",
                                  size=max(18, round(max(W, H) * 0.016)))

        pts = [(corners[i * 2] * W, corners[i * 2 + 1] * H) for i in range(4)]
        hull = [pts[i] for i in HULL_ORDER] + [pts[HULL_ORDER[0]]]
        draw.line(hull, fill=(255, 60, 60), width=max(3, r // 3))

        for i, (x, y) in enumerate(pts):
            draw.ellipse([x - r, y - r, x + r, y + r],
                         fill=(255, 0, 0), outline=(255, 255, 255), width=2)
            tx, ty = x + r + 4, y - r - 4
            label = CORNER_LABELS[i]
            tb = draw.textbbox((tx, ty), label, font=font)
            draw.rectangle([tb[0] - 4, tb[1] - 2, tb[2] + 4, tb[3] + 2],
                           fill=(0, 0, 0))
            draw.text((tx, ty), label, fill=(255, 255, 0), font=font)

        out_path = out_dir / path.name
        vis.save(out_path, quality=92)
        records.append({
            "file": path.name,
            "size": [W, H],
            "corners_px": [[round(x, 1), round(y, 1)] for x, y in pts],
            "corners_pct": [[round(corners[i * 2] * 100, 2),
                             round(corners[i * 2 + 1] * 100, 2)]
                            for i in range(4)],
            "raw_order_reassigned":
                [[round(raw_corners[i * 2] * W, 1),
                  round(raw_corners[i * 2 + 1] * H, 1)] for i in range(4)],
            "orientation_by_bbox":
                "vertical" if (max(p[1] for p in pts) - min(p[1] for p in pts))
                >= (max(p[0] for p in pts) - min(p[0] for p in pts))
                else "horizontal",
        })
        print(f"  {path.name}: {W}x{H}  corners_px={[list(map(int,p)) for p in pts]}")

    with open(out_dir / "predictions.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)
    print(f"\n标注图: {out_dir}")
    print(f"预测数据: {out_dir / 'predictions.json'}")


if __name__ == "__main__":
    main()
