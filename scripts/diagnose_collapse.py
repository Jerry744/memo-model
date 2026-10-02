"""
diagnose_collapse.py — 横向塌缩问题诊断实验

实验 A: predict_uploads 推理路径 vs evaluate.py 推理路径 一致性 (排除推理代码 bug)
实验 B: 新旧 checkpoint × 新旧预处理 (letterbox/squash) 在失败照片上的 2x2 矩阵
实验 C: 新模型在训练分布内 9:16 canonical 样本上的精度 (定位失败边界)

用法: C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe scripts/diagnose_collapse.py
"""

import json
import math
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from torchvision import transforms

# stub label_studio_ml (导入部署 model.py 用)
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

from model import _preprocess_image, _unletterbox_corners  # noqa: E402
from corner_net import CornerNet  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(ckpt, num_ori=0):
    m = CornerNet(num_outputs=8, num_orientations=num_ori, pretrained=False,
                  legacy_mode=False)
    m.load_state_dict(
        torch.load(PROJECT / ckpt, map_location=device, weights_only=True),
        strict=False)
    return m.eval().to(device)


def old_squash_preprocess(image):
    """旧部署预处理: 灰度增强 + 直接压扁到 256x256"""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.convert("L").convert("RGB")
    image = ImageEnhance.Contrast(image).enhance(1.3)
    t = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])(image).unsqueeze(0)
    return t


def predict_letterbox(model, img):
    tensor, lb = _preprocess_image(img, True)
    with torch.no_grad():
        out = model(tensor.to(device))
    c = _unletterbox_corners(out["corners"][0].cpu().tolist(), lb)
    return [(c[i * 2], c[i * 2 + 1]) for i in range(4)]


def predict_squash(model, img):
    """压扁预处理: 归一化输出 = 原图归一化坐标 (squash 是逐轴线性)"""
    tensor = old_squash_preprocess(img)
    with torch.no_grad():
        out = model(tensor.to(device))
    c = out["corners"][0].cpu().tolist()
    return [(c[i * 2], c[i * 2 + 1]) for i in range(4)]


def quad_px(pts, W, H):
    xs = [p[0] * W for p in pts]
    ys = [p[1] * H for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


# ============================================================
# 实验 A: 推理路径一致性
# ============================================================
print("=" * 60)
print("实验 A: predict 路径 vs evaluate 路径 (同一 letterbox 样本)")
new_model = load("models/checkpoints/coarse_best.pth")
with open(PROJECT / "data" / "splits" / "letterbox_test.json", encoding="utf-8") as f:
    test = json.load(f)
max_diff = 0.0
for sample in test[:5]:
    img_path = PROJECT / "data" / "raw_letterbox" / Path(sample["img"]).name
    im = Image.open(img_path).convert("RGB")
    # 路径1: predict_uploads 的路径 (exif转正→_preprocess_image)
    p1 = predict_letterbox(new_model, ImageOps.exif_transpose(im))
    # 路径2: evaluate.py 的路径 (灰度→resize→tensor, 无letterbox因为已是256方图)
    im2 = ImageOps.exif_transpose(im).convert("L").convert("RGB")
    im2 = ImageEnhance.Contrast(im2).enhance(1.3).resize((256, 256), Image.BILINEAR)
    arr = np.array(im2).astype(np.float32) / 255.0
    t2 = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        out2 = new_model(t2)
    p2 = out2["corners"][0].cpu().tolist()
    p2 = [(p2[i * 2], p2[i * 2 + 1]) for i in range(4)]
    d = max(max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(p1, p2))
    max_diff = max(max_diff, d)
print(f"  5 样本最大坐标差异: {max_diff*256:.3f} px @256  -> "
      f"{'一致 OK 无推理bug' if max_diff*256 < 0.5 else '不一致 FAIL 推理路径有bug!'}")

# ============================================================
# 实验 B: 失败照片 2x2 矩阵
# ============================================================
print("=" * 60)
print("实验 B: IMG_2656  (白板真实范围目测 x[30,2260] y[1310,3075], 右角贴照片边)")
img = ImageOps.exif_transpose(
    Image.open(r"C:/Users/Jerry/Downloads/evaluate-images/IMG_2656.JPG")).convert("RGB")
W, H = img.size
TRUE = (30, 1310, 2260, 3075)
old_model = load("models/checkpoints/corner_only_best.pth")

for name, model, fn in [
    ("新ckpt + letterbox(现部署)", new_model, predict_letterbox),
    ("新ckpt + squash(旧预处理)", new_model, predict_squash),
    ("旧ckpt + letterbox", old_model, predict_letterbox),
    ("旧ckpt + squash(旧部署)", old_model, predict_squash),
]:
    pts = fn(model, img)
    q = quad_px(pts, W, H)
    err = [q[i] - TRUE[i] for i in range(4)]
    print(f"  {name}:")
    print(f"    quad=({q[0]:.0f},{q[1]:.0f},{q[2]:.0f},{q[3]:.0f})  "
          f"边误差(L,T,R,B)={[f'{e:+.0f}' for e in err]}  "
          f"宽度={q[2]-q[0]:.0f}/{TRUE[2]-TRUE[0]}")

# ============================================================
# 实验 C: 新模型在训练分布内 9:16 canonical 上的精度
# ============================================================
print("=" * 60)
print("实验 C: 新模型 @ 训练分布 9:16 canonical (80 样本)")
with open(PROJECT / "data" / "annotations" / "letterbox_annotations.json",
          encoding="utf-8") as f:
    anns = json.load(f)
nine16 = [a for a in anns
          if a["variant"]["kind"] == "canonical"
          and abs(a["source_size"][0] / a["source_size"][1] - 0.5625) < 0.02]
errs, fills = [], []
for a in nine16:
    im = Image.open(PROJECT / "data" / "raw_letterbox" / Path(a["img"]).name)
    im = im.convert("L").convert("RGB")
    im = ImageEnhance.Contrast(im).enhance(1.3).resize((256, 256), Image.BILINEAR)
    arr = np.array(im).astype(np.float32) / 255.0
    t = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = new_model(t)["corners"][0].cpu().tolist()
    gt = []
    for kp in a["kp-1"][:4]:
        gt += [kp["x"] / 100, kp["y"] / 100]
    e = math.sqrt(sum((pred[i] - gt[i]) ** 2 for i in range(8))) * 256
    errs.append(e)
    xs = [gt[i] for i in range(0, 8, 2)]
    fills.append((max(xs) - min(xs)) / (144 / 256))
errs = np.array(errs)
fills = np.array(fills)
print(f"  L2误差: mean={errs.mean():.1f}px  median={np.median(errs):.1f}px  max={errs.max():.1f}px")
for lo, hi in [(0, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]:
    m = (fills >= lo) & (fills < hi)
    if m.sum():
        print(f"  fill∈[{lo},{hi}): n={m.sum():>2}  mean L2={errs[m].mean():.1f}px")
