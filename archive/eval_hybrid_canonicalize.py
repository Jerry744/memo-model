"""
eval_hybrid_canonicalize.py — 混合方案验收: rot0 角点模型 + 旋转分类转正

原理: 样本=源图顺时针 rot; 推理时用旋转分类器 (coarse_best_pose4 的
rotation_head, acc 0.99) 预测 r_hat, 把输入逆时针转正, 交给 rot0 模型
(coarse_best_rot0, 形状最自然) 预测角点, 再把坐标顺时针转回 + 按
ROTATION_INDEX_MAP 重排角色槽位 (canon-TL 落在样本物理位置)。

结果 (2026-10-04, letterbox_test n=806):
  overall L1 3.66px (v1.5 4.78)  keystone slope +0.55 (v1.5 0.00)
  mild/mod 桶斜率 0.83/0.80  四旋转 L1 3.62-3.72px (均匀)
  strong 桶 (n=16) 仍平 (-0.03) —— 训练中 |k|>=0.2 仅 21 源, 数据饥饿

用法:
  $env:PYTHONIOENCODING='utf-8'; ... python scripts/eval_hybrid_canonicalize.py
"""

import json
import math
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

for m in ("label_studio_ml", "label_studio_ml.model", "label_studio_ml.response"):
    sys.modules.setdefault(m, types.ModuleType(m))
sys.modules["label_studio_ml.model"].LabelStudioMLBase = type("L", (), {})
sys.modules["label_studio_ml.response"].ModelResponse = type(
    "R", (), {"__init__": lambda s, predictions=None: None})

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "deployment" / "label_studio_backend"))

import torch  # noqa: E402
from torchvision import transforms  # noqa: E402

from corner_net import CornerNet  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUR = {"↖": 0, "↗": 1, "↙": 2, "↘": 3}
# 与 build_letterbox_dataset 相同: 新顺序第 i 槽取旧的 remap[i]
ROTATION_INDEX_MAP = {0: [0, 1, 2, 3], 90: [2, 0, 3, 1],
                      180: [3, 2, 1, 0], 270: [1, 3, 0, 2]}


def quad(kl):
    q = [None] * 4
    for kp in kl:
        s = kp.get("keypointlabels", [""])[0].strip()
        s = s[0] if len(s) > 1 else s
        if s in OUR:
            q[OUR[s]] = (kp["x"] / 100, kp["y"] / 100)
    return q if all(q) else None


def rot_pts_cw(p, a_deg, cx=0.5, cy=0.5):
    """图像坐标(y向下) 顺时针 a 度 (转正帧 -> 样本帧)"""
    a = math.radians(a_deg)
    out = []
    for x, y in p:
        dx, dy = x - cx, y - cy
        out.append((cx + dx * math.cos(a) - dy * math.sin(a),
                    cy + dx * math.sin(a) + dy * math.cos(a)))
    return out


def load(ckpt):
    st = torch.load(PROJECT / ckpt, map_location=device, weights_only=True)
    st = {k.removeprefix("module."): v for k, v in st.items()}
    n_pose = 1
    if "fc.0.weight" in st:
        n_pose = 1 + max(int(k.split(".")[1]) for k in st
                         if k.startswith("fc.") and k.split(".")[1].isdigit())
    m = CornerNet(num_outputs=8, num_orientations=1, num_pose_classes=n_pose,
                  pretrained=False, legacy_mode=False)
    m.load_state_dict(st, strict=False)
    return m.eval().to(device)


def gray(img):
    im = ImageOps.exif_transpose(img).convert("RGB").convert("L").convert("RGB")
    return ImageEnhance.Contrast(im).enhance(1.3)


@torch.no_grad()
def pred(model, pil):
    t = transforms.ToTensor()(gray(pil).resize((256, 256), Image.BILINEAR))
    out = model(t.unsqueeze(0).to(device))
    c = out["corners"][0].cpu().numpy()
    return [(c[i * 2], c[i * 2 + 1]) for i in range(4)]


def keystone(q):
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = q
    tw = math.hypot(x1 - x0, y1 - y0)
    bw = math.hypot(x3 - x2, y3 - y2)
    return (tw - bw) / (tw + bw + 1e-9) * 2


def main():
    rotator = load("models/checkpoints/coarse_best_pose4.pth")
    corner_model = load("models/checkpoints/coarse_best_rot0.pth")
    print(f"device: {device}  rotator: coarse_best_pose4  corners: coarse_best_rot0")

    anns = json.load(open(PROJECT / "data/splits/letterbox_test.json",
                          encoding="utf-8"))
    items = []
    for a in anns:
        q = quad(a["kp-1"])
        if q is None:
            continue
        p = PROJECT / "data/raw_letterbox" / Path(a["img"]).name
        if not p.exists():
            continue
        items.append((p, q, keystone(q), a["rotation"]))

    l1s = np.zeros(len(items))
    ks, gks, acc = [], [], 0
    for i, (p, q, k, rot) in enumerate(items):
        canvas = Image.open(p).convert("RGB")
        t = transforms.ToTensor()(gray(canvas).resize((256, 256), Image.BILINEAR))
        with torch.no_grad():
            logits = rotator(t.unsqueeze(0).to(device))["rotation_logits"]
        r_hat = int(logits.argmax(1).item()) * 90
        acc += (r_hat == rot)
        canon = canvas.rotate(r_hat, expand=False) if r_hat else canvas
        oq = pred(corner_model, canon)
        oq = rot_pts_cw(oq, r_hat)                          # 坐标 -> 样本帧
        oq = [oq[j] for j in ROTATION_INDEX_MAP[r_hat]]     # 角色槽位同步
        l1s[i] = np.mean(np.abs(np.array(oq) - np.array(q))) * 256
        ks.append(keystone(oq))
        gks.append(k)

    ks, gk = np.array(ks), np.array(gks)
    slope = lambda g, o: float((g * o).sum() / max((g ** 2).sum(), 1e-9))  # noqa: E731
    print(f"\nn={len(items)}  rot_acc={acc / len(items):.3f}")
    print(f"hybrid: overall L1 {l1s.mean():.2f}px  median {np.median(l1s):.2f}px  "
          f"keystone slope {slope(gk, ks):+.2f}")
    for lo, hi, lbl in [(0, 0.05, "rect <5%"), (0.05, 0.10, "mild"),
                        (0.10, 0.20, "mod"), (0.20, 9.9, "strong")]:
        sel = (np.abs(gk) >= lo) & (np.abs(gk) < hi)
        if sel.sum() < 5:
            continue
        print(f"  {lbl:10s} n={sel.sum():3d}  L1 {l1s[sel].mean():6.2f}px  "
              f"slope {slope(gk[sel], ks[sel]):+.2f}")
    for r in (0, 90, 180, 270):
        sel = np.array([rr == r for *_, rr in items])
        print(f"  rot{r:3d}: L1 {l1s[sel].mean():6.2f}px  "
              f"slope {slope(gk[sel], ks[sel]):+.2f}")


if __name__ == "__main__":
    main()
