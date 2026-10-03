"""
probe_shape_representation.py — 形状信息在表征里还在吗?

不经训练, 直接测 v1.5 (和 prod) 的 GAP 特征:

  P1 线性可解码性: 特征 -> keystone / dy_top / 位置, 岭回归 + 按源留出。
     若位置 R² 高而 keystone R²≈0 → 形状信息在表征里就丢了
  P2 旋转对距离: 同一源 rot0 vs rot180 的特征距离 vs 不同源之间距离。
     若旋转对距离 ≈ 0 → 4向旋转增广让视觉近同的输入带相反 keystone 标签,
     线性头只能输出平均 (矩形)

用法: C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe scripts/probe_shape_representation.py
"""

import json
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
OUR_SYMBOLS = {"\u2196": 0, "\u2197": 1, "\u2199": 2, "\u2198": 3}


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
def embed(model, img, resize256):
    t = transforms.ToTensor()(gray_enhance(img.resize(resize256, Image.BILINEAR) if resize256 else img))
    f = model.backbone(t.unsqueeze(0).to(device))
    f = model.avgpool(f).view(1, -1)
    return f[0].cpu().numpy()


def shape_targets(q):
    import math
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = q
    tw = math.hypot(x1 - x0, y1 - y0)
    bw = math.hypot(x3 - x2, y3 - y2)
    k = (tw - bw) / (tw + bw + 1e-9) * 2
    dy = max(abs(y1 - y0), abs(y3 - y2))
    cx = (x0 + x1 + x2 + x3) / 4
    cy = (y0 + y1 + y2 + y3) / 4
    size = (tw + bw) / 2
    return k, dy, cx, cy, size


def ridge_probe(F, y, src_ids):
    """按源 60/20/20 划分; PCA(128) + 带截距岭回归; λ 由验证集选择; 报告测试 R²"""
    src_ids = np.array(src_ids)
    uniq = np.unique(src_ids)
    rng = np.random.default_rng(0)
    rng.shuffle(uniq)
    n = len(uniq)
    tr = np.isin(src_ids, uniq[: int(n * 0.6)])
    va = np.isin(src_ids, uniq[int(n * 0.6): int(n * 0.8)])
    te = np.isin(src_ids, uniq[int(n * 0.8):])

    mu = F[tr].mean(0)
    Xtr0 = F[tr] - mu
    # PCA 到 128 维 (训练集 SVD)
    U, S, Vt = np.linalg.svd(Xtr0, full_matrices=False)
    k = min(128, Vt.shape[0])
    W = Vt[:k]  # (k, p)
    Xtr = Xtr0 @ W.T
    Xva = (F[va] - mu) @ W.T
    Xte = (F[te] - mu) @ W.T
    ymean = float(y[tr].mean())
    ytr = y[tr] - ymean

    def fit_r2(l2):
        A = Xtr.T @ Xtr + l2 * len(Xtr) * np.eye(k)
        w = np.linalg.solve(A, Xtr.T @ ytr)
        pred = Xva @ w + ymean
        ss_res = float(((y[va] - pred) ** 2).sum())
        ss_tot = float(((y[va] - y[va].mean()) ** 2).sum()) + 1e-12
        return 1.0 - ss_res / ss_tot, w

    best = max(((l2, *fit_r2(l2)) for l2 in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)),
               key=lambda t: t[1])
    _, _, w = best
    pred = Xte @ w + ymean
    ss_res = float(((y[te] - pred) ** 2).sum())
    ss_tot = float(((y[te] - y[te].mean()) ** 2).sum()) + 1e-12
    return 1.0 - ss_res / ss_tot


def main():
    print(f"device: {device}")
    v15 = load("models/checkpoints/memo-coarse-v1.5.pth")
    prod = load("deployment/models/checkpoint.pth")

    anns = json.load(open(PROJECT / "data/annotations/letterbox_annotations.json",
                          encoding="utf-8"))
    canon = [a for a in anns if a["variant"]["kind"] == "canonical"]
    by_src = {}
    for a in canon:
        by_src.setdefault(a["source"], {})[a["rotation"]] = a
    srcs = [s for s, r in by_src.items() if set(r) == {0, 90, 180, 270}]
    print(f"完整 4 旋转 canonical 源数: {len(srcs)}")

    # ---------- P1 线性可解码性 (各吃各的原生输入, 同一 GT) ----------
    F15, Fpr, Y = [], [], []
    src_ids = []
    src_list = sorted(by_src.keys())
    for s in src_list:
        a = by_src[s][0]
        q = parse_quad(a["kp-1"])
        if q is None:
            continue
        img_path = PROJECT / "data/raw_letterbox" / Path(a["img"]).name
        src_path = PROJECT / "data/raw" / s
        if not (img_path.exists() and src_path.exists()):
            continue
        # v1.5 原生: rot0 canonical 画布
        F15.append(embed(v15, Image.open(img_path), None))
        # prod 原生: 源图压扁
        Fpr.append(embed(prod, Image.open(src_path), (256, 256)))
        k, dy, cx, cy, size = shape_targets(q)
        Y.append([k, dy, cx, cy, size])
        src_ids.append(s)
    F15, Fpr, Y = map(np.array, (F15, Fpr, Y))
    print(f"P1 样本 (rot0, 各模型原生输入): {len(Y)}")

    names = ["keystone", "对y差(dy)", "中心x", "中心y", "尺寸"]
    print("\nP1 特征->目标 线性可解码 R² (按源留出一半):")
    print(f"  {'目标':12s} {'v15特征':>8s} {'prod特征':>8s}")
    for i, n in enumerate(names):
        r15 = ridge_probe(F15, Y[:, i], src_ids)
        rpr = ridge_probe(Fpr, Y[:, i], src_ids)
        print(f"  {n:12s} {r15:8.2f} {rpr:8.2f}")

    # 位置/尺寸在两模型特征里应都可解码 (对照); 若 prod 的 keystone R² 高
    # 而 v15 的 ≈0 → 形状信息在 v15 表征里丢了

    # ---------- P2 旋转对距离 (v15, canonical 4 旋转) ----------
    print("\nP2 表征空间距离 (v15 特征, canonical 4 旋转):")
    F4 = {}
    for s in srcs[:80]:
        feats = []
        ok = True
        for rot in [0, 90, 180, 270]:
            a = by_src[s][rot]
            img_path = PROJECT / "data/raw_letterbox" / Path(a["img"]).name
            if not img_path.exists():
                ok = False
                break
            feats.append(embed(v15, Image.open(img_path), None))
        if ok:
            F4[s] = feats
    d0_180, d0_90, d_cross = [], [], []
    keys = list(F4.keys())
    for s in keys:
        f0, f90, f180, f270 = F4[s]
        d0_180.append(float(np.linalg.norm(f0 - f180)))
        d0_90.append(float(np.linalg.norm(f0 - f90)))
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b = rng.choice(len(keys), 2, replace=False)
        d_cross.append(float(np.linalg.norm(F4[keys[a]][0] - F4[keys[b]][0])))
    print(f"  同源 rot0↔rot180 : mean={np.mean(d0_180):.2f}")
    print(f"  同源 rot0↔rot90  : mean={np.mean(d0_90):.2f}")
    print(f"  异源 rot0↔rot0   : mean={np.mean(d_cross):.2f}")
    print(f"  比值 (同源180/异源) = {np.mean(d0_180) / np.mean(d_cross):.2f}")

    out = {
        "r2_v15": {n: ridge_probe(F15, Y[:, i], src_ids) for i, n in enumerate(names)},
        "r2_prod": {n: ridge_probe(Fpr, Y[:, i], src_ids) for i, n in enumerate(names)},
        "dist": {"same_src_0_180": float(np.mean(d0_180)),
                 "same_src_0_90": float(np.mean(d0_90)),
                 "diff_src": float(np.mean(d_cross))},
    }
    p = PROJECT / "logs/shape_representation_probe.json"
    p.parent.mkdir(exist_ok=True)
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1)
    print(f"\n[saved] {p}")


if __name__ == "__main__":
    main()
