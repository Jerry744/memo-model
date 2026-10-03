"""
probe_nonlinear_shape.py — 非线性解码探针: v1.5 GAP 特征里形状信息还在吗?

动机: 线性探针 keystone R²≈0 但 rot0/rot180 特征可区分 (d=1.30 > 异源 0.88)。
假说: 特征里分别编码了"旋转符号"与"形状幅值", k = sign(rot) x |k| 是乘性关系,
线性头表达不了 → 2 层 MLP 应能解出来。若 MLP R² 仍≈0, 则形状在 GAP 里真丢了,
修复必须引入空间信息 (空间池化格 / 热图头)。

用法: C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe scripts/probe_nonlinear_shape.py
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
import torch.nn as nn  # noqa: E402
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


def load_v15():
    state = torch.load(PROJECT / "models/checkpoints/memo-coarse-v1.5.pth",
                       map_location=device, weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    m = CornerNet(num_outputs=8, num_orientations=1, pretrained=False,
                  legacy_mode=False)
    m.load_state_dict(state, strict=False)
    return m.eval().to(device)


def gray_enhance(img):
    image = ImageOps.exif_transpose(img).convert("RGB")
    image = image.convert("L").convert("RGB")
    return ImageEnhance.Contrast(image).enhance(1.3)


@torch.no_grad()
def embed(model, canvas_path):
    t = transforms.ToTensor()(gray_enhance(Image.open(canvas_path).resize((256, 256), Image.BILINEAR)))
    f = model.backbone(t.unsqueeze(0).to(device))
    f = model.avgpool(f).view(1, -1)
    return f[0].cpu().numpy()


def shape_target(q):
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = q
    tw = math.hypot(x1 - x0, y1 - y0)
    bw = math.hypot(x3 - x2, y3 - y2)
    k = (tw - bw) / (tw + bw + 1e-9) * 2
    dy = max(abs(y1 - y0), abs(y3 - y2))
    return k, dy


def mlp_probe(Ftr, ytr, Fte, yte, seed=0):
    """2 层 MLP (1280->256->1) 在 GPU 上快速拟合; 返回测试 R²"""
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(Ftr.shape[1], 256), nn.ReLU(),
        nn.Linear(256, 128), nn.ReLU(),
        nn.Linear(128, 1),
    ).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Ftr).float().to(device)
    yt = torch.from_numpy(ytr).float().unsqueeze(1).to(device)
    mu, sd = Xt.mean(0, keepdim=True), Xt.std(0, keepdim=True) + 1e-6
    Xt = (Xt - mu) / sd
    for _ in range(600):
        opt.zero_grad()
        loss = ((net(Xt) - yt) ** 2).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = net((torch.from_numpy(Fte).float().to(device) - mu) / sd).cpu().numpy().ravel()
    ss_res = float(((yte - pred) ** 2).sum())
    ss_tot = float(((yte - yte.mean()) ** 2).sum()) + 1e-12
    return 1.0 - ss_res / ss_tot


def main():
    print(f"device: {device}")
    v15 = load_v15()

    train = json.load(open(PROJECT / "data/splits/letterbox_train.json", encoding="utf-8"))
    test = json.load(open(PROJECT / "data/splits/letterbox_test.json", encoding="utf-8"))
    rng = np.random.default_rng(0)

    def collect(anns, limit):
        if len(anns) > limit:
            idx = rng.choice(len(anns), limit, replace=False)
            anns = [anns[i] for i in idx]
        F, Y, S = [], [], []
        for a in anns:
            q = parse_quad(a["kp-1"])
            if q is None:
                continue
            p = PROJECT / "data/raw_letterbox" / Path(a["img"]).name
            if not p.exists():
                continue
            F.append(embed(v15, p))
            Y.append(shape_target(q))
            S.append(a["source"])
        return np.array(F), np.array(Y), S

    Ftr, Ytr, _ = collect(train, 2500)
    Fte, Yte, _ = collect(test, 1200)
    print(f"train n={len(Ftr)}  test n={len(Fte)}")

    for i, name in enumerate(["keystone", "dy"]):
        r2 = mlp_probe(Ftr, Ytr[:, i], Fte, Yte[:, i])
        r2b = mlp_probe(Ftr, Ytr[:, i], Fte, Yte[:, i], seed=1)
        print(f"  MLP decode {name:10s}: test R2 = {r2:+.2f} / {r2b:+.2f} (two seeds)")


if __name__ == "__main__":
    main()
