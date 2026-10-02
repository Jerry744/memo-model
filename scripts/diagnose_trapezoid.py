"""
diagnose_trapezoid.py — 倒梯形/单对塌缩 机制诊断

问题: v2 (letterbox 训练) 在真实照片上常出现"一对角点准、另一对收向画面水平中心"
的倒梯形/正梯形。GT 是近矩形, 排除形状先验错误。本脚本从四个角度定位机制:

  E1 失败几何   : 8 张真实图上, 塌缩对的 x 中点是否落在画布中心? y 行是否保持?
                  同时量化每条边的"证据强度"(边缘带梯度) 与塌缩的关系
  E2 默认输出探针: 黑/灰/白/噪声输入下模型输出落在哪 (= 无证据时的吸引子)
  E3 因果退化   : 在正常图上单独劣化一条边 (阴影/眩光/模糊/端点抹除/中段抹除),
                  看是否剂量依赖地复现塌缩; 反向: 提亮 2649 底部阴影看能否恢复
  E4 标签先验   : 训练集各角点角色的标签均值位置 (4 旋转对称 => 轨道均值=画布中心?)

用法: C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe scripts/diagnose_trapezoid.py
"""

import json
import math
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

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
from torchvision import transforms  # noqa: E402

from model import (_preprocess_image, _unletterbox_corners,  # noqa: E402
                   _reorder_corners_physical)
from corner_net import CornerNet  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)
np.random.seed(0)

UPLOADS = Path(r"C:\Users\Jerry\Documents\Development\memo-model-v1.5"
               r"\evaluation\evaluate-images")
V2_PRED = UPLOADS / "annotated_v2" / "predictions.json"


# ============================================================
# 模型加载 / 推理
# ============================================================
def load(ckpt, num_ori=0):
    m = CornerNet(num_outputs=8, num_orientations=num_ori, pretrained=False,
                  legacy_mode=False)
    state = torch.load(PROJECT / ckpt, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    m.load_state_dict(state, strict=False)
    return m.eval().to(device)


def squash_tensor(img):
    """旧部署预处理: 灰度增强 + 直接压扁到 256x256"""
    image = ImageOps.exif_transpose(img).convert("RGB")
    image = image.convert("L").convert("RGB")
    image = ImageEnhance.Contrast(image).enhance(1.3)
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])(image).unsqueeze(0)


def predict_v2(model, img):
    tensor, lb = _preprocess_image(img, True)
    with torch.no_grad():
        out = model(tensor.to(device))
    c = _unletterbox_corners(out["corners"][0].cpu().tolist(), lb)
    return _reorder_corners_physical(c)  # 8 个归一化数 [x,y]*4 (TL,TR,BL,BR)


def predict_prod(model, img):
    with torch.no_grad():
        out = model(squash_tensor(img).to(device))
    c = out["corners"][0].cpu().tolist()
    return _reorder_corners_physical(c)


def pts4(corners8):
    return [(corners8[i * 2], corners8[i * 2 + 1]) for i in range(4)]


def metrics(corners8):
    """四边形几何指标 (归一化). top/bot 宽度、宽度比、对中点 x、边行 y"""
    p = pts4(corners8)
    top_w = p[1][0] - p[0][0]
    bot_w = p[3][0] - p[2][0]
    return {
        "top_w": top_w, "bot_w": bot_w,
        "ratio": top_w / bot_w if bot_w > 1e-6 else float("inf"),
        "top_mx": (p[0][0] + p[1][0]) / 2, "bot_mx": (p[2][0] + p[3][0]) / 2,
        "top_y": (p[0][1] + p[1][1]) / 2, "bot_y": (p[2][1] + p[3][1]) / 2,
    }


# ============================================================
# 图像退化操作 (原图分辨率, numpy)
# ============================================================
def _np(img):
    return np.asarray(img).astype(np.float32)


def _img(arr):
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


def band_ramp(shape, y0, y1, outer):
    """返回 [0,1] 竖直 ramp: outer='top' 时 y0 处=1 向下衰减到 0"""
    h, w = shape
    ramp = np.zeros((h, 1), np.float32)
    ys = np.arange(h)[:, None].astype(np.float32)
    if outer == "top":
        t = (ys - y0) / max(1.0, (y1 - y0))
    else:
        t = (y1 - ys) / max(1.0, (y1 - y0))
    return np.clip(t, 0.0, 1.0) * np.ones((1, w), np.float32)


def degrade_edge(img, bbox, edge, mode, dose):
    """
    劣化某条边的证据. bbox=(x0,y0,x1,y1) 产品框; edge='top'|'bottom'.
    mode: shadow(压暗) / glare(泛白) / blur(模糊) /
          endpoint-kill(只抹两端角点区) / mid-kill(只抹边中段) /
          relight(提亮, 反向恢复实验)
    """
    W, H = img.size
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    arr = _np(img)

    if mode in ("shadow", "glare", "relight"):
        if edge == "top":
            by0, by1 = y0 - 0.06 * bh, y0 + 0.28 * bh
            ramp = band_ramp((H, W), by0, by1, "top")
        else:
            by0, by1 = y1 - 0.28 * bh, y1 + 0.06 * bh
            ramp = band_ramp((H, W), by0, by1, "bottom")
        if mode == "shadow":
            arr = arr * (1.0 - dose * ramp[:, :, None])
        elif mode == "glare":
            arr = arr * (1.0 - 0.65 * dose * ramp[:, :, None]) \
                + 255.0 * (0.65 * dose * ramp[:, :, None])
        else:  # relight: 提亮阴影
            arr = arr * (1.0 + 1.2 * dose * ramp[:, :, None]) \
                + 255.0 * (0.10 * dose * ramp[:, :, None])
    elif mode in ("endpoint-kill", "mid-kill"):
        if edge == "top":
            cy, ex0, ex1 = y0, x0, x1
        else:
            cy, ex0, ex1 = y1, x0, x1
        ph = 0.13 * bh          # 补丁高度
        rad = max(24, int(0.05 * max(W, H)))  # 重模糊抹掉角点/边缘结构
        if mode == "endpoint-kill":
            pw = 0.16 * bw
            patches = [(ex0, cy), (ex1, cy)]
        else:
            pw = 0.55 * bw
            patches = [((ex0 + ex1) / 2, cy)]
        blur = img.filter(ImageFilter.GaussianBlur(rad))
        bnp = _np(blur)
        for cx, cyy in patches:
            px0 = int(max(0, cx - pw / 2)); px1 = int(min(W, cx + pw / 2))
            py0 = int(max(0, cyy - ph / 2)); py1 = int(min(H, cyy + ph / 2))
            arr[py0:py1, px0:px1] = bnp[py0:py1, px0:px1]
    elif mode == "blur":
        # 只模糊该边带 (crop-blur-paste)
        if edge == "top":
            by0, by1 = int(y0 - 0.06 * bh), int(y0 + 0.28 * bh)
        else:
            by0, by1 = int(y1 - 0.28 * bh), int(y1 + 0.06 * bh)
        by0, by1 = max(0, by0), min(H, by1)
        rad = dose * 0.045 * max(W, H)
        strip = img.crop((0, by0, W, by1)).filter(ImageFilter.GaussianBlur(rad))
        arr[by0:by1] = _np(strip)
    else:
        raise ValueError(mode)
    return _img(arr)


# ============================================================
# E1 失败几何 + 边缘证据强度
# ============================================================
def edge_evidence(img, p_a, p_b):
    """沿边线段 (归一化端点) 采样梯度幅值均值 — 证据强度代理"""
    g = np.asarray(ImageOps.exif_transpose(img).convert("L")).astype(np.float32)
    H, W = g.shape
    gx = np.abs(np.diff(g, axis=1, prepend=g[:, :1]))
    gy = np.abs(np.diff(g, axis=0, prepend=g[:1, :]))
    mag = np.sqrt(gx ** 2 + gy ** 2)
    n = 64
    xs = np.linspace(p_a[0], p_b[0], n) * W
    ys = np.linspace(p_a[1], p_b[1], n) * H
    vals = []
    for x, y in zip(xs, ys):
        xi, yi = int(round(x)), int(round(y))
        for dy in range(-6, 7):
            yy = min(H - 1, max(0, yi + dy))
            xi2 = min(W - 1, max(0, xi))
            vals.append(mag[yy, xi2])
    return float(np.mean(vals))


def run_e1(v2, prod):
    print("\n" + "=" * 64)
    print("E1  失败几何: 塌缩对去哪了? (v2 vs 生产模型伪GT)")
    with open(V2_PRED, encoding="utf-8") as f:
        preds = json.load(f)
    files = sorted(UPLOADS.glob("*.jpg")) + sorted(UPLOADS.glob("*.JPG"))
    out = []
    for path in files:
        rec = next(r for r in preds if r["file"] == path.name)
        img = Image.open(path)
        img = ImageOps.exif_transpose(img).convert("RGB")
        pv = predict_prod(prod, img)          # 伪 GT (生产: 8 图全矩形, 用户认可)
        mv, mp = metrics(_flat(rec["corners_pct"])), metrics(pv)
        # 边证据强度 (用生产框作参考边)
        q = pts4(pv)
        ev_top = edge_evidence(img, q[0], q[1])
        ev_bot = edge_evidence(img, q[2], q[3])
        row = {
            "file": path.name,
            "top_w_err": mv["top_w"] - mp["top_w"],
            "bot_w_err": mv["bot_w"] - mp["bot_w"],
            "top_mx": mv["top_mx"], "bot_mx": mv["bot_mx"],
            "top_y_err": mv["top_y"] - mp["top_y"],
            "bot_y_err": mv["bot_y"] - mp["bot_y"],
            "ev_top": ev_top, "ev_bot": ev_bot,
            "prod_ratio": mp["ratio"], "v2_ratio": mv["ratio"],
        }
        out.append(row)
        print(f"  {path.name[:26]:26s} 宽度 v2/prod 顶 {mv['top_w']*100:5.1f}/{mp['top_w']*100:4.1f}%"
              f"  底 {mv['bot_w']*100:5.1f}/{mp['bot_w']*100:4.1f}%"
              f" | 对中点x 顶 {mv['top_mx']*100:5.1f} 底 {mv['bot_mx']*100:5.1f} (画布50)"
              f" | y误差 顶 {row['top_y_err']*100:+5.1f} 底 {row['bot_y_err']*100:+5.1f} pctpt")
        print(f"  {'':26s} 边证据(梯度) 顶 {ev_top:6.1f}  底 {ev_bot:6.1f}"
              f"  v2比值 {mv['ratio']:.2f}  生产比值 {mp['ratio']:.2f}")
    # 相关性: 弱证据边 ↔ 塌缩
    errs, evs = [], []
    for r in out:
        for side in ("top", "bot"):
            e = abs(r[f"{side}_w_err"])
            # 证据弱的一侧误差应更大
            errs.append(e)
            evs.append(r[f"ev_{side}"])
    evs_a, errs_a = np.array(evs), np.array(errs)
    corr = float(np.corrcoef(evs_a, errs_a)[0, 1])
    print(f"  -> 边证据强度 vs |宽度误差| 相关系数: {corr:.3f} (负相关=证据越弱塌得越狠)")
    return out


def _flat(corners_pct):
    out = []
    for x, y in corners_pct:
        out += [x / 100.0, y / 100.0]
    return out


# ============================================================
# E2 默认输出探针
# ============================================================
def run_e2(v2):
    print("\n" + "=" * 64)
    print("E2  无证据输入下的默认输出 (吸引子)")
    probes = []
    for name, arr in [
        ("black", np.zeros((256, 256, 3), np.float32)),
        ("gray0.5", np.full((256, 256, 3), 128.0, np.float32)),
        ("white", np.full((256, 256, 3), 255.0, np.float32)),
    ]:
        probes.append((name, _img(arr)))
    for k in range(4):
        probes.append((f"noise{k}", _img(np.random.rand(256, 256, 3) * 255)))
    ref = ImageOps.exif_transpose(
        Image.open(UPLOADS / "7a114443-11f5-481b-aa24-c6b181c4c4d8.JPG")
        .convert("RGB"))
    ref_small = ref.resize((256, 256))
    probes.append(("photo-blur20", ref_small.filter(ImageFilter.GaussianBlur(20))))
    probes.append(("photo-blur60", ref_small.filter(ImageFilter.GaussianBlur(60))))
    probes.append(("photo-x0.03", _img(_np(ref_small) * 0.03)))

    acc = []
    for name, im in probes:
        c = predict_v2(v2, im)
        p = pts4(c)
        acc.append(c)
        print(f"  {name:12s} TL({p[0][0]*100:5.1f},{p[0][1]*100:5.1f})"
              f" TR({p[1][0]*100:5.1f},{p[1][1]*100:5.1f})"
              f" BL({p[2][0]*100:5.1f},{p[2][1]*100:5.1f})"
              f" BR({p[3][0]*100:5.1f},{p[3][1]*100:5.1f})")
    m = np.mean(acc, axis=0)
    s = np.std(acc, axis=0)
    print(f"  均值: TL({m[0]*100:.1f},{m[1]*100:.1f}) TR({m[2]*100:.1f},{m[3]*100:.1f})"
          f" BL({m[4]*100:.1f},{m[5]*100:.1f}) BR({m[6]*100:.1f},{m[7]*100:.1f})")
    print(f"  标准差(各坐标): {[f'{x*100:.1f}' for x in s]}")
    print("  -> 若各角色坐标均值 ~50 且 std 小: 无证据默认 = 画布中心 (铰链)")


# ============================================================
# E3 因果退化: 单边劣化是否复现塌缩
# ============================================================
def run_e3(v2, prod):
    print("\n" + "=" * 64)
    print("E3  因果实验: 单边证据劣化 -> 剂量依赖塌缩?")

    # (a) 正常图 7a114443: 逐模式劣化底边
    ref = ImageOps.exif_transpose(
        Image.open(UPLOADS / "7a114443-11f5-481b-aa24-c6b181c4c4d8.JPG")
        .convert("RGB"))
    base = predict_v2(v2, ref)
    bm = metrics(base)
    W, H = ref.size
    p = pts4(base)
    bbox = (min(q[0] for q in p) * W, min(q[1] for q in p) * H,
            max(q[0] for q in p) * W, max(q[1] for q in p) * H)
    print(f"  (a) 7a114443 基线: 顶宽 {bm['top_w']*100:.1f}% 底宽 {bm['bot_w']*100:.1f}%"
          f" (正常矩形)")
    for mode in ("shadow", "glare", "blur", "endpoint-kill", "mid-kill"):
        for dose in ([0.9] if mode in ("endpoint-kill", "mid-kill")
                     else [0.3, 0.6, 0.9]):
            im2 = degrade_edge(ref, bbox, "bottom", mode, dose)
            m = metrics(predict_v2(v2, im2))
            print(f"    bottom {mode:13s} dose={dose:.1f}: 底宽 {m['bot_w']*100:5.1f}%"
                  f" (基线 {bm['bot_w']*100:.1f})  底中点x {m['bot_mx']*100:5.1f}"
                  f"  底y {m['bot_y']*100:5.1f} (基线 {bm['bot_y']*100:.1f})"
                  f"  比值 {m['ratio']:.2f}")
    for mode in ("shadow", "glare", "endpoint-kill"):
        for dose in ([0.9] if mode == "endpoint-kill" else [0.6, 0.9]):
            im2 = degrade_edge(ref, bbox, "top", mode, dose)
            m = metrics(predict_v2(v2, im2))
            print(f"    top    {mode:13s} dose={dose:.1f}: 顶宽 {m['top_w']*100:5.1f}%"
                  f" (基线 {bm['top_w']*100:.1f})  顶中点x {m['top_mx']*100:5.1f}"
                  f"  顶y {m['top_y']*100:5.1f} (基线 {bm['top_y']*100:.1f})"
                  f"  比值 {m['ratio']:.2f}")

    # (b) 反向恢复: 提亮 IMG_2649 底部阴影
    print("  (b) 反向实验: 提亮 IMG_2649 底部阴影 (真失败图)")
    im = ImageOps.exif_transpose(Image.open(UPLOADS / "IMG_2649.JPG").convert("RGB"))
    W, H = im.size
    q = pts4(predict_prod(prod, im))
    bbox = (min(x for x, _ in q) * W, min(y for _, y in q) * H,
            max(x for x, _ in q) * W, max(y for _, y in q) * H)
    for dose in (0.0, 0.5, 1.0, 1.5):
        im2 = im if dose == 0.0 else degrade_edge(im, bbox, "bottom", "relight", dose)
        m = metrics(predict_v2(v2, im2))
        print(f"    relight dose={dose:.1f}: 底宽 {m['bot_w']*100:5.1f}%"
              f"  底中点x {m['bot_mx']*100:5.1f}  底y {m['bot_y']*100:5.1f}"
              f"  比值 {m['ratio']:.2f}")

    # (c) 双边劣化: 是否双双铰链
    print("  (c) 双边同时劣化 (shadow 0.9): 应双双塌向中心")
    im2 = degrade_edge(ref, bbox, "top", "shadow", 0.9)
    im2 = degrade_edge(im2, bbox, "bottom", "shadow", 0.9)
    m = metrics(predict_v2(v2, im2))
    print(f"    顶宽 {m['top_w']*100:.1f}%  底宽 {m['bot_w']*100:.1f}%"
          f"  顶中点x {m['top_mx']*100:.1f}  底中点x {m['bot_mx']*100:.1f}"
          f"  顶y {m['top_y']*100:.1f} 底y {m['bot_y']*100:.1f}")


# ============================================================
# E4 标签先验: 各角点角色的均值位置
# ============================================================
def role_stats(anns, label):
    xs = [[] for _ in range(4)]
    ys = [[] for _ in range(4)]
    for a in anns:
        for i, kp in enumerate(a["kp-1"][:4]):
            xs[i].append(kp["x"] / 100.0)
            ys[i].append(kp["y"] / 100.0)
    print(f"  [{label}] n={len(anns)}")
    allx = np.concatenate(xs); ally = np.concatenate(ys)
    print(f"    全体角点均值: ({allx.mean()*100:.1f}, {ally.mean()*100:.1f})%"
          f"   |x-50|均值 {np.abs(allx-0.5).mean()*100:.1f}  |y-50|均值 {np.abs(ally-0.5).mean()*100:.1f}")
    for i, name in enumerate(["TL", "TR", "BL", "BR"]):
        print(f"    {name}: 均值 ({np.mean(xs[i])*100:5.1f},{np.mean(ys[i])*100:5.1f})"
              f"  std ({np.std(xs[i])*100:5.1f},{np.std(ys[i])*100:5.1f})")


def run_e4():
    print("\n" + "=" * 64)
    print("E4  训练标签先验: 角点角色的均值位置 (4旋转对称 => 轨道均值)")
    with open(PROJECT / "data" / "annotations" / "letterbox_annotations.json",
              encoding="utf-8") as f:
        lb = json.load(f)
    with open(PROJECT / "data" / "annotations" / "cropped_annotations.json",
              encoding="utf-8") as f:
        sq = json.load(f)
    role_stats(lb, "letterbox 全量")
    role_stats([a for a in lb if a["variant"]["kind"] != "sqcrop"], "letterbox 不含sqcrop")
    role_stats(sq, "sqcrop (生产训练集)")
    print("  -> 若 letterbox 各角色均值 ~(50,50): 4 旋转轨道均值=画布中心,")
    print("     沉默角点的默认输出被拉向中心铰链; sqcrop 均值应偏边角, 默认=展开矩形")


# ============================================================
# E5 默认输出的模型间对照: v2 vs 生产 (偏置 + 平坦输入吸引子)
# ============================================================
def run_e5(v2, prod):
    print("\n" + "=" * 64)
    print("E5  默认输出对照: fc.bias / 平坦输入吸引子 (v2 vs 生产)")
    for name, m in (("v2", v2), ("prod", prod)):
        b = m.fc.bias.detach().cpu().numpy()
        s = torch.sigmoid(m.fc.bias).detach().cpu().numpy() * 100
        print(f"  [{name}] fc.bias = {[f'{x:+.3f}' for x in b]}")
        print(f"  [{name}] sigmoid(bias) = TL({s[0]:.1f},{s[1]:.1f}) TR({s[2]:.1f},{s[3]:.1f})"
              f" BL({s[4]:.1f},{s[5]:.1f}) BR({s[6]:.1f},{s[7]:.1f})")
    for name, im in [("black", _img(np.zeros((256, 256, 3), np.float32))),
                     ("gray", _img(np.full((256, 256, 3), 128.0, np.float32)))]:
        for mname, m, fn in (("v2", v2, predict_v2), ("prod", prod, predict_prod)):
            c = fn(m, im)
            p = pts4(c)
            print(f"  {name:6s} [{mname:4s}] TL({p[0][0]*100:5.1f},{p[0][1]*100:5.1f})"
                  f" TR({p[1][0]*100:5.1f},{p[1][1]*100:5.1f})"
                  f" BL({p[2][0]*100:5.1f},{p[2][1]*100:5.1f})"
                  f" BR({p[3][0]*100:5.1f},{p[3][1]*100:5.1f})")


# ============================================================
def main():
    print(f"device: {device}")
    v2 = load("models/checkpoints/coarse_best.pth")
    prod = load("deployment/models/checkpoint.pth")

    sections = sys.argv[1:] or ["1", "2", "3", "4", "5"]
    if "1" in sections:
        run_e1(v2, prod)
    if "2" in sections:
        run_e2(v2)
    if "3" in sections:
        run_e3(v2, prod)
    if "4" in sections:
        run_e4()
    if "5" in sections:
        run_e5(v2, prod)


if __name__ == "__main__":
    main()
