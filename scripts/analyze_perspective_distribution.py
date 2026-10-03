"""
analyze_perspective_distribution.py — 梯形/透视形状分布 + 模型压平程度量化

回答: 为什么 v1.5 对真实透视梯形的鲁棒性下降 (输出比值恒≈1.0)?

  D1 形状分布   : 源标注 (491) / 派生 letterbox 集 (样本级+源级) 的
                  keystone(顶宽/底宽比) 与 水平对 y 差 分布
  D2 压平量化   : v1.5 在 letterbox_test / train 上, 按 GT keystone 分桶,
                  看输出 keystone 是否被拉回 ~1.0 (回归斜率)
  D3 模型对照   : 同一批 test 源的 canonical 图上, prod(压扁) vs v1.5(letterbox)
                  的 keystone 保持度 —— prod 是否真的保留了梯形

用法: C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe scripts/analyze_perspective_distribution.py
"""

import json
import math
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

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
CNN_MEMO = Path(r"C:\Users\Jerry\Documents\Development\cnn-memo")
sys.path.insert(0, str(PROJECT / "deployment" / "label_studio_backend"))

import torch  # noqa: E402
from torchvision import transforms  # noqa: E402

from corner_net import CornerNet  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)
np.random.seed(0)

# 生产 dataset.py 的角色映射 (顺序 [TL,TR,BR,BL]), 仅用于读源标注
PROD_SYMBOLS = {"\u2196": 0, "\u2197": 1, "\u2198": 2, "\u2199": 3}
# 本项目约定 [TL,TR,BL,BR]
OUR_SYMBOLS = {"\u2196": 0, "\u2197": 1, "\u2199": 2, "\u2198": 3}


def label_symbol(kp):
    labels = kp.get("keypointlabels", [])
    if not labels:
        return None
    s = labels[0].strip()
    if len(s) > 1:
        s = s[0]
    return s


def parse_quad(kp_list, symbol_map):
    """kp-1 (点击顺序) -> 按角色归一的 4 点 (x,y) 百分比; 失败返回 None"""
    corners = [None] * 4
    for kp in kp_list:
        sym = label_symbol(kp)
        if sym in symbol_map:
            corners[symbol_map[sym]] = (kp["x"], kp["y"])
    return corners if all(c is not None for c in corners) else None


# ============================================================
# 形状指标 (输入: 4 点 [TL,TR,BL,BR], x/y 百分比或像素, 同一坐标系)
# ============================================================
def shape_metrics(p):
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = p
    top_w = math.hypot(x1 - x0, y1 - y0)
    bot_w = math.hypot(x3 - x2, y3 - y2)
    ratio = top_w / bot_w if bot_w > 1e-9 else float("nan")
    keystone = (top_w - bot_w) / (top_w + bot_w) * 2.0 if (top_w + bot_w) > 1e-9 else 0.0
    dy_top = abs(y1 - y0)          # 顶对 y 差
    dy_bot = abs(y3 - y2)          # 底对 y 差
    # 左右边倾斜: 顶点与底点的 x 偏移
    lean_l = abs(x2 - x0)
    lean_r = abs(x3 - x1)
    return {
        "ratio": ratio,
        "keystone": keystone,       # >0 倒梯形(顶宽), <0 正梯形
        "dy_top": dy_top,
        "dy_bot": dy_bot,
        "lean": max(lean_l, lean_r),
    }


def bucket_keystone(k):
    a = abs(k)
    if a < 0.02:
        return "rect(<2%)"
    if a < 0.05:
        return "mild(2-5%)"
    if a < 0.10:
        return "mod(5-10%)"
    return "strong(>=10%)"


BUCKETS = ["rect(<2%)", "mild(2-5%)", "mod(5-10%)", "strong(>=10%)"]


def summarize(rows, title):
    print(f"\n--- {title}  (n={len(rows)}) ---")
    ks = np.array([r["keystone"] for r in rows])
    ratios = np.array([r["ratio"] for r in rows])
    dys = np.array([max(r["dy_top"], r["dy_bot"]) for r in rows])
    print(f"  keystone |k|: mean={np.abs(ks).mean():.4f}  median={np.median(np.abs(ks)):.4f}"
          f"  p90={np.percentile(np.abs(ks), 90):.4f}  max={np.abs(ks).max():.4f}")
    print(f"  top/bot 比值: p5={np.nanpercentile(ratios, 5):.3f}  median={np.nanmedian(ratios):.3f}"
          f"  p95={np.nanpercentile(ratios, 95):.3f}")
    print(f"  水平对 y 差 (max of two pairs): median={np.median(dys):.2f}%  p90={np.percentile(dys, 90):.2f}%"
          f"  max={dys.max():.2f}%")
    counts = {b: 0 for b in BUCKETS}
    for r in rows:
        counts[bucket_keystone(r["keystone"])] += 1
    for b in BUCKETS:
        print(f"    {b:14s}: {counts[b]:5d}  ({counts[b] / len(rows) * 100:.1f}%)")
    return counts


# ============================================================
# 模型
# ============================================================
def load(ckpt, num_ori=None):
    state = torch.load(PROJECT / ckpt, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    if num_ori is None:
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


def out_corners(out):
    if isinstance(out, dict):
        out = out["corners"]
    return out[0].detach().cpu().numpy()


def predict_squash(model, img):
    """prod 预处理: 灰度增强 + 直接压扁 256"""
    t = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])(gray_enhance(img))
    with torch.no_grad():
        return out_corners(model(t.unsqueeze(0).to(device)))


def predict_letterbox_canvas(model, canvas_img):
    """v1.5: 对已渲染的 letterbox 画布 (256x256) 灰度增强后前向"""
    t = transforms.ToTensor()(gray_enhance(canvas_img.resize((256, 256), Image.BILINEAR)))
    with torch.no_grad():
        return out_corners(model(t.unsqueeze(0).to(device)))


def pts4(c8):
    return [(c8[i * 2] * 100.0, c8[i * 2 + 1] * 100.0) for i in range(4)]


def unletterbox_pts(p, src_w, src_h):
    """画布百分比 -> 源图百分比 (canonical: 全图 letterbox 居中)"""
    scale = min(256 / src_w, 256 / src_h)
    cw = max(1, round(src_w * scale))
    ch = max(1, round(src_h * scale))
    pad_x = (256 - cw) // 2
    pad_y = (256 - ch) // 2
    out = []
    for x, y in p:
        xo = (x / 100 * 256 - pad_x) / cw
        yo = (y / 100 * 256 - pad_y) / ch
        out.append((min(max(xo, 0), 1) * 100, min(max(yo, 0), 1) * 100))
    return out


# ============================================================
def main():
    print(f"device: {device}")

    # ---------- D1 形状分布 ----------
    print("\n" + "=" * 64)
    print("D1  形状分布 (源标注 vs 派生集)")

    src_rows = {}
    for name, fname in [
        ("源标注 2026-02-26 (491, 训练用)", "project-1-at-2026-02-26-20-14-4bfd09a2.json"),
        ("源标注 2025-11-17 (202, 早期)", "project-1-at-2025-11-17-22-37-094b2503.json"),
    ]:
        anns = json.load(open(CNN_MEMO / fname, encoding="utf-8"))
        rows, names = [], []
        for a in anns:
            q = parse_quad(a.get("kp-1", []), OUR_SYMBOLS)
            if q is None:
                continue
            rows.append(shape_metrics(q))
            names.append(a["img"].split("/")[-1])
        summarize(rows, name)
        src_rows[name] = (rows, names)

    # 派生 letterbox 集: 样本级 + 源级(去重)
    lb = json.load(open(PROJECT / "data/annotations/letterbox_annotations.json", encoding="utf-8"))
    rows_all, rows_by_source, seen = [], {}, set()
    for a in lb:
        q = parse_quad(a["kp-1"], OUR_SYMBOLS)
        if q is None:
            continue
        m = shape_metrics(q)
        rows_all.append(m)
        if a["source"] not in seen:
            seen.add(a["source"])
            rows_by_source[a["source"]] = m
    summarize(rows_all, "派生 letterbox 集 (样本级, 受旋转/变体加权)")
    summarize(list(rows_by_source.values()), "派生 letterbox 集 (源级去重)")

    # 源级: 训练 491 里最"梯形"的 top10
    rows, names = src_rows["源标注 2026-02-26 (491, 训练用)"]
    order = np.argsort([-abs(r["keystone"]) for r in rows])[:10]
    print("\n  源标注中最梯形的 10 张 (|keystone| 降序):")
    for i in order:
        r = rows[i]
        print(f"    {names[i][:44]:44s} k={r['keystone']:+.3f} ratio={r['ratio']:.3f}"
              f" dy_top={r['dy_top']:.1f} dy_bot={r['dy_bot']:.1f}")

    # ---------- D2 v1.5 压平量化 ----------
    print("\n" + "=" * 64)
    print("D2  v1.5 输出 keystone vs GT (letterbox_test / train 子样)")

    v15 = load("models/checkpoints/memo-coarse-v1.5.pth")

    def eval_split(split_path, limit=None):
        anns = json.load(open(PROJECT / split_path, encoding="utf-8"))
        if limit and len(anns) > limit:
            idx = np.random.choice(len(anns), limit, replace=False)
            anns = [anns[i] for i in idx]
        gt_rows, out_rows, metas = [], [], []
        for a in anns:
            q = parse_quad(a["kp-1"], OUR_SYMBOLS)
            if q is None:
                continue
            img_path = PROJECT / "data/raw_letterbox" / Path(a["img"]).name
            if not img_path.exists():
                continue
            canvas = Image.open(img_path)
            c8 = predict_letterbox_canvas(v15, canvas)
            gt_rows.append(shape_metrics(q))
            out_rows.append(shape_metrics(pts4(c8)))
            metas.append(a)
        return gt_rows, out_rows, metas

    for split, limit in [("data/splits/letterbox_test.json", None),
                         ("data/splits/letterbox_train.json", 800)]:
        gt_rows, out_rows, metas = eval_split(split, limit)
        print(f"\n  [{split}]  n={len(gt_rows)}")
        for b in BUCKETS:
            sel = [i for i, g in enumerate(gt_rows) if bucket_keystone(g["keystone"]) == b]
            if not sel:
                continue
            gk = np.array([gt_rows[i]["keystone"] for i in sel])
            ok = np.array([out_rows[i]["keystone"] for i in sel])
            gdy = np.array([max(gt_rows[i]["dy_top"], gt_rows[i]["dy_bot"]) for i in sel])
            ody = np.array([max(out_rows[i]["dy_top"], out_rows[i]["dy_bot"]) for i in sel])
            # 输出对 GT 的回归斜率 (过原点)
            slope = float((gk * ok).sum() / (gk * gk).sum()) if (gk * gk).sum() > 0 else float("nan")
            print(f"    {b:14s} n={len(sel):4d}  GT k: {gk.mean():+.3f}->{ok.mean():+.3f}  "
                  f"斜率={slope:.2f}  |k|误差={np.abs(ok - gk).mean():.3f}  "
                  f"对y差: {gdy.mean():.1f}%->{ody.mean():.1f}%")

    # ---------- D3 prod vs v1.5 同图对照 ----------
    print("\n" + "=" * 64)
    print("D3  同图对照: prod(压扁) vs v1.5(letterbox)  —— test 源的 rot0_canonical")

    prod = load("deployment/models/checkpoint.pth")
    test_anns = json.load(open(PROJECT / "data/splits/letterbox_test.json", encoding="utf-8"))
    canons = [a for a in test_anns if a["variant"]["kind"] == "canonical" and a["rotation"] == 0]
    print(f"  test 源 canonical 样本: {len(canons)}")

    print(f"  {'source':40s} {'GT k':>7s} {'prod k':>7s} {'v1.5 k':>7s}  "
          f"{'GT ratio':>8s} {'prod':>6s} {'v1.5':>6s}")
    pk, vk, gk = [], [], []
    for a in canons:
        q = parse_quad(a["kp-1"], OUR_SYMBOLS)
        if q is None:
            continue
        stem = Path(a["img"]).name
        src_name = a["source"]
        src_img_path = PROJECT / "data/raw" / src_name
        canvas_path = PROJECT / "data/raw_letterbox" / stem
        if not (src_img_path.exists() and canvas_path.exists()):
            continue
        src_img = Image.open(src_img_path)
        sw, sh = ImageOps.exif_transpose(src_img.convert("RGB")).size

        g = shape_metrics(q)
        # prod: 压扁原图 -> 输出即源图百分比
        c8p = predict_squash(prod, src_img)
        # v1.5: canonical 画布 -> 逆 letterbox -> 源图百分比
        c8v = predict_letterbox_canvas(v15, Image.open(canvas_path))
        op = shape_metrics(pts4(c8p))
        ov = shape_metrics(unletterbox_pts(pts4(c8v), sw, sh))

        pk.append(op["keystone"])
        vk.append(ov["keystone"])
        gk.append(g["keystone"])
        print(f"  {src_name[:40]:40s} {g['keystone']:+7.3f} {op['keystone']:+7.3f} {ov['keystone']:+7.3f}  "
              f"{g['ratio']:8.3f} {op['ratio']:6.2f} {ov['ratio']:6.2f}")

    gk, pk, vk = map(np.array, (gk, pk, vk))
    if len(gk):
        sp = float((gk * pk).sum() / (gk * gk).sum())
        sv = float((gk * vk).sum() / (gk * gk).sum())
        print(f"\n  汇总: GT |k| mean={np.abs(gk).mean():.3f}   "
              f"prod |k|={np.abs(pk).mean():.3f} (斜率={sp:.2f})   "
              f"v1.5 |k|={np.abs(vk).mean():.3f} (斜率={sv:.2f})")
        print("  (斜率=输出 keystone 对 GT keystone 的过原点回归; 1=保形, 0=压平)")

    # ---------- D4 形状学习失败的机制分解 ----------
    print("\n" + "=" * 64)
    print("D4  机制分解: 形状斜率 按 旋转 / 变体 / 画幅占比 (train 子样 n=1600)")

    anns = json.load(open(PROJECT / "data/splits/letterbox_train.json", encoding="utf-8"))
    idx = np.random.choice(len(anns), min(1600, len(anns)), replace=False)
    recs = []
    for i in idx:
        a = anns[i]
        q = parse_quad(a["kp-1"], OUR_SYMBOLS)
        if q is None:
            continue
        img_path = PROJECT / "data/raw_letterbox" / Path(a["img"]).name
        if not img_path.exists():
            continue
        c8 = predict_letterbox_canvas(v15, Image.open(img_path))
        g, o = shape_metrics(q), shape_metrics(pts4(c8))
        xs = [p[0] for p in q]
        ys = [p[1] for p in q]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys)) / 10000.0  # 画幅占比
        recs.append({"g": g, "o": o, "rot": a["rotation"],
                     "kind": a["variant"]["kind"], "area": area})

    def slope(sel, gkey="keystone", okey="keystone"):
        g = np.array([r["g"][gkey] for r in sel])
        o = np.array([r["o"][okey] for r in sel])
        if (g * g).sum() < 1e-6 or len(sel) < 8:
            return float("nan"), len(sel)
        return float((g * o).sum() / (g * g).sum()), len(sel)

    print("\n  按旋转 (keystone / 对y差 两维斜率):")
    for rot in [0, 90, 180, 270]:
        sel = [r for r in recs if r["rot"] == rot]
        sk, n = slope(sel)
        sdy, _ = slope(sel, "dy_top", "dy_top")
        sdy2, _ = slope(sel, "dy_bot", "dy_bot")
        print(f"    rot{rot:3d}: n={n:4d}  keystone斜率={sk:+.2f}  dy_top斜率={sdy:+.2f}  dy_bot斜率={sdy2:+.2f}")

    print("\n  按变体 (rot0+180 子集, 避免旋转混淆):")
    for kind in ["canonical", "sqcrop", "fill", "zoom", "full", "wide", "tall", "upload_sim"]:
        sel = [r for r in recs if r["kind"] == kind and r["rot"] in (0, 180)]
        if not sel:
            continue
        sk, n = slope(sel)
        mean_area = float(np.mean([r["area"] for r in sel]))
        print(f"    {kind:11s}: n={n:4d}  keystone斜率={sk:+.2f}  画幅占比mean={mean_area:.2f}")

    print("\n  按画幅占比四分位 (全部旋转):")
    areas = np.array([r["area"] for r in recs])
    for qi, (lo, hi) in enumerate([(0, 25), (25, 50), (50, 75), (75, 100)]):
        a_lo, a_hi = np.percentile(areas, lo), np.percentile(areas, hi)
        sel = [r for r in recs if a_lo <= r["area"] <= a_hi]
        sk, n = slope(sel)
        sdy, _ = slope(sel, "dy_top", "dy_top")
        print(f"    Q{qi + 1} area[{a_lo:.2f},{a_hi:.2f}]: n={n:4d}  keystone斜率={sk:+.2f}  dy_top斜率={sdy:+.2f}")

    # 形状误差 vs 画幅占比的直接相关 (strong keystone 样本)
    strong = [r for r in recs if abs(r["g"]["keystone"]) >= 0.05]
    if strong:
        errs = [abs(r["o"]["keystone"] - r["g"]["keystone"]) for r in strong]
        ars = [r["area"] for r in strong]
        corr = float(np.corrcoef(ars, errs)[0, 1])
        print(f"\n  strong(|k|>=5%) 样本 n={len(strong)}: 画幅占比 vs |k|误差 相关 = {corr:+.2f}")

    out_path = PROJECT / "logs/perspective_distribution.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "gt_keystone": gk.tolist(), "prod_keystone": pk.tolist(),
            "v15_keystone": vk.tolist(),
        }, f, ensure_ascii=False, indent=1)
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
