"""
audit_role_order.py — 按物理角色规则全量审计派生数据集的标签方向

用户规则: 在横/纵摆放的物品识别中, x+y 最小的点必须标 ↖ (TL),
对应 ↗=argmax(x-y), ↙=argmin(x-y), ↘=argmax(x-y) [rect-ish 四边形稳健判定]
(与部署 reorder_corners_physical 算法互为交叉验证)

检查: letterbox_annotations.json 全部样本, kp-1 数组槽 i 的点是否在
样本图像帧里处于物理角色 i。按 variant×rotation 分桶, 输出置换模式。

用法: C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe scripts/audit_role_order.py
"""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
OUR_SYMBOLS = {"\u2196": 0, "\u2197": 1, "\u2199": 2, "\u2198": 3}
ROLE_NAME = ["TL", "TR", "BL", "BR"]


def parse_by_label(kp_list):
    """按 keypointlabels 放槽 (标签视角)"""
    c = [None] * 4
    for kp in kp_list:
        s = kp.get("keypointlabels", [""])[0].replace("\ufe0e", "").strip()
        if len(s) > 1:
            s = s[0]
        if s in OUR_SYMBOLS:
            c[OUR_SYMBOLS[s]] = (kp["x"], kp["y"])
    return c if all(p is not None for p in c) else None


def parse_by_index(kp_list):
    """按数组下标放槽 (训练视角: train_coarse 直接用 kp-1[:4])"""
    return [(kp["x"], kp["y"]) for kp in kp_list[:4]]


def roles_by_sum_heuristic(p):
    """用户规则: TL=argmin(x+y), BR=argmax(x+y), TR=argmax(x-y), BL=argmin(x-y)
    返回 role_of_slot: 每个输入点被判成的角色"""
    s = [x + y for x, y in p]
    d = [x - y for x, y in p]
    got = [None] * 4
    got[0] = s.index(min(s))
    got[3] = s.index(max(s))
    got[1] = d.index(max(d))
    got[2] = d.index(min(d))
    if len(set(got)) != 4:
        return None
    role_of = [None] * 4
    for role, slot in enumerate(got):
        role_of[slot] = role
    return role_of


def roles_by_edge_mid(p):
    """部署 reorder_corners_physical 算法: 中点 y 最小的边为顶边, 再按 x 分左右"""
    import math as m
    pts = list(p)
    cx = sum(q[0] for q in pts) / 4.0
    cy = sum(q[1] for q in pts) / 4.0
    cyc = sorted(range(4), key=lambda i: m.atan2(pts[i][1] - cy, pts[i][0] - cx))
    best_e, best_y = 0, float("inf")
    for e in range(4):
        my = (pts[cyc[e]][1] + pts[cyc[(e + 1) % 4]][1]) / 2.0
        if my < best_y:
            best_y, best_e = my, e
    a, b = cyc[best_e], cyc[(best_e + 1) % 4]
    tl, tr = (a, b) if pts[a][0] <= pts[b][0] else (b, a)
    a, b = cyc[(best_e + 2) % 4], cyc[(best_e + 3) % 4]
    bl, br = (a, b) if pts[a][0] <= pts[b][0] else (b, a)
    role_of = [None] * 4
    for role, slot in zip((0, 1, 2, 3), (tl, tr, bl, br)):
        role_of[slot] = role
    return role_of


def perm_pattern(role_of):
    """槽 i 实际是角色 role_of[i]; 返回可读置换模式, 恒等为 '='"""
    if role_of == [0, 1, 2, 3]:
        return "="
    return "".join(ROLE_NAME[r] for r in role_of)


def main():
    anns = json.load(open(PROJECT / "data/annotations/letterbox_annotations.json",
                          encoding="utf-8"))
    stats = defaultdict(Counter)          # (kind,rot) -> Counter(pattern)
    disagree = 0                          # 两判定法不一致 (几何歧义)
    n = 0
    for a in anns:
        p_idx = parse_by_index(a["kp-1"])
        p_lab = parse_by_label(a["kp-1"])
        if p_idx is None or p_lab is None:
            continue
        n += 1
        # 训练用的是数组下标; 同时确认下标与标签一致 (build_entry 按槽写标签)
        r_heu = roles_by_sum_heuristic(p_idx)
        r_mid = roles_by_edge_mid(p_idx)
        if r_heu is None or r_mid is None:
            continue
        if r_heu != r_mid:
            disagree += 1
            key = (a["variant"]["kind"], a["rotation"], "AMBIG")
        else:
            key = (a["variant"]["kind"], a["rotation"], "AGREE")
        stats[key][perm_pattern(r_heu)] += 1

    print(f"样本总数: {n}   两判定法不一致(几何歧义,跳过定罪): {disagree}")
    print("\n=== 按 variant × rotation: 物理角色置换模式 (槽0-3 实际角色) ===")
    kinds = sorted({k for k, _, _ in stats})
    total_bad = Counter()
    for kind in kinds:
        print(f"\n[{kind}]")
        for rot in [0, 90, 180, 270]:
            for amb in ("AGREE", "AMBIG"):
                c = stats.get((kind, rot, amb))
                if not c:
                    continue
                tot = sum(c.values())
                bad = tot - c.get("=", 0)
                total_bad[kind] += bad if amb == "AGREE" else 0
                tag = "" if amb == "AGREE" else " (几何歧义样本)"
                top = ", ".join(f"{pat}:{cnt}" for pat, cnt in c.most_common(5))
                print(f"  rot{rot:3d}{tag}: n={tot:4d} 违反={bad:4d}  {top}")

    print("\n=== 汇总 (仅两法一致样本的违反) ===")
    tot_all = sum(sum(c.values()) for k, c in stats.items() if k[2] == "AGREE")
    tot_bad = sum(total_bad.values())
    for kind in kinds:
        print(f"  {kind:11s}: 违反 {total_bad[kind]}")
    print(f"  总计: {tot_bad}/{tot_all} = {tot_bad / max(tot_all, 1) * 100:.1f}%")

    # 下标 vs 标签一致性 (build_entry 强写, 应恒等)
    mismatch = sum(1 for a in anns
                   if parse_by_index(a["kp-1"]) != parse_by_label(a["kp-1"]))
    print(f"\n数组下标与 keypointlabels 不一致: {mismatch} (build_entry 按槽写标签, 应为 0)")


if __name__ == "__main__":
    main()
