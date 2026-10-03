"""
verify_sqcrop_import.py — 验证 sqcrop 导入改为几何归一后, 语义与现数据集一致

非破坏性证明 (不动任何数据文件):
  1. 用 build_letterbox_dataset.assign_physical_roles 对现有
     cropped_annotations.json (旧版点击序约定) 重算物理槽位
  2. 与 letterbox_annotations.json 中已验证正确的 sqcrop 条目逐点比对
  3. 期望: 全部精确一致 (max diff = 0) —— 即新旧导入殊途同归,
     且新导入对未来任何槽位约定的中间文件都成立

用法: C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe scripts/verify_sqcrop_import.py
"""

import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "scripts"))
from build_letterbox_dataset import assign_physical_roles, normalize_kp_order  # noqa: E402


def main():
    anns = json.load(open(PROJECT / "data/annotations/letterbox_annotations.json",
                          encoding="utf-8"))
    final_sq = {}
    for a in anns:
        if a["variant"]["kind"] == "sqcrop":
            final_sq[Path(a["img"]).name] = a

    sq_anns = json.load(open(PROJECT / "data/annotations/cropped_annotations.json",
                             encoding="utf-8"))
    raw_dir = PROJECT / "data/raw"
    stem_to_src = {p.stem: p.name for p in raw_dir.iterdir() if p.is_file()}
    src_all = json.load(open(
        r"C:\Users\Jerry\Documents\Development\cnn-memo"
        r"\project-1-at-2026-02-26-20-14-4bfd09a2.json", encoding="utf-8"))
    src_by_name = {Path(e["img"]).name: e for e in src_all}

    n_match = n_exact = 0
    max_diff = 0.0
    skipped = {"无源/无图": 0, "源角色缺失": 0, "几何歧义": 0, "最终集缺条目": 0}
    for a in sq_anns:
        name = Path(a["img"]).name
        if "_rot" not in name:
            continue
        stem, rot_s = name.rsplit("_rot", 1)
        src_name = stem_to_src.get(stem)
        src_entry = src_by_name.get(src_name)
        src_img = PROJECT / "data/raw_cropped" / name
        if src_entry is None or src_img.exists() is False:
            skipped["无源/无图"] += 1
            continue
        if normalize_kp_order(src_entry.get("kp-1", [])) is None:
            skipped["源角色缺失"] += 1
            continue
        pts = [(kp["x"], kp["y"]) for kp in a["kp-1"][:4]]
        slots = assign_physical_roles(pts)
        if slots is None:
            skipped["几何歧义"] += 1
            continue
        out_name = f"{name[:-4]}_sq.jpg"
        fin = final_sq.get(out_name)
        if fin is None:
            skipped["最终集缺条目"] += 1
            continue
        fin_pts = [(kp["x"], kp["y"]) for kp in fin["kp-1"][:4]]
        d = max(max(abs(slots[i][0] - fin_pts[i][0]),
                    abs(slots[i][1] - fin_pts[i][1])) for i in range(4))
        max_diff = max(max_diff, d)
        n_match += 1
        if d < 1e-9:
            n_exact += 1

    print(f"最终集 sqcrop 条目: {len(final_sq)}")
    print(f"重算比对: {n_match} 条, 精确一致 {n_exact}, max 坐标差 {max_diff:.2e}")
    print(f"门禁跳过: {skipped}")
    ok = (n_exact == n_match == len(final_sq) and max_diff < 1e-9
          and skipped["几何歧义"] == 0 and skipped["最终集缺条目"] == 0)
    print("PASS" if ok else "FAIL — 新旧导入语义不一致, 需排查")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
