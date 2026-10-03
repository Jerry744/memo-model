"""
make_ablation_splits.py — 消融用 split: 只保留 rotation==0 样本

目的: 验证"4向旋转增广 × GAP 抵消形状量"机制 (见 EXECUTION_REPORT_v1.5 §五.1 诊断)。
只用 rot0 重训后, keystone 回归斜率应回升 (≈1), 从而确认旋转增广是压平根因。

从 letterbox_{train,val,test}.json 过滤 rotation==0, 源分组不变 (无泄漏)。
输出 letterbox_rot0_{train,val,test}.json。

用法:
    C:/Users/Jerry/miniconda3/envs/cnn-dev/python.exe scripts/make_ablation_splits.py
"""

import json
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
SPLITS = PROJECT / "data" / "splits"


def main():
    for name in ["train", "val", "test"]:
        src = SPLITS / f"letterbox_{name}.json"
        data = json.load(open(src, encoding="utf-8"))
        kept = [a for a in data if a["rotation"] == 0]
        kinds = Counter(a["variant"]["kind"] for a in kept)
        out = SPLITS / f"letterbox_rot0_{name}.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(kept, f, ensure_ascii=False, indent=1)
        print(f"{out.name}: {len(kept)}/{len(data)}  kinds={dict(kinds)}")


if __name__ == "__main__":
    main()
