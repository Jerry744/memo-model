"""
make_letterbox_splits.py — letterbox 数据集 train/val/test 划分

原则:
- 按**原始照片 (source)** 分组划分, 同一照片的所有旋转/变体样本进同一 split,
  避免同一产品的变体跨 train/test 造成泄漏
- 按原始照片宽高比分层 (wide/standard/portrait), 保证 test 里有原生宽幅照片
- 额外导出两个评估视图:
    letterbox_test_canonical.json — 仅部署精确几何样本 (完整内容居中黑填充)
    letterbox_test_wide.json      — 仅宽幅画布样本 (content_aspect>=1.45, 模拟 16:9 上传)

输出到 data/splits/, 不触碰旧的 train/val/test/train_h 划分。
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def aspect_bucket(w, h):
    r = w / h
    if r >= 1.5:
        return "wide"
    if r <= 0.85:
        return "portrait"
    return "standard"


def main():
    parser = argparse.ArgumentParser(description="划分 letterbox 数据集")
    parser.add_argument("--annotations",
                        default="data/annotations/letterbox_annotations.json")
    parser.add_argument("--out-dir", default="data/splits")
    parser.add_argument("--prefix", default="letterbox_")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wide-threshold", type=float, default=1.45)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    ann_path = project_root / args.annotations
    out_dir = project_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(ann_path, encoding="utf-8") as f:
        annotations = json.load(f)

    # 按 source 分组
    groups = defaultdict(list)
    for ann in annotations:
        groups[ann["source"]].append(ann)

    # 分层
    buckets = defaultdict(list)
    for source, anns in groups.items():
        w, h = anns[0]["source_size"]
        buckets[aspect_bucket(w, h)].append(source)

    rng = random.Random(args.seed)
    train_stems, val_stems, test_stems = set(), set(), set()
    for bucket, sources in sorted(buckets.items()):
        sources = sorted(sources)
        rng.shuffle(sources)
        n = len(sources)
        n_test = max(1, round(n * (1 - args.train_ratio - args.val_ratio)))
        n_val = max(1, round(n * args.val_ratio))
        n_train = n - n_test - n_val
        if n_train < 1:
            raise ValueError(f"分层 {bucket} 样本过少: {n}")
        test_stems.update(sources[:n_test])
        val_stems.update(sources[n_test:n_test + n_val])
        train_stems.update(sources[n_test + n_val:])
        print(f"分层 {bucket}: 共{n}  train={n_train}  val={n_val}  test={n_test}")

    def take(stems):
        return [a for a in annotations if a["source"] in stems]

    train, val, test = take(train_stems), take(val_stems), take(test_stems)
    test_canonical = [a for a in test if a["variant"]["kind"] == "canonical"]
    test_wide = [a for a in test
                 if a["variant"]["content_aspect"] >= args.wide_threshold]
    test_upload_sim = [a for a in test if a["variant"]["kind"] == "upload_sim"]

    outputs = {
        "train": train,
        "val": val,
        "test": test,
        "test_canonical": test_canonical,
        "test_wide": test_wide,
        "test_upload_sim": test_upload_sim,
    }
    for name, data in outputs.items():
        path = out_dir / f"{args.prefix}{name}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        h = sum(1 for a in data if a["orientation"] == 0)
        print(f"{path.name}: {len(data)} 样本  (横={h} 竖={len(data)-h})")

    # 确认无 source 跨 split
    assert not (train_stems & val_stems) and not (train_stems & test_stems) \
        and not (val_stems & test_stems)
    total = len(train) + len(val) + len(test)
    assert total == len(annotations), f"{total} != {len(annotations)}"
    print(f"\n按原始照片分组校验通过, 共 {len(train_stems | val_stems | test_stems)} 张照片")


if __name__ == "__main__":
    main()
