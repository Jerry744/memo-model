# data/ 数据说明书

> 本文件记录每个数据集的**来源、规模、生成方式、备份策略**。
> 原则：git 只保存「怎么再生」（划分 JSON + 标注 JSON + 脚本引用），8.3GB 图片本体走本地+网盘备份。

## 目录总览

| 目录/文件 | 内容 | 规模 | 生成脚本 | 入 git |
|---|---|---|---|---|
| `raw/` | 源照片（Label Studio 手工标注四角点） | 521 张 | （人工拍摄/收集） | ❌ 图片 |
| `raw_cropped/` | 正方形裁剪 + 4 旋转版本 | 1956 张 | `scripts/square_crop.py` | ❌ 图片 |
| `raw_letterbox/` | letterbox 全图数据集（当前主数据集） | 7876 张 | `scripts/build_letterbox_dataset.py` | ❌ 图片 |
| `annotations/` | 标注 JSON（人工标注资产，最贵） | 13MB | 各管线脚本输出 | ✅ |
| `splits/*.json` | 训练/评估划分 | ~20MB | `scripts/make_*split*.py` | ✅ |
| `splits/cache_*.pt` | 训练数据缓存（uint8，key 含标注哈希） | 3.4GB | `scripts/train_coarse.py` 自动生成 | ❌ 可再生 |
| `processed/` | （预留） | 0 | — | ❌ |

## 数据血缘（生成顺序）

```
raw/ + Label Studio 导出标注
  │  scripts/convert_annotations.py     ← 从 cnn-memo 标注格式迁移（补 product_presence）
  ▼
annotations/（角色按 keypointlabels 归一，物理顺序 [TL,TR,BL,BR]）
  │  scripts/square_crop.py             ← 竖版按宽度裁正方形 ×4 旋转 → raw_cropped/
  │  scripts/build_letterbox_dataset.py ← 256² 等比缩放+黑填充（=部署几何），消除裁剪标签泄漏
  ▼                                     ← 4 旋转 × (canonical + K 个随机画幅变体 full/wide/tall/zoom)
raw_letterbox/ + letterbox_annotations.json（7876 样本）
  │  scripts/make_letterbox_splits.py   ← 按【源照片】分组划分（同源变体不跨集，无泄漏）
  ▼                                     ← 按源宽高比分层（wide/standard/portrait）
splits/letterbox_*.json
```

## splits 文件清单

| 文件 | 用途 | 规模 |
|---|---|---|
| `letterbox_{train,val,test}.json` | 主划分（源级分组+分层） | test 806 样本 |
| `letterbox_test_canonical.json` | 评估视图：仅部署精确几何（全内容居中黑填充） | — |
| `letterbox_test_wide.json` | 评估视图：仅宽幅画布（content_aspect≥1.45，模拟 16:9 上传） | — |
| `letterbox_test_upload_sim.json` | 评估视图：上传模拟 | — |
| `letterbox_rot0_{train,val,test}.json` | v1.6 消融/配方：仅 rotation==0 样本 | 1560/201/200 |
| `letterbox_rot0over_{train,val}.json` | 强 keystone 样本（\|k\|≥0.05）3× 过采样（v1.5 诊断 attempt 4） | — |
| `{train,val,test}.json` / `*_h.json` | 早期方形裁剪域划分（历史留档） | — |

## 备份策略

- **必须备份（不可再生）**：`raw/` 源照片 + `annotations/` 标注 → 移动硬盘 + 网盘双备份。
  标注 JSON 已入 git（13MB，GitHub 兜底），源照片是唯一没有第三副本的资产。
- **可再生（无需备份）**：`raw_cropped/`、`raw_letterbox/`、`splits/cache_*.pt`——
  按上面血缘顺序重跑脚本即可从 `raw/` + `annotations/` 重建。
- **重建顺序**：`square_crop.py` / `build_letterbox_dataset.py` → `make_letterbox_splits.py` → 训练（自动生成 cache）。

## 历史教训（详见 docs/EXECUTION_REPORT_v1.5.md / v1.6.md）

1. **标注「顺序=语义」假设必须用数据验证**：数组顺序、标签顺序、坐标系、导出格式之间的每一处对应关系都要实证；
   角色按 keypointlabels 归一（commit 7b4056e），全量审计 `scripts/audit_role_order.py`（0/7876 违反）。
2. **4 向旋转增广 × GAP 会抵消形状量**（keystone/倾斜符号），导致透视梯形被压平——
   v1.6 用 rot0 配方（水平翻转为唯一几何增广）修复，见 `letterbox_rot0_*` 系列。
