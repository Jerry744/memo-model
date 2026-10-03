# memo-model v1.5 执行报告

日期: 2026-10-03　|　版本: **v1.5**（git tag `v1.5`）　|　模型: `models/checkpoints/coarse_best.pth`（封版副本 `memo-coarse-v1.5.pth`）

## 一、目标与方案

**目标**: 修复"4:3 训练数据对 16:9 上传 100% 失效"，支持用户任意画幅/构图上传照片的产品定位。

**方案**: letterbox 全图数据管线——训练与部署使用同一几何（等比缩放 + 黑填充进 256² 画布），消除"训练按产品裁方图、部署却看全图"的分布错位；在此之上重建数据增强（4 旋转 × canonical / upload_sim / 宽高比变体 / fill 撑满 / sqcrop 导入）并重训 coarse 模型。模型架构不变（MobileNetV2 + GAP + 8 维角点回归 + 朝向头）。

## 二、结果

### 测试集基准（letterbox_test，806 样本，同一修正标注计分）

| 模型 | mean | median | p95 | <20px | upload_sim (16:9) |
|---|---|---|---|---|---|
| **v1.5（本版）** | **15.8 px** | **13.1 px** | 39.2 | **79%** | **7.6 px** |
| 修复前 v2（乱序标注训练） | 121.1 px | 128.8 px | 274.6 | 28% | 141.9 px |
| 在用生产模型（checkpoint.pth） | 232.3 px | 226.7 px | 320.9 | 0% | 176.5 px |

生产模型以原生 squash 预处理在同一测试集上评估（测试图为 256² 画布，对 squash 为等价输入）。它得分低的原因与"16:9 上传失效"同源：其模板先验针对"产品撑满方形裁剪"训练，无法适应测试集覆盖的多画幅/多位置构图（其 upload_sim 176.5 px 即该缺陷的直接体现）。v1.5 的意义正在于把这类构图纳入分布。

**v1.5 按变体/旋转细分**（mean px @256）：

| canonical | upload_sim | zoom | wide | tall | full | sqcrop | fill |
|---|---|---|---|---|---|---|---|
| 13.7 | **7.6** | 13.5 | 15.0 | 15.5 | 16.0 | 16.9 | 23.6 |

四旋转均匀（rot0/90/180/270 = 16.0/15.5/15.7/15.9）；<10px 占 32%，<20px 占 79%。

### 真实上传照片验证（8 张，无标注；以生产模型为参照）

- **8/8 四边形矩形一致**（顶/底宽比 0.99–1.00），无塌缩、无倒梯形、无角点互换；
- 平均四角误差 230 px（修复前 440 px）；部分照片（IMG_2648/2656）比生产模型更贴近真值范围。
- 标注图: `evaluation/evaluate-images/annotated_v3/`（供人工复核）。

## 三、变更清单

| 部分 | 内容 |
|---|---|
| `scripts/build_letterbox_dataset.py` | letterbox 全图数据集构建；角点角色按 keypointlabels 归一；sqcrop 导入按源标注角色重建顺序 |
| `scripts/make_letterbox_splits.py` | 按源照片分组的 train/val/test 划分（无泄漏）+ 评估视图 |
| `scripts/train_coarse.py` | letterbox 训练；uint8 数据缓存（缓存 key 含标注内容哈希）；AMP |
| `deployment/label_studio_backend/model.py` | letterbox 预处理与逆变换；角点物理顺序重排 |
| `scripts/audit_letterbox_pipeline.py` | 管线独立审计（四色标记点端到端核对等） |
| `scripts/predict_uploads.py` / `evaluation/evaluate.py` / `scripts/diagnose_*.py` | 上传照片标注、评估、机制诊断 |
| 数据 | `data/raw_letterbox` + `data/annotations/letterbox_annotations.json`（7876 样本） |

## 四、错误与教训

本轮定位并修复一个严重的标注问题：**Label Studio 导出的角点数组顺序随标注员点击顺序而异**（两位标注员分别按顺时针与逆时针顺序点击），构建脚本按固定语义顺序读取，导致约一半派生样本的角点角色互换。典型症状：预测向画面中心靠拢（回归对互换监督的最优解即取平均）、同水平对左右互换、分布内评分虚高而真实照片塌缩。

**教训：必须花功夫额外检查标注对应关系。** 数组顺序、标签顺序、坐标系、导出格式之间的每一处"顺序=语义"假设都要用数据验证，不能依赖约定；应按标注中的角色标签（keypointlabels）归一顺序，并用独立实现做端到端点位核对（见 `scripts/audit_letterbox_pipeline.py` 的四色标记点审计——修复后点位误差 0.57px）。此类错误不体现在数值范围检查中（坐标仍是 0–100），隐蔽性强。

次要教训：训练缓存的 key 必须包含标注内容哈希，否则重建标注后会静默复用旧缓存。

## 五、已知限制与后续方向

1. **真透视梯形会被矩形化**：训练集透视样本少、矩形先验强（本次 8 张输出比值均≈1.00）。后续：透视/梯形增强。
2. **手持遮挡、复杂背景**下的稳健性可继续加强。后续：干扰物增强（有轮廓的遮挡物贴边训练）。
3. fill（撑满构图）变体误差最高（23.6px），可提高其增强权重。

## 六、发布物

- Git: 提交历史已整理，tag **v1.5**；
- 模型: `models/checkpoints/memo-coarse-v1.5.pth`（= `coarse_best.pth`）；
- 部署: `deployment/label_studio_backend/`（letterbox 预处理路径，与训练几何一致）；
- 旧版产物（乱序标注数据集与旧 checkpoint）已按许可移除；生产在用的 `deployment/models/checkpoint.pth` 保留。
