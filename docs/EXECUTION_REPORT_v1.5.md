# memo-model v1.5 执行报告

日期: 2026-10-03　|　版本: **v1.5**（git tag `v1.5`）　|　模型: `models/checkpoints/coarse_best.pth`（封版副本 `memo-coarse-v1.5.pth`）

## 一、目标与方案

**目标**: 修复"4:3 训练数据对 16:9 上传 100% 失效"，支持用户任意画幅/构图上传照片的产品定位。

**方案**: letterbox 全图数据管线——训练与部署使用同一几何（等比缩放 + 黑填充进 256² 画布），消除"训练按产品裁方图、部署却看全图"的分布错位；在此之上重建数据增强（4 旋转 × canonical / upload_sim / 宽高比变体 / fill 撑满 / sqcrop 导入）并重训 coarse 模型。模型架构不变（MobileNetV2 + GAP + 8 维角点回归 + 朝向头）。

## 二、结果

### 测试集基准（letterbox_test，806 样本，同一修正标注）

| 模型 | L1 口径 mean / median | L1 <20px | L2 口径 mean / median | L2 <20px |
|---|---|---|---|---|
| **v1.5（本版）** | **4.8 / 3.7 px** | **99%** | **15.8 / 13.1 px** | **79%** |
| 在用生产模型（部署语义） | 25.0 / 26.4 px | 34% | 86.5 / 91.5 px | 0% |

口径说明: **L1** = 每坐标平均绝对误差 ×256（历史 `eval_coarse.py` 口径）; **L2** = 8 坐标欧氏距离 ×256。所有预测均按部署语义经 `_reorder_corners_physical` 物理重排后计分——生产模型原始输出的角点索引约定与标注点击顺序相关，逐索引直接比较会被同对互换惩罚严重夸大（未重排时 L2 达 232 px；初版报告曾误用该数字，本版已更正）。

**生产模型的参照点**: 在其原生分布（旧方形裁剪测试集，同 L1 口径、公平重排）上 mean 19.6 / median 12.6 / **<20px 占 53%**——它在原任务上仍是可靠模型（与历史 eval 16.22px 同水平）。v1.5 的增益集中在**多画幅/多构图泛化**（upload_sim 16:9 模拟: L1 2.3 vs 26.2，L2 7.6 vs 95.7）与角点索引语义的正确性。

**v1.5 按变体/旋转细分**（L2 口径 mean px @256）：

| canonical | upload_sim | zoom | wide | tall | full | sqcrop | fill |
|---|---|---|---|---|---|---|---|
| 13.7 | **7.6** | 13.5 | 15.0 | 15.5 | 16.0 | 16.9 | 23.6 |

四旋转均匀（rot0/90/180/270 = 16.0/15.5/15.7/15.9）；L1 口径 <20px 占 99%。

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

1. **真透视梯形会被矩形化**：8 张真实图输出比值均≈1.00、同对 y 被拉平。**（10-03 诊断修正：并非训练集透视样本少——源标注 45% keystone≥5%、17.5%≥10%，标签经边缘对齐校验正确；根因是 4 向旋转增广 × GAP 全局统计使"旋转奇"形状量（keystone/倾斜符号）在特征中被抵消，模型对训练集本身也压平（形状回归斜率 0.00），而生产模型（无旋转增广）在同一数据上保形（斜率 1.01）。）** 后续：先解决形状可学性（消融旋转增广 / 旋转条件化解码 / 空间热图头），透视/梯形增强为第二步。诊断脚本 `scripts/analyze_perspective_distribution.py` / `probe_shape_representation.py` / `check_rotation_labels.py`，结果在 `logs/`。**→ 已在 v1.6 修复（rot0 配方重训），见 EXECUTION_REPORT_v1.6.md。**
2. **手持遮挡、复杂背景**下的稳健性可继续加强。后续：干扰物增强（有轮廓的遮挡物贴边训练）。
3. fill（撑满构图）变体误差最高（23.6px），可提高其增强权重。

## 六、发布物

- Git: 提交历史已整理，tag **v1.5**；
- 模型: `models/checkpoints/memo-coarse-v1.5.pth`（= `coarse_best.pth`）；
- 部署: `deployment/label_studio_backend/`（letterbox 预处理路径，与训练几何一致）；
- 旧版产物（乱序标注数据集与旧 checkpoint）已按许可移除；生产在用的 `deployment/models/checkpoint.pth` 保留。
