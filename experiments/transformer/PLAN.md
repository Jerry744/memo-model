# Transformer 升级理论分析 — HeatmapCornerNet-T

日期: 2026-12-02 ｜ 方向: 在 heatmap-v1 (coarse_best_heatmap) 基础上引入 transformer 组件，
提升精度，但 **Android/iOS 时延与模型体积不大幅膨胀**。本文 = 理论分析 + 实验设计；
实验结果见同目录 `REPORT.md`。

## 1. 基线（heatmap-v1，现役最佳）

| 项 | 值 |
|---|---|
| 架构 | MobileNetV2[:14]+[14:] → FPN-lite(256d) → 2×deconv → 64×64 → hm4/off8/ori1 |
| 参数 | 5.28M（stem 0.54M / deep 1.68M / decoder 2.10M / lat 0.35M / heads 0.61M） |
| ONNX | 19.3 MB (fp32, opset 17, 烘焙解码, 输出 corners(1,8)+ori(1,1)) |
| 时延 | ORT CPU 桌面参考 18.8 ms/帧 |
| 精度 | letterbox_test L1 **0.49px**、keystone 斜率 **+0.90**、ori acc **1.000**、四旋转桶 0.43–0.56px |

**计算分布（理论核算，256×256 输入）**：backbone ≈ 0.39G MACs，**decoder 2×deconv ≈ 2.1G、
heads 3×3 conv ≈ 2.4G**，合计 ≈ 5.0G MACs。→ **计算大头在解码头而非骨干**；
瓶颈层加注意力的边际成本 < 1.5%。参数大头是 decoder（2.1M，40%）。

## 2. 精度还有哪里可涨（transformer 能碰/不能碰）

已证事实约束了解读空间：

- **L1 0.49px 已接近标注噪声地板**（256 画布上关键点标注精度约 ±1px 量级）→ 全量 L1 大幅下降空间有限，主要看**难例子集**（最差 10% L1）、真实照片、遮挡/杂乱背景。
- **强 keystone 桶 (|k|≥0.2) 是数据饥饿**（train 仅 21 样）→ 注意力**不能创造证据**，但全局形状先验可帮助**部分遮挡/截断角点的外推**（“纸张延续到那里”），对尾部可能有小改善，不承诺。
- **压平问题已由热图表征解决**（形状=峰的落点，不经 GAP 瓶颈）→ 本次**不动输出表征**，热图+offset+ori 契约保持。

transformer 在本管线中机制上能提供的增量：

1. **全局歧义消解**：现解码头只有 3×3 局部卷积，每个角的峰由局部证据决定；杂乱纹理/阴影/相似边缘处局部证据歧义时，self-attention 提供“其他角在哪、四边形长什么样”的全局约束，抑制错峰。
2. **长程依赖**：角点位于纸张边缘外延或被遮挡时，需要从纸面内容整体推断四角，感受野覆盖全图的瓶颈注意力是最便宜的实现。
3. **跨位置一致性**：4 个热图通道共享同一特征图，瓶颈处的空间交互让四角预测间接耦合（现有模型四通道完全独立）。

## 3. 候选方案盘点

| 方案 | 位置 | 参数增量 | MACs 增量 | ONNX/移动端 | 判断 |
|---|---|---|---|---|---|
| **A. 瓶颈 MHSA ×2** | 8×8 deep feat (64 token) | +1.07M (+20%) | +68M (**+1.4%**) | MatMul/Softmax/LN 全支持 | **推荐** |
| B. 浅层窗口注意力 | 16×16 stage (256 token) | +0.5–1M | +数百M | 支持 | 备选：浅层语义弱，收益不确定 |
| C. corner-query cross-attn 解码（DETR-lite） | 替换解码头 | +0.3M | 小 | 支持 | 否：放弃已证热图表征，直接回归有均值回归风险 |
| D. 骨干换 MobileViT/LeViT/EfficientFormer | backbone | ±0–3M | 变化大 | 混合算子延迟变数 | 否：6K 小数据 + 预训练对齐差，风险/收益比差 |
| E. SE/CBAM 对照 | 各级 | +50K | 微 | 支持 | 作非 transformer 对照，可选 |

**方案 A 细节**（HeatmapCornerNet-T）：在 `deep`(8×8×1280) 经 lat1×1 投影到 256d 后、
进入 deconv 解码前，插入 2 个 Pre-LN Transformer encoder block：

```
token 化:   256×8×8 → 64 token × 256d + learnable 2D pos emb (64×256, 导出为常量)
block ×2:   LN → MHSA(4 heads, dropout 0.1) → residual → LN → FFN(256→512→256, GELU, dropout 0.1) → residual
```

- 每 block ≈ 525K 参数（MHSA 262K + FFN 262K）；FFN 比率取 2（标准 ViT 为 4）——64 token 下精度差异可忽略，参数省一半。
- MACs 每 block ≈ 34M，2 block 合计 ≈ 68M，相对全模型 5.0G 占 **1.4%**（注意力 QKᵀ 只有 64²×256×4h ≈ 4M）。
- 位置编码用 learnable 2D（不是 sine）：64 个位置固定网格，导 ONNX 烘焙为常量，零运行时成本。
- Pre-LN + dropout 0.1：小数据（6264 训练样）下训练稳定、抑制过拟合。

## 4. 移动端成本模型与对冲

**体积**：+1.07M 参数 = fp32 ONNX +4.3MB（19.3 → ~23.6MB，**+22%**）。
若预算吃紧，**对冲方案 = T1s**：decoder 宽度 256→192（deconv 1.05M→0.59M ×2、
heads 294K→221K、lat_deep 省 82K，共省 ≈1.15M）→ **净参数 ≈ 与 heatmap-v1 持平**，
且 MACs 反降 ≈1.5G（deconv/head 变窄）→ **体积持平、时延反而更快**。

**时延**：注意力算子（MatMul/Softmax/LN/LayerNormalization）在 opset 17 全部受
ONNX Runtime Mobile 支持；NNAPI/CoreML 委派可走，不可委派时 CPU 回退亦快（64 token）。
预计增量 ≤ 3%。T1s 预计 ≤ 现基线。

**量化**：Linear/MHSA 可 int8 per-channel，LayerNorm/Softmax 保持 fp32（或 int16），
是 ORT/QNN/CoreML 标准做法，无特殊算子。

## 5. 实验设计

**变量控制**：数据/增广/优化器/epoch/best 选取（val 解码角点 L1）与 heatmap-v1 训练
逐项一致（`train_heatmap.py` 配方：letterbox 全量 4 旋转 + hflip + 亮度对比噪声，
Adam 1e-3，50ep，bf16）。唯一变量 = 瓶颈注意力。

| 实验 | 内容 | 目的 |
|---|---|---|
| **T1** | 方案 A 原样（+1.07M） | 隔离注意力的精度效应 |
| **T1s** | 方案 A + decoder 192（体积中性） | 若 T1 胜：验证体积中性版保住增益（部署候选） |

**验收口径**（与 `eval_heatmap.py` 逐位对齐，外加难例子集）：

1. 全量 L1 ≤ 0.49px 且四旋转桶均匀（不劣化）；
2. keystone 斜率 ≥ 0.90（总），强/中桶不劣化；
3. ori acc = 1.000 保持；
4. **难例子集**（heatmap-v1 最差 10% L1 的 test 样本）L1 显著下降 —— 这是注意力的主考场；
5. 8 张真实照片形状不劣化（top/bot、边角）；
6. 体积增幅 ≤ 25%（T1）或 ≈0%（T1s）；ORT CPU 时延增幅 ≤ 15%（T1）或 ≤0%（T1s）。

**时延测量**：两个模型同机 ORT CPU（同线程数）各 100 次取中位数，报告相对值。

## 6. 风险

- **小数据过拟合**（中）：6264 样训 1M 新参数；缓解=保留 ImageNet 预训练骨干、dropout、Pre-LN；若 val L1 震荡加大 → 减到 1 block。
- **收益不显著**（中）：全量指标在噪声地板上，注意力增益可能只体现在难例/遮挡 —— 预先接受“难例显著提升+余项持平”为有价值结论。
- **bf16 注意力数值**（低）：Pre-LN + 损失 fp32 计算（沿用现配方）已规避。
- **导出兼容**（低）：注意力是标准算子；`export_onnx.py` 路径不变，烘焙解码 argmax 不受注意力影响。
