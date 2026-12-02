# Heatmap 单模型基础方案 — 方向识别 + 旋转鲁棒 + keystone 保形

日期: 2026-10-04 ｜ 方向: **仅优化模型**（单模型，不做旋转分类器/工程外挂）

## 1. 问题与已证根因

v1.5（`memo-coarse-v1.5.pth`）对真实透视梯形输出恒≈完美矩形。诊断已坐实：

- 数据无辜：45% 源 keystone|k|≥5%，17.5%≥10%；标签 0/7876 角色违规。
- v1.5 对**训练集本身**也压平（keystone 斜率 0.00）；prod（同架构、无旋转增广）斜率 1.01。
- 表征探针：v1.5 的 **GAP 特征线性解不出 keystone**（R²≈0），MLP 也解不出（R²≈-0.05）；位置/尺寸 R² 0.84–0.97。
- 机制：4 向旋转增广让形状幅值（keystone、边倾斜）成为旋转奇函数，GAP 全局向量里只能学均值=矩形；MSE 的位置/尺寸梯度占优，形状通道从未被编码。
- 反证（同批实验）：rot0+hflip 重训斜率回升 0.57（形状可学，但失去旋转鲁棒）；L_shape 直补斜率可达 0.76 但形状非物理（λ_shape 是钝器）；旋转条件化 4 头（teacher forcing）失败（斜率 0.08——backbone 不编码形状，换头无用）。

**结论：凡是把角点压进 GAP 全局向量再回归的输出，保不住形状。必须换输出表征。**

## 2. 为什么热图输出能三者兼得

| 能力 | 失败机制 (GAP+fc) | 热图方案 |
|---|---|---|
| keystone 保形 | 形状幅值被 GAP 压毁，fc 均值回归→矩形 | 角点位置=**峰在哪里**，形状即输出几何本身，不经全局向量瓶颈；每角靠局部证据定位，无均值回归压力 |
| 旋转鲁棒 | 旋转奇函数量被符号对称抵消 | 峰的放置与 keystone 符号无关（角点还是那个角点）；4 旋转数据下卷积+空间解码天然覆盖，**无需旋转分类器** |
| 方向识别 | —（v1.5 朝向头从未失效） | 保留全局 GAP 头。注意：本数据集 orientation 标签= image-frame 横/竖（rot0/180→0, 90/270→1），是全局量非旋转奇函数，GAP 可学 |

与项目长期路线一致：MobileNetV3-Large + UNet「heatmap(4) + presence(1) + offset(8)」。本方案是其最简可验证版（presence 省略——当前数据集恒有单张 memo）。

## 3. 架构（HeatmapCornerNet）

```
输入 256×256 (letterbox 灰度增强, 与 v1.5 完全一致)
FPN-lite (纯 8×8 深特征上采样锁峰慢, 实测后加入 stride-16 浅层):
  stem=MobileNetV2[:14] → 16×16×96     deep=MobileNetV2[14:] → 8×8×1280
  lat1×1(→256) 融合: shallow + upsample(deep) → 2× deconv(256) → 64×64×256
├─ hm_head:  Conv3×3(128)+ReLU → Conv1×1 → 4ch   角点热图 logits (通道=↖↗↙↘ image-frame 角色)
├─ off_head: Conv3×3(128)+ReLU → Conv1×1 → 8ch   峰值亚像素偏移 (dx,dy 各角)
└─ ori_head: GAP(256) → 64 → 1 sigmoid            横/竖 (0=horizontal, 1=vertical)
解码: 每通道 argmax 峰 (px,py) + offset → x=(px+dx)/64, y=(py+dy)/64 → 8-dim [0,1]
```

输出契约与 CornerNet 对齐（corners 8-dim + orientation 1-dim），部署侧 `unletterbox → _reorder_corners_physical`（几何重排，与模型角色序无关）原样可用。

**损失**（配方经单批锁峰实测筛选）：
- 热图 **weighted BCE，pos_weight=200**；高斯目标 radius=3（σ=1），max 融合
- offset L1（仅 GT 峰位）
- 0.3 × orientation BCE（与 v1.5 训练同权重）

> 配方负结果（2026-10-04 单批 8 图锁峰测试）：CenterNet focal（bias −2.19 或 −4.6）被约 1.6 万负格梯度锁死（peak 命中率封顶 0.25，L1 停在 75px）；MSE-to-gaussian 塌缩全零；pos_weight=2000 过冲更差。weighted BCE w200 健康收敛（400 步 L1 17px 仍在降）。

无 L_shape——**第一步用纯空间输出检验核心假设**；若斜率不足再阶梯加码（见 §6）。

## 4. 训练与验收

训练：与 v1.5 严格同源数据/增广（letterbox 全量 4 旋转 6264 样 + hflip + 亮度对比噪声），Adam 1e-3，50 epochs，bf16，**best 按 val 解码角点 L1 选取**（教训：混合损失量级不可进选择）。checkpoint: `models/checkpoints/coarse_best_heatmap.pth`。

验收（`eval_heatmap.py`，与既有口径逐位对齐）：

| 指标 | v1.5 | rot0 单模 | hybrid（已否决） | **heatmap 目标** |
|---|---|---|---|---|
| test L1 @256 | 4.78 | 3.7 (rot0域) | 3.66 | ≤ 4.0，四旋转桶均匀 |
| keystone 斜率 | +0.01 | +0.57 | +0.55 | **≥ 0.55，争取 mild/mod 桶 ≥0.7** |
| 旋转鲁棒 | ✓ | ✗ (全量 10.5) | ✓ | ✓（全量单模型） |
| 真实照片 top/bot | ≈1.00 全平 | 0.96–1.07 | — | 明显非 1、边角合理 |
| orientation acc | 高 | — | — | ≥ 0.95 |

强 keystone 桶（|k|≥0.2，train 仅 21 源）**不设硬指标**——数据饥饿是证据所限，热图只消除压平偏置，不创造证据。

## 5. 风险与预后

- **精度**（中风险）：64×64 热图 + offset，角点 L1 预期 1–3px 量级；若不足 → 提输入 320 或 stride-2 精修头。
- **强桶偏置**（低风险）：局部定位的均值回归压力远小于全局回归，强桶可能反而比 0.57 有所改善，但不承诺。
- **数据量**（低风险）：单类、构图规整、预训练 backbone；同数据 GAP 模型 50 epochs 可训，热图头参数少。
- **部署成本**（后置）：新架构需重导 ONNX；本次只做模型侧验证，部署整合另行决策。

## 6. 阶梯备选（仅在指标不达标时启用）

1. 斜率不足 → 在**解码角点**上加 L_shape（λ 小，0.3–0.5），仍是单模型纯模型侧；
2. 精度不足 → 输入 320 / 热图 stride 2 / offset 加权；
3. 强桶仍平 → 合成透视增强（单应+标签同步）——数据侧，与模型正交。
