# ============================================================
# memo-model-v2 项目提案（Project Proposal）
# ============================================================
# 从两阶段 CNN Pipeline 到单模型端到端白板检测
# ============================================================

## 1. 背景与动机

### 现状（cnn-memo phase 1）
当前 `cnn-memo` 实现了一个**两阶段角点检测 pipeline**：

| 阶段 | 模型 | 输入 | 输出 | 作用 |
|------|------|------|------|------|
| Stage 1 (Coarse) | MobileNetV2 | 整图 256×256 | 8 维 (4角点×2坐标) | 粗定位四个角点 |
| Stage 2 (Fine) | Vanilla CNN | 32×32 裁剪块 | 2 维 (Δx, Δy) | 精修单个角点位置 |

**痛点：**
- 两阶段推理延迟高（需两次前向传播 + 裁剪后处理）
- 误差累积：Stage 1 的定位误差直接影响 Stage 2 的裁剪区域
- 无法判断「产品是否在图像内」—— 当前模型对无产品的图像也会强制输出角点
- 无法判断「图像是否清晰」—— 无法在模糊图像上跳过推理，浪费算力
- 标注格式受限：Label Studio 使用 KeyPointLabels（打点），无法利用空间密度信息
- 模型导出和部署流程分散（两个独立 checkpoint）

### 目标（memo-model-v2）
**一个模型，解决所有问题：**

```
输入: 图像 (RGB, 动态尺寸)
  ↓
MobileNetV3 Backbone (预训练)
  ├── GAP → [B, 1280]
  │    ├── Head: Product Presence (sigmoid) → 产品是否在图像内
  │    └── Head: Image Clarity (sigmoid)     → 图像是否清晰（能否按快门）
  ↓ 提取多尺度特征
UNet 中间层特征融合 (skip connections)
  ↓
多输出头 (Multi-head):
  ├── Head 1: Segmentation (1通道)  → 白板分割 mask (sigmoid)
  ├── Head 2: Corners (8维)         → 4 角点坐标 (从 mask 轮廓 + 监督)
  └── (Head 1 可推导 BBox)
  ↓
输出: 分割 mask + 角点坐标 + 产品存在概率 + 图像清晰度
```

**推理门控逻辑：**
```
input image
  → Clarity Head: blurry? → 直接返回「不可按快门」，跳过所有后续推理
  → Presence Head: 无产品? → 返回「无产品」，跳过分割/角点
  → Segmentation Head → mask
  → Corners: 从 mask 轮廓提取 4 个角点
```

---

## 2. 新架构设计

### 2.1 骨干网络：MobileNetV3-Large

**选择理由：**
- MobileNetV3 是 V2 的直接升级，引入：
  - Hard-swish 激活（更平滑，推理更快）
  - Squeeze-and-Excitation (SE) 通道注意力
  - NAS 搜索得到的最优架构
- 预训练权重通过 `timm` 库获取，支持动态输入尺寸
- 与 V2 相比，Top-1 Accuracy 提升 ~3.5%（ImageNet），延迟相当

**特征提取点（UNet skip connection 来源）：**

```
MobileNetV3-Large 特征金字塔:
  Stage 1: input → [B, 16,  H/2,  W/2]   (early detail)
  Stage 2:        → [B, 24,  H/4,  W/4]   (low-level)
  Stage 3:        → [B, 40,  H/8,  W/8]   (mid-level)
  Stage 4:        → [B, 80,  H/16, W/16]  (semantic)
  Stage 5:        → [B, 160, H/32, W/32]  (deep)
```

### 2.2 UNet 中间层特征融合

```
输入图像
    ↓
[Backbone: MobileNetV3]
    ├── GAP → Global Heads (Presence + Clarity)
    ↓
多尺度特征提取 (Stage 1~5)
    ↓
[UNet Decoder]
  UpSample + Skip Connection (融合 Stage 4→3→2→1)
    ↓
统一特征图 [B, 256, H/4, W/4]
    ↓
[Dense Output Heads]
```

**UNet 解码器设计：**
- 使用转置卷积（Transposed Conv）或双线性上采样 + 3×3 Conv
- Skip connection 将同尺度 backbone 特征与解码器特征拼接
- 输出特征图尺寸：输入尺寸的 1/4（平衡精度与计算量）

### 2.3 多输出头设计

#### Global Head A: Product Presence（产品存在性）
```
输入: Backbone GAP → [B, 1280]
  ↓  FC: 1280 → 256 → 64 → 1
  ↓  Sigmoid → [0, 1] (0=无产品, 1=有产品)
输出: [B, 1]
```
- 有 polygon 标注 → target = 1，无 polygon → target = 0
- 推理时：若 Presence < 0.5，直接返回「无产品」，不输出角点

#### Global Head B: Image Clarity（图像清晰度 / 可否按快门）
```
输入: Backbone GAP → [B, 1280]
  ↓  FC: 1280 → 256 → 64 → 1
  ↓  Sigmoid → [0, 1] (0=模糊, 1=清晰)
输出: [B, 1]
```
- 标注来源：Label Studio `clarity` Choices（clear / blurry）
- **推理时作为前置门控**：模糊图像直接跳过，节省 90%+ 推理算力
- 清晰度是全局属性，GAP 特征完全够用，不需要密集预测

#### Dense Head 1: Segmentation（白板分割 mask）
```
输入: [B, 256, H/4, W/4]
  ↓  3×3 Conv → 64 channels
  ↓  1×1 Conv → 1 channel
  ↓  Sigmoid  → [0, 1] 分割概率
输出: [B, 1, H/4, W/4]
```
- 训练目标：从 Label Studio polygon → 填充生成二值 mask
- 推理后处理：阈值化 → 轮廓提取 → 4 角点

#### Dense Head 2: Corners（角点坐标，辅助监督）
```
输入: [B, 256, H/4, W/4]
  ↓  3×3 Conv → 64 channels
  ↓  1×1 Conv → 8 channels (4角点 × x,y)
  ↓  Sigmoid → [0, 1] 归一化坐标
输出: [B, 8] (tl_x, tl_y, tr_x, tr_y, br_x, br_y, bl_x, bl_y)
```
- 辅助监督：直接从 polygon 4 个顶点获取 GT
- 推理时以 Segmentation mask 的轮廓提取为主，此头用于训练时加速收敛

---

## 3. Label Studio 新项目定义

### 3.1 标注方案

**核心决策：使用 PolygonLabels 代替 KeyPointLabels**

- 一个四边形 = 同时完成了 Segmentation + Corners + BBox
- 不画 polygon = 产品不在图内（Presence = 0）
- 新增 `clarity` 全局标签：每张图标注清晰/模糊

### 3.2 新项目 XML 配置

```xml
<View>
  <!-- ① 图像清晰度（全局，每张图必标） -->
  <Header value="① 图像是否清晰（能否按快门）"/>
  <Choices name="clarity" toName="image" required="true">
    <Choice value="clear" alias="清晰，可按快门"/>
    <Choice value="blurry" alias="模糊，不可按快门"/>
  </Choices>

  <View style="margin-top: 12px"/>

  <!-- ② 白板四边形（Segmentation + Corners） -->
  <Header value="② 白板四边形（顺时针：左上→右上→右下→左下）"/>
  <PolygonLabels name="whiteboard" toName="image"
                 strokeWidth="3" pointSize="small"
                 opacity="0.7" fillOpacity="0.2">
    <Label value="whiteboard" background="#0061ff"/>
  </PolygonLabels>

  <Image name="image" value="$image" zoom="true" rotateControl="true"/>
</View>
```

### 3.3 标注逻辑

| 图像状态 | clarity 标注 | polygon 标注 |
|----------|-------------|-------------|
| 清晰 + 有白板 | clear | 画四边形 |
| 清晰 + 无白板 | clear | 不画 |
| 模糊 | blurry | 不画 |

### 3.4 Ground Truth 推导

| 模型输出头 | GT 来源 | 推导方式 |
|-----------|---------|---------|
| Clarity Head | `clarity` Choices | clear=1, blurry=0 |
| Presence Head | polygon 是否存在 | 有 polygon=1, 无=0 |
| Segmentation Head | `whiteboard` polygon | cv2.fillPoly → 二值 mask |
| Corners Head | `whiteboard` polygon | polygon 的 4 个顶点坐标 |
| BBox（可选） | Segmentation mask | mask 的 x_min, y_min, x_max, y_max |

### 3.5 数据迁移计划
1. **已有标注（cnn-memo）**：解析现有 JSON，提取角点坐标，生成 polygon 格式
2. **新增 Clarity 标签**：需要人工补充标注「图像是否清晰」
3. **新标注流程**：在 Label Studio 中创建新项目，导入 `data/raw/` 图像，按新 XML 配置标注

---

## 4. 开发路线图

### Phase 1: 环境与数据准备（当前阶段）
- [x] 创建 `memo-model-v2` 项目文件夹
- [x] 设置目录结构
- [x] 编写 `requirements.txt`
- [x] 复制 `training-set-1` 到 `data/raw/`（521 张图像）
- [x] 初始化 git 仓库（2 次提交，main 分支）
- [x] 编写 PR 文档
- [ ] 在 Label Studio 中创建新项目（使用新 XML 配置）
- [ ] 导入 data/raw/ 图像到新项目
- [ ] 编写标注格式转换脚本（`scripts/convert_annotations.py`）

### Phase 2: 模型实现
- [ ] 实现 `models/mobilenetv3_unet.py`（骨干 + UNet 解码器 + GAP global heads）
- [ ] 实现 Segmentation Head（`models/heads/segmentation_head.py`）
- [ ] 实现 Corners Head（`models/heads/corners_head.py`）
- [ ] 实现 Global Heads（Presence + Clarity 共享 GAP）
- [ ] 单元测试（模型前向传播、输出形状验证、门控逻辑）

### Phase 3: 训练管道
- [ ] 实现 `training/dataset.py`（polygon → mask 生成 + 数据增强）
- [ ] 实现 `training/losses.py`（dice/bce segmentation loss + presence loss + clarity loss + corners loss）
- [ ] 实现 `training/train.py`（训练循环 + 门控损失 + 检查点保存）
- [ ] 超参数调优（损失权重、输入尺寸、数据增强策略）

### Phase 4: 评估与可视化
- [ ] 实现 `evaluation/evaluate.py`（MSE、IoU、Presence Acc、Clarity Acc）
- [ ] 实现结果可视化（`evaluation/visualize.py`）
- [ ] 与 phase 1（两阶段 CNN）对比实验

### Phase 5: 部署与集成
- [ ] 实现 ONNX 导出（`deployment/onnx_export.py`）
- [ ] 搭建 Label Studio ML Backend（`deployment/label_studio_backend/`）
- [ ] 编写 Docker 配置（`deployment/docker/`）
- [ ] 推理 API + 门控逻辑（先判断 clarity/presence 再跑分割）

---

## 5. 文件结构总览

```
memo-model-v2/
├── data/
│   ├── raw/                  # 原始训练图像（521 张）
│   ├── annotations/          # Label Studio 导出标注
│   ├── processed/            # 预处理后的数据（mask cache）
│   └── splits/              # 训练/验证/测试划分
│
├── models/
│   ├── __init__.py
│   ├── mobilenetv3_unet.py  # 主模型（Backbone + UNet + Global Heads）
│   └── heads/
│       ├── __init__.py
│       ├── segmentation_head.py  # 白板分割 mask
│       ├── corners_head.py        # 角点坐标（辅助监督）
│       └── global_heads.py        # Presence + Clarity（共享 GAP）
│
├── training/
│   ├── __init__.py
│   ├── train.py
│   ├── dataset.py
│   └── losses.py
│
├── evaluation/
│   ├── __init__.py
│   ├── evaluate.py
│   ├── metrics.py
│   └── visualize.py
│
├── deployment/
│   ├── docker/
│   │   ├── Dockerfile
│   │   └── docker-compose.yml
│   ├── label_studio_backend/
│   │   ├── model.py
│   │   └── requirements.txt
│   └── onnx_export.py
│
├── dev-docs/
│   ├── 00-project-proposal.md        # 本文件
│   ├── label-studio-template.xml     # LS Custom Template
│   ├── 01-model-architecture.md      # 【待写】
│   └── 02-label-studio-setup.md      # 【待写】
│
├── scripts/
│   ├── convert_annotations.py
│   └── setup_env.py
│
├── requirements.txt
├── .gitignore
├── README.md
└── config.yaml
```

---

## 6. 技术风险评估

| 风险 | 影响 | 缓解措施 |
|------|------|----------|
| MobileNetV3 + UNet 计算量过大 | 推理延迟超过两阶段 | 使用 INT8 量化；或使用 MobileNetV3-Small |
| Segmentation mask 边缘不够锐利 | 角点从轮廓提取时误差大 | 深度监督 + 辅助 Corners Head 加速收敛 |
| 多任务损失权重难调 | 某个任务训练不充分 | 使用不确定性加权（Uncertainty Weighting） |
| Clarity 头训练样本不均衡 | 模糊样本过少 | 主动收集模糊图像 + 合成模糊（高斯/运动模糊） |
| Polygon 标注顺序不一致 | Corners Head 监督信号混乱 | 标注指南要求顺时针；训练时对顶点排序 |

---

## 7. 成功指标

- **角点定位误差**：MSE < 0.005（归一化坐标）
- **分割 IoU**：> 0.90
- **产品存在准确率**：Accuracy > 98%
- **图像清晰度准确率**：Accuracy > 95%
- **端到端推理延迟**：< 50ms（GPU）/ < 200ms（CPU）
- **模型大小**：< 20MB（ONNX INT8）

---

## 8. 附录：关键参考

- `cnn-memo/model.py`：现有 CornerNet 架构（MobileNetV2）
- `cnn-memo/train.py`：现有训练脚本（可复用数据加载逻辑）
- `cnn-memo/memo-coarse-backend/`：现有 LS ML Backend（可复用部署框架）
- MobileNetV3 论文：*Searching for MobileNetV3* (Howard et al., 2019)
- UNet 论文：*U-Net: Convolutional Networks for Biomedical Image Segmentation* (Ronneberger et al., 2015)

---

*本文档最后更新：2026-06-16*
