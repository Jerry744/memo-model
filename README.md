# ============================================================
# memo-model-v2
# 白板产品角点检测 v2 — MobileNetV3 + UNet 单模型方案
# ============================================================

## 项目简介

本项目是 `cnn-memo`（phase 1）的升级版本，旨在将原有的**两阶段 CNN pipeline**
（MobileNetV2 粗检测 + Vanilla CNN 精修）升级为**单模型端到端方案**。

新模型基于 **MobileNetV3 + UNet 中间层特征融合**，并引入**多输出头**设计，
一次性完成：角点检测 + 产品存在性判断。

## 主要特性

- 🚀 **单模型推理**：消除两阶段误差累积，降低延迟
- 🎯 **多输出头**：角点 heatmap + 产品存在性 + 偏移精修
- 📦 **MobileNetV3 骨干**：更高精度，同等推理速度
- 🔗 **UNet 特征融合**：多尺度上下文信息
- 📊 **Label Studio 集成**：支持预标注（ML Backend）
- 🐳 **Docker 部署**：开箱即用的推理服务

## 项目结构

详见 [`dev-docs/00-project-proposal.md`](dev-docs/00-project-proposal.md) 中的
「文件结构总览」章节。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据

将标注图像放入 `data/raw/`，然后在 Label Studio 中创建新项目并导出标注到
`data/annotations/`。

### 3. 训练模型

```bash
python training/train.py --config config.yaml
```

### 4. 评估模型

```bash
python evaluation/evaluate.py --checkpoint models/checkpoints/best.pth
```

### 5. 导出 ONNX

```bash
python deployment/onnx_export.py --checkpoint models/checkpoints/best.pth
```

### 6. 启动 Label Studio ML Backend

```bash
cd deployment/label_studio_backend
docker-compose up -d
```

## 开发文档

所有开发记录均存放在 [`dev-docs/`](dev-docs/) 目录：

- [`00-project-proposal.md`](dev-docs/00-project-proposal.md) — 项目提案（本文件）
- `01-model-architecture.md` — 模型架构详细设计（待写）
- `02-label-studio-setup.md` — Label Studio 新项目配置指南（待写）

## 许可证

内部项目，请勿外传。

## 联系方式

- 开发者：Jerry
- 项目起源：`cnn-memo`（phase 1）
