# memo-model-v2 项目记忆

## 项目概述
白板产品角点检测 v2，当前 ML Backend 使用 cnn-memo 的 CornerNet (MobileNetV2)

## 当前 ML Backend 模型
- 模型: CornerNet (MobileNetV2 backbone), 输出 [x1,y1,x2,y2,x3,y3,x4,y4] 归一化 0-1
- 检查点: deployment/models/checkpoint.pth (来自 cnn-memo checkpoint_260227_013344.pth)
- 灰度增强预处理: convert("L").convert("RGB") + Contrast(1.3)
- IMG_SIZE = 256

## 长期目标模型 (未训练完成)
- MobileNetV3-Large + UNet: heatmap(4通道) + presence(1) + offset(8)

## Label Studio 配置
- 安装方式: conda `cnn-dev` 环境 (`C:\Users\Jerry\miniconda3\envs\cnn-dev\Scripts\label-studio.exe`)
- 数据目录: `C:\Users\Jerry\AppData\Local\label-studio\label-studio\`
- .env 文件: 数据目录下的 `.env`（含 SECRET_KEY + local files 环境变量）
- 标注类型: PolygonLabels(name="whiteboard") + Choices(name="clarity")
- Choices: ready-to-capture, blurry-image, no-memo-in-sight, partial-memo
- polygon 输出格式: 5点闭合 (↖↗↘↙↖ 顺时针)，points 为百分比 0-100
- clarity 判定: 角点分散度 avg_dist 阈值 (PRESENCE_THRESHOLD=0.3, CLARITY_THRESHOLD=0.5)
- Local Files: `LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true`, root=`C:/Users/Jerry/Documents/Development/memo-model-v2/data`

## 部署
- Docker: pytorch/pytorch:2.4.1-cuda12.4 + CornerNet
- docker-compose context: deployment/label_studio_backend/
- 模型挂载: deployment/models/ → /app/models/
- ML Backend SDK: label-studio-ml (git+github), LabelStudioMLBase 基类
- 启动: gunicorn _wsgi:app
- 环境变量: CORNER_CHECKPOINT, USE_GRAYSCALE_ENHANCEMENT, PRESENCE_THRESHOLD, CLARITY_THRESHOLD
