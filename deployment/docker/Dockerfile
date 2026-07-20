# syntax=docker/dockerfile:1
# ============================================================
# Dockerfile for memo-model-v2 Label Studio ML Backend
# PyTorch GPU (CUDA) + CornerNet (MobileNetV2)
#
# Build from label_studio_backend dir:
#   docker build -t memo-v2-backend .
# ============================================================

ARG PYTHON_VERSION=3.12

FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime AS python-base
ARG TEST_ENV

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=${PORT:-9090} \
    PIP_CACHE_DIR=/.cache \
    WORKERS=1 \
    THREADS=8

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install base requirements (gunicorn + label-studio-ml)
COPY requirements-base.txt .
RUN pip install --no-cache-dir -r requirements-base.txt

# Install custom requirements (torch already in base image, so just torchvision + Pillow)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install test requirements if needed
COPY requirements-test.txt .
RUN if [ "$TEST_ENV" = "true" ]; then pip install --no-cache-dir -r requirements-test.txt; fi

# Copy backend code
COPY . .

# Model checkpoint will be mounted via volume (see docker-compose.yml)
# CORNER_CHECKPOINT=/app/models/checkpoint.pth

EXPOSE 9090

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:9090/ || exit 1

CMD ["gunicorn", "--preload", "--bind", ":9090", "--workers", "1", "--threads", "8", "--timeout", "0", "_wsgi:app"]
