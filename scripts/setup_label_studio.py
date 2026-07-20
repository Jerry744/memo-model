#!/usr/bin/env python3
"""
setup_label_studio_v2.py
为 memo-model-v2 在 Label Studio 中创建新项目，
并上传 training-set-1 的所有图片。
"""

import os
import sys
import requests
import time
import base64
from pathlib import Path

# ============================================================
# 配置
# ============================================================
LS_URL = "http://localhost:8080"
API_TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ0b2tlbl90eXBlIjoicmVmcmVzaCIsImV4cCI6ODA4ODg0ODE5NCwiaWF0IjoxNzgxNjQ4MTk0LCJqdGkiOiIwMDE1YWM0ZmJkOGU0MjY3YmE4MGM1YzFmYTMwZTc5ZSIsInVzZXJfaWQiOiIxIn0.a54r9dM6BvgJwpr_mizPpt14XgQhT-_Iy9e5LTC4hXo"

PROJECT_TITLE = "memo-v2 · 白板角点检测 v2"
PROJECT_DESCRIPTION = "MobileNetV3+UNet 单模型方案，多输出头（角点+产品存在性）"

# 新的标注配置（加入产品存在性 Choices）
LABEL_CONFIG = """<View>
  <Choices name="product_presence" toName="image">
    <Choice value="产品在图内"/>
    <Choice value="产品不在图内"/>
  </Choices>

  <KeyPointLabels name="corners" toName="image">
    <Label value="↖︎" background="#0061ff"/>
    <Label value="↗︎" background="#D4380D"/>
    <Label value="↘︎" background="#669c35"/>
    <Label value="↙︎" background="#d29d00"/>
  </KeyPointLabels>

  <Image name="image" value="$image"/>
</View>"""

# 训练图像目录
IMAGES_DIR = Path("C:/Users/Jerry/Documents/Development/memo-model-v2/data/raw")

# ============================================================
# 工具函数
# ============================================================
def get_headers():
    return {
        "Authorization": f"Token {API_TOKEN}",
        "Content-Type": "application/json"
    }


def get_user():
    """获取当前用户信息，验证 token"""
    url = f"{LS_URL}/api/user/"
    r = requests.get(url, headers=get_headers())
    r.raise_for_status()
    return r.json()


def list_projects():
    """列出所有项目"""
    url = f"{LS_URL}/api/projects/"
    r = requests.get(url, headers=get_headers())
    r.raise_for_status()
    return r.json()


def create_project(title, description, label_config):
    """创建新项目"""
    url = f"{LS_URL}/api/projects/"
    payload = {
        "title": title,
        "description": description,
        "label_config": label_config,
    }
    r = requests.post(url, headers=get_headers(), json=payload)
    if r.status_code == 400:
        # 可能是项目已存在
        print(f"  [WARN] 400 response: {r.text}")
        # 尝试查找同名项目
        projects = list_projects()
        for p in projects["results"]:
            if p["title"] == title:
                print(f"  [INFO] 项目已存在，ID={p['id']}")
                return p
        r.raise_for_status()
    r.raise_for_status()
    return r.json()


def upload_images(project_id, images_dir, batch_size=50):
    """
    上传图片到 Label Studio 项目。
    
    Label Studio 上传文件需要通过 /api/projects/<id>/import 端点，
    但更可靠的方式是用 /api/tasks/ 通过本地文件路径创建 task，
    或者通过 Web UI 上传。这里用 /api/import/ 上传文件数据。
    """
    image_files = sorted(images_dir.glob("*.*"))
    image_files = [f for f in image_files if f.suffix.lower() in 
                   {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}]
    
    print(f"  [INFO] 找到 {len(image_files)} 张图片")
    
    # Label Studio 支持通过 /api/projects/<id>/import 上传
    # 但由于是本地文件，更简单的方式是通过创建 task 并指定本地路径
    # （Label Studio 会直接从本地文件系统读取）
    #
    # 实际上，对于本地部署的 LS，最可靠的方式是：
    # 1. 把图片放到 LS 的 media 目录
    # 2. 或者通过 UI 上传
    #
    # 这里我们用 API 创建 task（指定本地文件路径，适用于 LS 能访问到这些文件的情况）
    
    tasks = []
    for img_path in image_files:
        # 使用 file:// 协议或相对路径
        # 在 Label Studio 中，如果图片在 LS 能访问的路径下，
        # 可以直接用路径作为 task 的 data.image
        tasks.append({
            "data": {
                "image": str(img_path.resolve())
            }
        })
    
    # 批量创建 task
    url = f"{LS_URL}/api/projects/{project_id}/import"
    created = 0
    failed = 0
    
    for i in range(0, len(tasks), batch_size):
        batch = tasks[i:i + batch_size]
        r = requests.post(url, headers={
            "Authorization": f"Token {API_TOKEN}",
            "Content-Type": "application/json"
        }, json=batch)
        if r.status_code in (200, 201):
            result = r.json()
            created += result.get("created", 0) if isinstance(result, dict) else len(batch)
            print(f"  [INFO] 已上传 {i + len(batch)}/{len(tasks)}")
        else:
            print(f"  [ERROR] 批次 {i} 失败: {r.status_code} {r.text[:200]}")
            failed += len(batch)
        
        time.sleep(0.1)  # 避免请求过快
    
    print(f"  [DONE] 创建 {created} 个 task，失败 {failed} 个")
    return created


# ============================================================
# 主流程
# ============================================================
def main():
    print("=" * 60)
    print("memo-model-v2 · Label Studio 新项目设置")
    print("=" * 60)
    
    # 1. 验证 token
    print("\n[1/4] 验证 API Token...")
    try:
        user = get_user()
        print(f"  [OK] 用户: {user.get('username', user.get('email', 'unknown'))}")
    except Exception as e:
        print(f"  [ERROR] Token 验证失败: {e}")
        sys.exit(1)
    
    # 2. 检查是否已存在同名项目
    print("\n[2/4] 检查现有项目...")
    projects = list_projects()
    existing = [p for p in projects["results"] if p["title"] == PROJECT_TITLE]
    if existing:
        pid = existing[0]["id"]
        print(f"  [INFO] 项目已存在: ID={pid}")
        print(f"  [INFO] 访问: {LS_URL}/projects/{pid}")
        # 仍然继续上传图片（如果 task 数量为 0）
        if existing[0].get("task_number", 0) == 0:
            print("  [INFO] 项目为空，开始上传图片...")
            upload_images(pid, IMAGES_DIR)
        else:
            print(f"  [INFO] 项目已有 {existing[0]['task_number']} 个 task，跳过上传")
        return
    
    # 3. 创建新项目
    print("\n[3/4] 创建新项目...")
    try:
        project = create_project(PROJECT_TITLE, PROJECT_DESCRIPTION, LABEL_CONFIG)
        pid = project["id"]
        print(f"  [OK] 项目已创建: ID={pid}")
        print(f"  [INFO] 访问: {LS_URL}/projects/{pid}")
    except Exception as e:
        print(f"  [ERROR] 创建项目失败: {e}")
        sys.exit(1)
    
    # 4. 上传图片
    print("\n[4/4] 上传训练图片...")
    if not IMAGES_DIR.exists():
        print(f"  [WARN] 图片目录不存在: {IMAGES_DIR}")
        print("  [INFO] 请手动将图片上传到 Label Studio")
    else:
        upload_images(pid, IMAGES_DIR)
    
    print("\n" + "=" * 60)
    print("✅ 设置完成！")
    print(f"   项目 URL: {LS_URL}/projects/{pid}")
    print(f"   请在浏览器中打开上述链接，开始标注。")
    print("=" * 60)


if __name__ == "__main__":
    main()
