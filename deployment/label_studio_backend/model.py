"""
Label Studio ML Backend for Memo Model v2 — Corner Detection + Clarity Classification.

Based on cnn-memo CornerNet (MobileNetV2), outputs:
  1. PolygonLabels: 5-point closed polygon (↖↗↘↙↖ clockwise) for whiteboard region
  2. Choices: clarity classification (ready-to-capture / blurry-image / no-memo-in-sight / partial-memo)

Labeling config:
  <Choices name="clarity" toName="image" required="true" choice="single-radio" showInline="true">
    <Choice value="ready-to-capture" alias="清晰，可按快门"/>
    <Choice value="blurry-image" alias="模糊，不可按快门"/>
    <Choice value="no-memo-in-sight" alias="产品不在图片内，不可按快门"/>
    <Choice value="partial-memo" alias="产品不完整，不可按快门"/>
  </Choices>
  <Image name="image" value="$image" zoom="true" rotateControl="true"/>
  <PolygonLabels name="whiteboard" toName="image" strokeWidth="3" pointSize="small" opacity="0.7" fillOpacity="0.2">
    <Label value="whiteboard" background="pink"/>
  </PolygonLabels>

Reference: https://labelstud.io/guide/ml_create
"""

import logging
import os
import sys
import tempfile
import uuid
from typing import List, Dict, Optional, Any

import torch

logger = logging.getLogger(__name__)
from PIL import Image, ImageEnhance, ImageOps
from torchvision import transforms

from label_studio_ml.model import LabelStudioMLBase
from label_studio_ml.response import ModelResponse

from corner_net import CornerNet


# ============================================================
# 配置
# ============================================================
IMAGE_KEYS = ("image", "img", "ocr")  # 常见 Label Studio 图像数据键
IMG_SIZE = 256

# 默认参数 (可通过环境变量覆盖)
DEFAULT_PRESENCE_THRESHOLD = float(os.getenv("PRESENCE_THRESHOLD", "0.3"))
DEFAULT_CLARITY_THRESHOLD = float(os.getenv("CLARITY_THRESHOLD", "0.5"))
DEFAULT_USE_GRAYSCALE_ENHANCEMENT = os.getenv("USE_GRAYSCALE_ENHANCEMENT", "true").lower() == "true"


# ============================================================
# 工具函数
# ============================================================
def _get_image_url(task: Dict) -> Optional[str]:
    """从 task data 中提取图像 URL/path"""
    data = task.get("data", {}) or task
    for key in IMAGE_KEYS:
        if key in data and data[key]:
            return data[key]
    return None


def _resolve_image_path(
    image_url: str,
    task_id: Any,
    get_local_path_fn,
) -> Optional[str]:
    """
    解析图像 URL/path 到本地文件路径
    1. get_local_path (label_studio_tools)
    2. 直接路径 (共享卷)
    3. HTTP 拉取 (LABEL_STUDIO_URL + API_KEY)
    """
    ls_url = os.environ.get("LABEL_STUDIO_URL", "").rstrip("/")
    api_key = os.environ.get("LABEL_STUDIO_API_KEY", "")

    # 1. Try get_local_path
    try:
        local_path = get_local_path_fn(image_url, task_id=task_id)
        if local_path and os.path.exists(local_path):
            return local_path
    except Exception as e:
        logger.debug(f"get_local_path failed: {e}")

    # 2. Local path exists?
    if image_url and not image_url.startswith(("http://", "https://")):
        if os.path.isabs(image_url) and os.path.exists(image_url):
            return image_url

        # Handle /data/local-files/?d=xxx format (Label Studio local file storage)
        # e.g. /data/local-files/?d=raw%5C1fd741c8-capture_1771965870549.jpg
        if "/local-files/" in image_url:
            import urllib.parse
            parsed = urllib.parse.urlparse(image_url)
            params = urllib.parse.parse_qs(parsed.query)
            rel_path = params.get("d", [None])[0]
            if rel_path:
                # URL-decode and extract filename (rel_path may be like "raw\xxx.jpg")
                rel_path = urllib.parse.unquote(rel_path)
                filename = os.path.basename(rel_path.replace("\\", "/"))
                candidate = os.path.join("/data/ls-media", filename)
                if os.path.exists(candidate):
                    return candidate
                # Also try with the relative path as-is
                candidate = os.path.join("/data/ls-media", rel_path.replace("\\", "/"))
                if os.path.exists(candidate):
                    return candidate

        # Try /data/ls-media mount (Label Studio upload directory)
        # LS sends URLs like /data/upload/1/xxx.jpg → map to /data/ls-media/1/xxx.jpg
        if image_url.startswith("/data/upload/"):
            relative = image_url[len("/data/upload/"):]
            candidate = os.path.join("/data/ls-media", relative)
            if os.path.exists(candidate):
                return candidate
        # Also try just the filename in /data/ls-media (for direct file references)
        filename = os.path.basename(image_url)
        candidate = os.path.join("/data/ls-media", filename)
        if os.path.exists(candidate):
            return candidate
        for base in ("/data", "/data/ls-media", "/app/data", os.path.dirname(__file__)):
            candidate = os.path.join(base, image_url.lstrip("/"))
            if os.path.exists(candidate):
                return candidate

    # 3. Fetch via HTTP
    full_url = image_url
    if image_url and image_url.startswith("/") and ls_url:
        full_url = ls_url + image_url
    if not full_url or not full_url.startswith(("http://", "https://")):
        return None
    try:
        import urllib.request
        req = urllib.request.Request(full_url)
        if api_key:
            req.add_header("Authorization", f"Token {api_key}")
        with urllib.request.urlopen(req, timeout=30) as resp:
            ext = os.path.splitext(image_url.split("?")[0])[1] or ".jpg"
            fd, path = tempfile.mkstemp(suffix=ext)
            os.close(fd)
            with open(path, "wb") as f:
                f.write(resp.read())
            return path
    except Exception as e:
        logger.warning(f"Failed to fetch {full_url[:80]}...: {e}")
        return None


def _preprocess_image(image: Image.Image, use_grayscale_enhancement: bool = True):
    """
    预处理图像：灰度增强 + letterbox(等比缩放+黑填充) + tensor

    letterbox 与训练数据构建 (scripts/build_letterbox_dataset.py) 的 canonical
    几何完全一致: 等比缩放进 IMG_SIZE² 画布居中, 黑色填充。

    Returns: ((1, 3, IMG_SIZE, IMG_SIZE) tensor, letterbox_meta)
             letterbox_meta = (pad_x, pad_y, content_w, content_h) 像素@IMG_SIZE
    """
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    if use_grayscale_enhancement:
        image = image.convert("L").convert("RGB")
        image = ImageEnhance.Contrast(image).enhance(1.3)

    w, h = image.size
    scale = min(IMG_SIZE / w, IMG_SIZE / h)
    content_w = max(1, round(w * scale))
    content_h = max(1, round(h * scale))
    content = image.resize((content_w, content_h), Image.BILINEAR)

    canvas = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (0, 0, 0))
    pad_x = (IMG_SIZE - content_w) // 2
    pad_y = (IMG_SIZE - content_h) // 2
    canvas.paste(content, (pad_x, pad_y))

    tensor = transforms.ToTensor()(canvas).unsqueeze(0)
    return tensor, (pad_x, pad_y, content_w, content_h)


def _unletterbox_corners(corners, letterbox_meta):
    """
    将 letterbox 画布上的归一化角点 [0,1] 逆变换回原图归一化坐标 [0,1]。
    """
    pad_x, pad_y, content_w, content_h = letterbox_meta
    out = []
    for i in range(4):
        x = (corners[i * 2] * IMG_SIZE - pad_x) / content_w
        y = (corners[i * 2 + 1] * IMG_SIZE - pad_y) / content_h
        out.append(min(max(x, 0.0), 1.0))
        out.append(min(max(y, 0.0), 1.0))
    return out


def _reorder_corners_physical(corners):
    """
    将 4 角点按物理位置重排为 [TL, TR, BL, BR] (顶边左/右, 底边左/右)。

    模型输出顺序 (↖↗↙↘) 在倾斜/新视角下可能在同一水平对内左右互换,
    导致多边形回写成蝴蝶结。此函数只修正顺序, 不改变任何点位。
    算法: 绕质心循环排序 → 取中点 y 最小的边为顶边 → 按 x 分左右。
    """
    import math
    pts = [(corners[i * 2], corners[i * 2 + 1]) for i in range(4)]
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    cyc = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))

    best_e, best_y = 0, float("inf")
    for e in range(4):
        my = (cyc[e][1] + cyc[(e + 1) % 4][1]) / 2.0
        if my < best_y:
            best_y, best_e = my, e

    a, b = cyc[best_e], cyc[(best_e + 1) % 4]
    top_left, top_right = (a, b) if a[0] <= b[0] else (b, a)
    a, b = cyc[(best_e + 2) % 4], cyc[(best_e + 3) % 4]
    bot_left, bot_right = (a, b) if a[0] <= b[0] else (b, a)

    out = []
    for p in (top_left, top_right, bot_left, bot_right):
        out.extend(p)
    return out


def _classify_clarity(corners: List[float], presence_threshold: float, clarity_threshold: float) -> str:
    """
    根据角点输出判定 clarity 分类

    逻辑:
      - 4个角点都过于集中在边缘/中心 → 产品不在图片内
      - 角点分散度低（距离方差小）→ 模糊/不可识别
      - 角点分散度正常 → ready-to-capture
      - 边界情况 → partial-memo

    Args:
        corners: [x1,y1,x2,y2,x3,y3,x4,y4] 归一化 0-1
    """
    # 计算角点分散度 (平均对角线长度)
    pts = [(corners[i*2], corners[i*2+1]) for i in range(4)]
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0

    # 角点到中心距离的平均值
    avg_dist = sum(((p[0]-cx)**2 + (p[1]-cy)**2)**0.5 for p in pts) / 4.0

    # 检查角点是否聚集在边缘 (所有角点都非常靠近边界)
    edge_count = sum(
        1 for x, y in pts
        if x < 0.05 or x > 0.95 or y < 0.05 or y > 0.95
    )

    # 检查角点是否过于集中 (分散度极低)
    if avg_dist < presence_threshold:
        # 角点挤在一起 — 可能产品不在图片内或者检测失败
        return "no-memo-in-sight"

    if edge_count >= 3:
        # 大部分角点在边缘 — 产品可能不完整
        return "partial-memo"

    if avg_dist < clarity_threshold:
        # 分散度不够 — 可能模糊
        return "blurry-image"

    # 正常情况
    return "ready-to-capture"


def _corners_to_polygon_result(
    corners: List[float],
    original_width: int,
    original_height: int,
    from_name: str,
    to_name: str,
) -> Dict:
    """
    将模型输出 [x1,y1,x2,y2,x3,y3,x4,y4] (归一化 0-1)
    转换为 Label Studio PolygonLabels 格式: 4点 (↖↗↘↙)
    Label Studio 会自动处理闭合
    """
    # 4个角点 → 百分比
    points_percent = []
    for i in range(4):
        x_pct = float(corners[i * 2]) * 100.0
        y_pct = float(corners[i * 2 + 1]) * 100.0
        points_percent.append([x_pct, y_pct])

    return {
        "id": str(uuid.uuid4())[:8],
        "type": "polygonlabels",
        "from_name": from_name,
        "to_name": to_name,
        "original_width": original_width,
        "original_height": original_height,
        "image_rotation": 0,
        "value": {
            "points": points_percent,
            "polygonlabels": ["whiteboard"],
            "closed": True,
            "rotation": 0,
        },
    }


def _corners_to_choices_result(
    corners: List[float],
    from_name: str,
    to_name: str,
    presence_threshold: float = DEFAULT_PRESENCE_THRESHOLD,
    clarity_threshold: float = DEFAULT_CLARITY_THRESHOLD,
) -> Dict:
    """将角点输出转换为 Choices 格式 (clarity 分类)"""
    clarity_choice = _classify_clarity(corners, presence_threshold, clarity_threshold)

    return {
        "id": str(uuid.uuid4())[:8],
        "type": "choices",
        "from_name": from_name,
        "to_name": to_name,
        "value": {
            "choices": [clarity_choice]
        }
    }


# ============================================================
# 主模型类
# ============================================================
class MemoModelV2Backend(LabelStudioMLBase):
    """
    ML Backend for Memo Model v2.
    基于 CornerNet (MobileNetV2) 预测4角点，
    输出 PolygonLabels(5点闭合) + Choices(clarity分类)
    """

    def setup(self):
        """加载模型和配置参数"""
        self.set("model_version", "memo-model-v2-1.0.0")

        # 模型路径
        default_path = os.path.join(os.path.dirname(__file__), "..", "models", "checkpoint.pth")
        self.checkpoint_path = os.environ.get("CORNER_CHECKPOINT", default_path)
        self.use_grayscale_enhancement = os.environ.get(
            "USE_GRAYSCALE_ENHANCEMENT", "true"
        ).lower() == "true"

        self.presence_threshold = float(os.environ.get("PRESENCE_THRESHOLD", str(DEFAULT_PRESENCE_THRESHOLD)))
        self.clarity_threshold = float(os.environ.get("CLARITY_THRESHOLD", str(DEFAULT_CLARITY_THRESHOLD)))

        self._model = None
        self._device = None

    def _load_model(self) -> tuple:
        """懒加载模型"""
        if self._model is not None:
            return self._model, self._device

        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"

        model = CornerNet(num_outputs=8, pretrained=False)
        if os.path.exists(self.checkpoint_path):
            state = torch.load(self.checkpoint_path, map_location=device, weights_only=True)
            if isinstance(state, dict) and "model_state_dict" in state:
                model.load_state_dict(state["model_state_dict"], strict=False)
            else:
                model.load_state_dict(state, strict=False)
        else:
            logger.warning(f"Checkpoint not found at {self.checkpoint_path}, using untrained model.")

        model.eval()
        model.to(device)
        self._model = model
        self._device = device
        logger.info(f"[MemoModelV2] Model loaded on {device}, checkpoint={self.checkpoint_path}")
        return model, device

    def _get_tag_config(self) -> tuple:
        """
        从 parsed_label_config 提取 tag 名称
        Returns: (polygon_from_name, choices_from_name, image_to_name)
        """
        polygon_from = "whiteboard"
        choices_from = "clarity"
        to_name = "image"

        if not self.parsed_label_config:
            return polygon_from, choices_from, to_name

        for tag_name, tag_info in self.parsed_label_config.items():
            if not isinstance(tag_info, dict):
                continue
            tag_type = tag_info.get("type", "").lower()
            to_names = tag_info.get("to_name", [to_name])
            if isinstance(to_names, list) and to_names:
                to_names = to_names[0]

            if "polygonlabel" in tag_type:
                polygon_from = tag_name
                to_name = to_names
            elif "choices" in tag_type or "choice" in tag_type:
                choices_from = tag_name
                to_name = to_names

        return polygon_from, choices_from, to_name

    def predict(
        self,
        tasks: List[Dict],
        context: Optional[Dict] = None,
        **kwargs,
    ) -> ModelResponse:
        """
        推理并返回 Label Studio 预测结果

        输出:
          - PolygonLabels: 5点闭合多边形 (↖↗↘↙↖)
          - Choices: clarity 分类
        """
        polygon_from, choices_from, to_name = self._get_tag_config()
        model, device = self._load_model()
        model_version = self.get("model_version") or "0.0.1"
        predictions = []

        for task in tasks:
            image_url = _get_image_url(task)
            if not image_url:
                logger.warning(f"Task {task.get('id')}: no image URL")
                predictions.append({
                    "model_version": model_version,
                    "score": 0.0,
                    "result": [],
                })
                continue

            # 解析图像路径
            ls_host = os.environ.get("LABEL_STUDIO_URL", "").rstrip("/")
            ls_token = os.environ.get("LABEL_STUDIO_API_KEY", "")

            def get_local_path_with_auth(url, task_id=None):
                return self.get_local_path(
                    url, task_id=task_id, ls_host=ls_host or None, ls_access_token=ls_token or None
                )

            local_path = _resolve_image_path(image_url, task.get("id"), get_local_path_with_auth)
            if not local_path:
                logger.warning(f"Task {task.get('id')}: could not resolve image path")
                predictions.append({
                    "model_version": model_version,
                    "score": 0.0,
                    "result": [],
                })
                continue

            # 读取图像
            try:
                image = Image.open(local_path)
                original_width, original_height = image.size
            except Exception:
                predictions.append({
                    "model_version": model_version,
                    "score": 0.0,
                    "result": [],
                })
                continue

            # 预处理 (letterbox)
            tensor, lb_meta = _preprocess_image(image, self.use_grayscale_enhancement)
            tensor = tensor.to(device)

            # 推理
            with torch.no_grad():
                output = model(tensor)
            # 兼容新模型(dict)和旧模型(tensor)输出格式
            if isinstance(output, dict):
                corners = output["corners"][0].cpu().tolist()
                if "orientation" in output and output["orientation"].numel() > 0:
                    orientation_raw = output["orientation"][0].cpu().item()
                    orientation_label = "vertical" if orientation_raw > 0.5 else "horizontal"
                else:
                    orientation_label = None  # corner-only 模型无朝向输出
            else:
                corners = output[0].cpu().tolist()
                orientation_label = None  # 旧模型无朝向输出

            # letterbox 画布坐标 → 原图坐标 → 物理顺序重排 (TL,TR,BL,BR)
            corners = _reorder_corners_physical(
                _unletterbox_corners(corners, lb_meta))

            # --- 构建 Label Studio 结果 ---
            ls_results = []

            # 0. Orientation (新模型输出)
            if orientation_label is not None:
                ls_results.append({
                    "id": str(uuid.uuid4())[:8],
                    "type": "choices",
                    "from_name": "orientation",
                    "to_name": to_name,
                    "value": {
                        "choices": [orientation_label]
                    }
                })

            # 1. Choices: clarity 分类
            choices_result = _corners_to_choices_result(
                corners, choices_from, to_name,
                self.presence_threshold, self.clarity_threshold,
            )
            ls_results.append(choices_result)

            # 2. PolygonLabels: 白板多边形 (5点闭合)
            clarity_choice = choices_result["value"]["choices"][0]
            if clarity_choice in ("ready-to-capture", "partial-memo"):
                polygon_result = _corners_to_polygon_result(
                    corners, original_width, original_height,
                    polygon_from, to_name,
                )
                ls_results.append(polygon_result)

            predictions.append({
                "model_version": model_version,
                "score": 1.0,
                "result": ls_results,
            })

        return ModelResponse(predictions=predictions)

    def fit(self, event, data, **kwargs):
        """训练不支持 - 使用 training/train.py 代替"""
        pass
