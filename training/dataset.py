# ============================================================
# 数据集类
# memo-model-v2
# ============================================================

import os
import json
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np


# ============================================================
# 数据集类
# ============================================================
class CornerDataset(Dataset):
    """
    角点检测数据集
    
    支持两种标注格式：
    1. Label Studio KeyPointLabels 格式（旧，从 cnn-memo 迁移）
    2. 新格式（包含 product_presence 字段）
    
    输出：
    - image: [3, H, W] 归一化图像
    - corners: [8] 归一化角点坐标 (4×x,y)
    - presence: [1] 产品是否存在（0/1）
    - heatmap: [4, H/4, W/4] Gaussian heatmap（可选，预生成或实时生成）
    """
    def __init__(
        self,
        images_dir: str,
        annotations_path: str,
        img_size: int = 256,
        heatmap_size: int = 64,
        sigma: float = 5.0,
        augment: bool = False
    ):
        super().__init__()
        self.images_dir = images_dir
        self.img_size = img_size
        self.heatmap_size = heatmap_size
        self.sigma = sigma
        self.augment = augment
        
        # 加载标注
        with open(annotations_path, "r", encoding="utf-8") as f:
            self.annotations = json.load(f)
        
        print(f"[CornerDataset] Loaded {len(self.annotations)} samples from {annotations_path}")
    
    def __len__(self) -> int:
        return len(self.annotations)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ann = self.annotations[idx]
        
        # --- 加载图像 ---
        img_path = os.path.join(self.images_dir, os.path.basename(ann["img"]))
        image = Image.open(img_path).convert("RGB")
        original_width, original_height = image.size
        
        # 缩放
        image = image.resize((self.img_size, self.img_size), Image.BILINEAR)
        img_np = np.array(image).astype(np.float32) / 255.0
        img_np = img_np.transpose(2, 0, 1)  # (H, W, C) -> (C, H, W)
        img_tensor = torch.from_numpy(img_np)
        
        # --- 解析标注 ---
        # corners: [8] 归一化坐标
        corners = self._parse_corners(ann, original_width, original_height)
        
        # presence: 产品是否存在
        presence = self._parse_presence(ann)
        
        # --- 生成 heatmap（可选）---
        # heatmap = self._generate_heatmap(corners)
        
        return {
            "image": img_tensor,
            "corners": torch.tensor(corners, dtype=torch.float32),
            "presence": torch.tensor([presence], dtype=torch.float32),
            "image_path": img_path
        }
    
    def _parse_corners(self, ann: Dict, original_width: int, original_height: int) -> List[float]:
        """解析角点坐标，转换为归一化 [0, 1] 格式"""
        corners = [0.0] * 8
        
        # TODO: 根据标注格式解析
        # 旧格式（cnn-memo）：ann["kp-1"] 列表，每个元素有 "x"（百分比）和 "y"（百分比）
        # 新格式：ann["corner_points"] 类似
        
        if "kp-1" in ann:
            for i, kp in enumerate(ann["kp-1"]):
                if i >= 4:
                    break
                x_norm = kp["x"] / 100.0  # 百分比 -> [0, 1]
                y_norm = kp["y"] / 100.0
                corners[i*2] = x_norm
                corners[i*2+1] = y_norm
        
        return corners
    
    def _parse_presence(self, ann: Dict) -> int:
        """解析产品存在性标签"""
        # TODO: 从新标注格式解析
        # 如果标注中没有 presence 字段，默认返回 1（假设所有训练图像都有产品）
        if "product_presence" in ann:
            return 1 if ann["product_presence"] == "product_present" else 0
        return 1  # 默认值
    
    def _generate_heatmap(self, corners: List[float]) -> torch.Tensor:
        """生成 Gaussian heatmap（实时生成，较慢；建议预生成并缓存）"""
        # TODO: 实现 Gaussian heatmap 生成
        # 参考: models/heads/heatmap_head.py 中的 generate_gaussian_heatmap 函数
        heatmap = torch.zeros(4, self.heatmap_size, self.heatmap_size)
        return heatmap


# ============================================================
# 数据增强
# ============================================================
class CornerAugmentation:
    """角点检测专用的数据增强"""
    @staticmethod
    def apply(image: torch.Tensor, corners: torch.Tensor, 
             flip_h: bool = False, flip_v: bool = False, 
             rotation: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        应用增强
        
        Args:
            image: [3, H, W]
            corners: [8] (x1,y1, x2,y2, x3,y3, x4,y4)
            flip_h: 水平翻转
            flip_v: 垂直翻转
            rotation: 旋转角度（度）
        
        Returns:
            增强后的 image 和 corners
        """
        # TODO: 实现数据增强
        # 注意：翻转和旋转时，角点顺序需要相应调整
        return image, corners


# ============================================================
# 数据集划分工具
# ============================================================
def split_dataset(annotations_path: str, output_dir: str, 
                  train_ratio: float = 0.8, val_ratio: float = 0.1, 
                  test_ratio: float = 0.1, seed: int = 42):
    """
    划分训练/验证/测试集，并保存为 JSON 文件
    
    Args:
        annotations_path: 完整标注文件路径
        output_dir: 划分结果保存目录
        train_ratio, val_ratio, test_ratio: 划分比例
        seed: 随机种子
    """
    import random
    random.seed(seed)
    
    with open(annotations_path, "r", encoding="utf-8") as f:
        annotations = json.load(f)
    
    # 打乱
    random.shuffle(annotations)
    
    n = len(annotations)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    
    train_set = annotations[:n_train]
    val_set = annotations[n_train:n_train+n_val]
    test_set = annotations[n_train+n_val:]
    
    # 保存
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "train.json"), "w") as f:
        json.dump(train_set, f, indent=2, ensure_ascii=False)
    with open(os.path.join(output_dir, "val.json"), "w") as f:
        json.dump(val_set, f, indent=2, ensure_ascii=False)
    with open(os.path.join(output_dir, "test.json"), "w") as f:
        json.dump(test_set, f, indent=2, ensure_ascii=False)
    
    print(f"[split_dataset] Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")


# ============================================================
# 测试
# ============================================================
if __name__ == "__main__":
    # TODO: 用实际的标注文件路径测试
    # dataset = CornerDataset("data/raw", "data/annotations/train.json")
    # dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    # for batch in dataloader:
    #     print(batch["image"].shape, batch["corners"].shape)
    #     break
    print("[dataset.py] Dataset class defined. TODO: test with actual data.")
