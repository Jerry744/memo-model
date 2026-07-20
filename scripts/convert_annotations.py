# ============================================================
# 标注格式转换脚本
# memo-model-v2
# ============================================================
# 
# 将 cnn-memo 的 Label Studio 标注格式（KeyPointLabels）
# 转换为新项目格式（包含 product_presence 字段）
#
# 使用方式：
#   python scripts/convert_annotations.py \
#       --input cnn-memo/project-1-at-*.json \
#       --output memo-model-v2/data/annotations/train.json \
#       --presence-mode default_present  # 默认所有样本都有产品
# ============================================================

import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any


def convert_keypoint_to_new_format(
    old_annotations: List[Dict],
    presence_mode: str = "default_present"
) -> List[Dict]:
    """
    将旧格式（KeyPointLabels）转换为新格式
    
    Args:
        old_annotations: 旧格式标注列表
        presence_mode: 产品存在性处理方式
            - "default_present": 默认所有样本都有产品（presence=1）
            - "auto_detect": 根据角点数量自动判断（<4 个角点 = 产品缺失）
            - "manual": 需要人工标注（暂不实现）
    
    Returns:
        new_annotations: 新格式标注列表
    """
    new_annotations = []
    
    for ann in old_annotations:
        new_ann = {
            "img": ann["img"],
            "id": ann.get("id", -1),
            "annotator": ann.get("annotator", -1),
            "annotation_id": ann.get("annotation_id", -1)
        }
        
        # --- 转换角点 ---
        # 旧格式：ann["kp-1"] = [{"x": 7.37, "y": 12.93, ...}, ...]
        # 新格式：ann["corner_points"] = [{"x": 7.37, "y": 12.93, "label": "top_left"}, ...]
        
        kp_list = ann.get("kp-1", [])
        corner_points = []
        
        # 角点顺序映射（旧格式的标注顺序不一定可靠，需要按位置排序）
        # TODO: 实现角点排序（按 x+y 的值排序：top_left < top_right < bottom_left < bottom_right）
        
        for kp in kp_list:
            corner_points.append({
                "x": kp["x"],
                "y": kp["y"],
                "width": kp.get("width", 0.4),
                "original_width": kp.get("original_width", 3024),
                "original_height": kp.get("original_height", 4032),
                "label": kp.get("keypointlabels", ["unknown"])[0]
            })
        
        new_ann["corner_points"] = corner_points
        
        # --- 产品存在性 ---
        if presence_mode == "default_present":
            # 默认所有样本都有产品
            new_ann["product_presence"] = "product_present"
        elif presence_mode == "auto_detect":
            # 自动检测：如果角点数量 < 4，认为产品缺失
            new_ann["product_presence"] = "product_present" if len(corner_points) >= 4 else "product_absent"
        else:
            new_ann["product_presence"] = "product_present"  # 默认值
        
        new_annotations.append(new_ann)
    
    return new_annotations


def merge_multiple_label_studio_exports(export_files: List[str]) -> List[Dict]:
    """
    合并多个 Label Studio 导出文件
    
    Label Studio 每次导出是一个 JSON 文件，可能有多份（不同时间导出）
    """
    all_annotations = []
    for file_path in export_files:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            all_annotations.extend(data)
            print(f"[convert] Loaded {len(data)} samples from {file_path}")
    
    print(f"[convert] Total: {len(all_annotations)} samples")
    return all_annotations


def main():
    parser = argparse.ArgumentParser(description="Convert cnn-memo annotations to memo-model-v2 format")
    parser.add_argument("--input", type=str, nargs="+", required=True, 
                        help="Input JSON file(s) from Label Studio (cnn-memo project)")
    parser.add_argument("--output", type=str, required=True,
                        help="Output JSON file path")
    parser.add_argument("--presence-mode", type=str, default="default_present",
                        choices=["default_present", "auto_detect"],
                        help="How to determine product presence")
    args = parser.parse_args()
    
    # 加载输入文件
    annotations = merge_multiple_label_studio_exports(args.input)
    
    # 转换格式
    new_annotations = convert_keypoint_to_new_format(
        annotations, 
        presence_mode=args.presence_mode
    )
    
    # 保存
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(new_annotations, f, indent=2, ensure_ascii=False)
    
    print(f"\n[convert] Converted {len(new_annotations)} samples")
    print(f"[convert] Saved to: {output_path}")


if __name__ == "__main__":
    main()
