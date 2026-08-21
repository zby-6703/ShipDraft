"""
ShipDETR 可视化和区域截取工具

功能：
- 可视化检测结果
- 截取检测区域
- 保存截图到文件
"""

import os
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from detectron2.structures import Instances


# 类别颜色定义 (与 register_datasets.py 保持一致)
CATEGORY_COLORS = {
    0: (255, 0, 0),    # waterlineArea: 红色 (BGR)
    1: (0, 255, 0),    # name: 绿色
}

CATEGORY_NAMES = {
    0: "waterlineArea", # 吃水刻度区域
    1: "name",          # 船名区域
}


def visualize_predictions(
    image: np.ndarray,
    instances: Instances,
    score_thresh: float = 0.3,
    line_thickness: int = 2,
    font_scale: float = 0.6,
) -> np.ndarray:
    """
    可视化检测结果
    
    Args:
        image: BGR 格式图像
        instances: 检测结果 Instances
        score_thresh: 置信度阈值
        line_thickness: 边界框线宽
        font_scale: 字体大小
    
    Returns:
        可视化后的图像
    """
    vis_image = image.copy()
    
    if len(instances) == 0:
        return vis_image
    
    boxes = instances.pred_boxes.tensor.cpu().numpy()
    scores = instances.scores.cpu().numpy()
    classes = instances.pred_classes.cpu().numpy()
    
    for box, score, cls in zip(boxes, scores, classes):
        if score < score_thresh:
            continue
        
        x1, y1, x2, y2 = box.astype(int)
        color = CATEGORY_COLORS.get(cls, (255, 255, 255))
        label = f"{CATEGORY_NAMES.get(cls, str(cls))}: {score:.2f}"
        
        # 绘制边界框
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, line_thickness)
        
        # 绘制标签背景
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )
        cv2.rectangle(
            vis_image, 
            (x1, y1 - text_h - baseline - 5), 
            (x1 + text_w, y1), 
            color, 
            -1
        )
        
        # 绘制标签文字
        cv2.putText(
            vis_image, 
            label, 
            (x1, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 
            font_scale, 
            (255, 255, 255), 
            1
        )
    
    return vis_image


def crop_detected_regions(
    image: np.ndarray,
    instances: Instances,
    score_thresh: float = 0.3,
    padding: int = 0,
) -> Dict[str, List[Tuple[np.ndarray, float, Tuple[int, int, int, int]]]]:
    """
    截取检测到的区域
    
    Args:
        image: BGR 格式图像
        instances: 检测结果 Instances
        score_thresh: 置信度阈值
        padding: 截取区域的额外边距
    
    Returns:
        按类别分组的截图字典:
        {
            "name": [(crop_image, score, (x1, y1, x2, y2)), ...],
            "waterlineArea": [(crop_image, score, (x1, y1, x2, y2)), ...],
        }
    """
    results = {
        "name": [],
        "waterlineArea": [],
    }
    
    if len(instances) == 0:
        return results
    
    h, w = image.shape[:2]
    boxes = instances.pred_boxes.tensor.cpu().numpy()
    scores = instances.scores.cpu().numpy()
    classes = instances.pred_classes.cpu().numpy()
    
    for box, score, cls in zip(boxes, scores, classes):
        if score < score_thresh:
            continue
        
        x1, y1, x2, y2 = box.astype(int)
        
        # 添加 padding
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)
        
        # 截取区域
        crop = image[y1:y2, x1:x2].copy()
        
        # 按类别存储
        category_name = CATEGORY_NAMES.get(cls, f"class_{cls}")
        if category_name in results:
            results[category_name].append((crop, score, (x1, y1, x2, y2)))
    
    return results


def save_crops(
    crops_dict: Dict[str, List[Tuple[np.ndarray, float, Tuple[int, int, int, int]]]],
    output_dir: str,
    image_name: str,
) -> Dict[str, List[str]]:
    """
    保存截图到文件
    
    Args:
        crops_dict: crop_detected_regions 的返回结果
        output_dir: 输出目录
        image_name: 原图文件名 (不含扩展名)
    
    Returns:
        保存的文件路径字典
    """
    saved_paths = {
        "name": [],
        "waterlineArea": [],
    }
    
    for category, crops in crops_dict.items():
        category_dir = os.path.join(output_dir, category)
        os.makedirs(category_dir, exist_ok=True)
        
        for idx, (crop, score, bbox) in enumerate(crops):
            filename = f"{image_name}_{category}_{idx}_{score:.2f}.jpg"
            filepath = os.path.join(category_dir, filename)
            cv2.imwrite(filepath, crop)
            saved_paths[category].append(filepath)
    
    return saved_paths


def restore_original_coordinates(
    boxes: np.ndarray,
    orig_size: Tuple[int, int],
    input_size: Tuple[int, int],
) -> np.ndarray:
    """
    将检测框坐标从输入尺寸还原到原始图像尺寸
    
    Args:
        boxes: [N, 4] 检测框坐标 (x1, y1, x2, y2) 在输入尺寸下
        orig_size: 原始图像尺寸 (orig_w, orig_h)
        input_size: 输入图像尺寸 (input_w, input_h)
    
    Returns:
        还原后的坐标
    """
    orig_w, orig_h = orig_size
    input_w, input_h = input_size
    
    # 计算缩放比例
    scale = min(input_w / orig_w, input_h / orig_h)
    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)
    
    # 计算 padding
    pad_left = (input_w - new_w) // 2
    pad_top = (input_h - new_h) // 2
    
    # 还原坐标
    boxes = boxes.copy()
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_left) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_top) / scale
    
    # 裁剪到原图范围
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, orig_w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, orig_h)
    
    return boxes
