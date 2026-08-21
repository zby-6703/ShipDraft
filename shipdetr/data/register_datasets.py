"""
数据集注册模块 - 将船舶部件检测数据集注册到 Detectron2

数据集类别：
    - 0: name (船名区域)
    - 1: waterlineArea (吃水刻度区域)

数据格式：
    - 标签文件：YOLO格式 (class_id cx cy w h) 归一化坐标
    - 图像文件：jpg/png 格式
"""

import os
import logging
import cv2
from typing import List, Dict, Any
from PIL import Image

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode

logger = logging.getLogger(__name__)

# ============================================================================
# 船舶部件检测类别定义
# ============================================================================
SHIP_COMPONENT_CATEGORIES = [
    {"id": 0, "name": "waterlineArea"},          # 域吃水刻度区域
    {"id": 1, "name": "name"}, # 船名区
]

SHIP_COMPONENT_CLASS_NAMES = [cat["name"] for cat in SHIP_COMPONENT_CATEGORIES]


def parse_yolo_label(label_path: str, img_width: int, img_height: int) -> List[Dict]:
    """
    解析 YOLO 格式的检测标签文件
    
    YOLO格式: class_id cx cy w h (归一化坐标)
    转换为: x1, y1, x2, y2 (绝对像素坐标)
    
    Args:
        label_path: 标签文件路径
        img_width: 图像宽度
        img_height: 图像高度
    
    Returns:
        annotations 列表
    """
    annotations = []
    
    if not os.path.exists(label_path):
        return annotations
    
    with open(label_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) < 5:
                continue
            
            class_id = int(parts[0])
            cx = float(parts[1])
            cy = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])
            
            # 检查类别ID是否有效
            if class_id not in [0, 1]:
                logger.warning(f"Invalid class_id {class_id} in {label_path}, skipping")
                continue
            
            # 转换为绝对像素坐标 (x1, y1, x2, y2)
            x1 = (cx - w / 2) * img_width
            y1 = (cy - h / 2) * img_height
            x2 = (cx + w / 2) * img_width
            y2 = (cy + h / 2) * img_height
            
            # 确保坐标在图像范围内
            x1 = max(0, min(x1, img_width))
            y1 = max(0, min(y1, img_height))
            x2 = max(0, min(x2, img_width))
            y2 = max(0, min(y2, img_height))
            
            # 跳过无效的边界框
            if x2 <= x1 or y2 <= y1:
                continue
            
            annotations.append({
                "bbox": [x1, y1, x2, y2],
                "bbox_mode": BoxMode.XYXY_ABS,
                "category_id": class_id,
            })
    
    return annotations


def load_ship_component_dataset(
    data_root: str,
    split: str = "train",
) -> List[Dict[str, Any]]:
    """
    加载船舶部件检测数据集
    
    Args:
        data_root: 数据集根目录
        split: 数据集划分 (train/val/test)
    
    Returns:
        Detectron2 格式的数据集字典列表
    """
    image_dir = os.path.join(data_root, "images", split)
    label_dir = os.path.join(data_root, "labels", split)
    
    if not os.path.exists(image_dir):
        raise ValueError(f"Image directory not found: {image_dir}")
    if not os.path.exists(label_dir):
        raise ValueError(f"Label directory not found: {label_dir}")
    
    dataset_dicts = []
    
    # 遍历图像目录
    image_files = sorted([f for f in os.listdir(image_dir) 
                         if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    for idx, image_file in enumerate(image_files):
        image_path = os.path.join(image_dir, image_file)
        
        # 获取对应的标签文件
        label_file = os.path.splitext(image_file)[0] + ".txt"
        label_path = os.path.join(label_dir, label_file)
        
        # 获取图像尺寸 - 使用 OpenCV 确保与 detectron2 一致
        # (PIL 可能不考虑 EXIF 旋转信息，导致宽高颠倒)
        try:
            img = cv2.imread(image_path)
            if img is None:
                logger.warning(f"Failed to read image with OpenCV: {image_path}")
                continue
            img_height, img_width = img.shape[:2]
        except Exception as e:
            logger.warning(f"Failed to open image {image_path}: {e}")
            continue
        
        # 解析标签
        annotations = parse_yolo_label(label_path, img_width, img_height)
        
        record = {
            "file_name": image_path,
            "image_id": idx,
            "height": img_height,
            "width": img_width,
            "annotations": annotations,
        }
        
        dataset_dicts.append(record)
    
    logger.info(f"Loaded {len(dataset_dicts)} images from {split} split")
    
    return dataset_dicts


def register_ship_component_dataset(
    data_root: str = None,
    dataset_prefix: str = "ship_component",
):
    """
    注册船舶部件检测数据集到 Detectron2
    
    Args:
        data_root: 数据集根目录
        dataset_prefix: 数据集名称前缀
    """
    if not data_root:
        raise ValueError("data_root must be provided explicitly.")
    for split in ["train", "val", "test"]:
        dataset_name = f"{dataset_prefix}_{split}"
        
        # 检查是否已注册
        if dataset_name in DatasetCatalog.list():
            logger.info(f"Dataset {dataset_name} already registered, skipping")
            continue
        
        # 注册数据集
        DatasetCatalog.register(
            dataset_name,
            lambda data_root=data_root, split=split: load_ship_component_dataset(data_root, split)
        )
        
        # 设置元数据
        MetadataCatalog.get(dataset_name).set(
            thing_classes=SHIP_COMPONENT_CLASS_NAMES,
            thing_colors=[(0, 255, 0), (255, 0, 0)],  # name: 绿色, waterlineArea: 红色
            evaluator_type="coco",
        )
        
        logger.info(f"Registered dataset: {dataset_name}")


def get_ship_component_metadata():
    """获取船舶部件检测数据集元数据"""
    return {
        "thing_classes": SHIP_COMPONENT_CLASS_NAMES,
        "thing_colors": [(0, 255, 0), (255, 0, 0)],
    }


if __name__ == "__main__":
    # 测试数据集注册
    logging.basicConfig(level=logging.INFO)

    import argparse
    parser = argparse.ArgumentParser(description="Register ship component dataset")
    parser.add_argument("--data-root", required=True, help="数据集根目录")
    args = parser.parse_args()

    register_ship_component_dataset(args.data_root)
    
    # 验证加载
    train_data = DatasetCatalog.get("ship_component_train")
    print(f"Train dataset size: {len(train_data)}")
    
    if train_data:
        sample = train_data[0]
        print(f"Sample: {sample['file_name']}")
        print(f"  Image size: {sample['width']} x {sample['height']}")
        print(f"  Annotations: {len(sample['annotations'])}")
        for ann in sample['annotations']:
            class_name = SHIP_COMPONENT_CLASS_NAMES[ann['category_id']]
            print(f"    - {class_name}: {ann['bbox']}")
