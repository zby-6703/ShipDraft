# -*- coding: utf-8 -*-
import os
import numpy as np
import cv2
import hashlib
from detectron2.structures import BoxMode
from detectron2.data import DatasetCatalog, MetadataCatalog
import glob
import logging

# ═══════════════════════════════════════════════════════════════
# 1. 单一事实来源：定义YOLO ID到真实名称的映射
#    这是唯一需要手动维护的地方，清晰、直观。
# ═══════════════════════════════════════════════════════════════
# 🔥【重要】请根据您的实际YOLO标签文件确认以下映射是否正确
# 打开几个包含'M'和'8'的.txt标签文件，确认它们的类别ID
YOLO_ID_TO_NAME = {
    0: '0',
    1: '1',
    2: '2',
    3: '3',
    4: '4',
    5: '6',  # YOLO ID 5 对应的是 '6'
    6: '8',  # YOLO ID 6 对应的是 '8'
    7: 'M',  # YOLO ID 7 对应的是 'M'
    8: '5',  # 🔥 新增：YOLO ID 8 对应的是 '5'
}

# ═══════════════════════════════════════════════════════════════
# 2. 定义最终的、有序的类别列表 (🔥 已添加'5')
# ═══════════════════════════════════════════════════════════════
# 检测任务类别 - 9个类别
FINAL_DET_CLASSES = ['0', '1', '2', '3', '4', '6', '8', 'M','5']
# 分割任务类别 - 1个类别
FINAL_SEG_CLASSES = ['water']
# 最终合并的类别列表 - 总共10个类别
FINAL_CLASS_NAMES = FINAL_DET_CLASSES + FINAL_SEG_CLASSES

# ═══════════════════════════════════════════════════════════════
# 3. 动态生成最终的映射关系 (不再需要手动维护)
# ═══════════════════════════════════════════════════════════════
# 创建从 类别名 -> 最终category_id 的反向映射
NAME_TO_FINAL_ID = {name: i for i, name in enumerate(FINAL_CLASS_NAMES)}

# 动态生成检测任务的ID映射
DETECTION_ID_MAP = {
    yolo_id: NAME_TO_FINAL_ID[name]
    for yolo_id, name in YOLO_ID_TO_NAME.items()
}
# 动态生成分割任务的ID映射
SEGMENTATION_ID_MAP = {0: NAME_TO_FINAL_ID['water']}

# 🔥 定义 WATER_CATEGORY_ID 常量，供其他模块使用（如 SemanticSegEvaluator）
WATER_CATEGORY_ID = NAME_TO_FINAL_ID['water']

# 打印出最终的映射关系，便于调试检查
print(f"=" * 80)
print(f"类别映射信息:")
print(f"  最终类别列表: {FINAL_CLASS_NAMES}")
print(f"  检测类别映射 (YOLO ID -> Final Category ID): {DETECTION_ID_MAP}")
print(f"  分割类别映射 (YOLO ID -> Final Category ID): {SEGMENTATION_ID_MAP}")
print(f"=" * 80)


def load_ship_data(image_dir, detect_label_dir, segment_label_dir):
    """
    加载并转换多任务数据集到Detectron2的标准格式。
    """
    dataset_dicts = []
    # 🔥 支持 jpg 和 png 两种图片格式
    image_paths_jpg = glob.glob(os.path.join(image_dir, "*.jpg"))
    image_paths_png = glob.glob(os.path.join(image_dir, "*.png"))
    image_paths = sorted(image_paths_jpg + image_paths_png)
    for idx, image_path in enumerate(image_paths):
        record = {}
        
        # 获取文件名（不带扩展名），用于查找标签文件
        filename_no_ext = os.path.splitext(os.path.basename(image_path))[0]
        
        # 获取图像尺寸
        try:
            height, width = cv2.imread(image_path).shape[:2]
        except Exception as e:
            print(f"Warning: Could not read image {image_path}, skipping. Error: {e}")
            continue

        record["file_name"] = image_path
        # 🔥 使用确定性哈希（MD5）生成唯一的图像ID
        # 注意：Python内置hash()在不同进程间会变化，导致ID不稳定
        record["image_id"] = int(hashlib.md5(filename_no_ext.encode()).hexdigest()[:8], 16)
        record["height"] = height
        record["width"] = width

        annotations = []
        
        # --- 任务1: 处理检测标签 ---
        detect_label_path = os.path.join(detect_label_dir, f"{filename_no_ext}.txt")
        if os.path.exists(detect_label_path):
            with open(detect_label_path, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    
                    orig_class_id, cx, cy, w, h = map(float, parts)
                    orig_class_id = int(orig_class_id)
                    
                    # 忽略不在映射中的类别（例如已被移除的'5'）
                    if orig_class_id not in DETECTION_ID_MAP:
                        continue
                    
                    # 坐标从YOLO格式 (归一化中心点+宽高) 转换为 Detectron2的XYXY_ABS格式 (绝对像素坐标)
                    x_center_abs = cx * width
                    y_center_abs = cy * height
                    w_abs = w * width
                    h_abs = h * height
                    
                    x_min = x_center_abs - w_abs / 2
                    y_min = y_center_abs - h_abs / 2
                    x_max = x_center_abs + w_abs / 2
                    y_max = y_center_abs + h_abs / 2

                    # 从 bbox 生成简单的多边形 segmentation
                    # DraftFormer 需要 segmentation 字段用于实例分割训练
                    poly = [
                        x_min, y_min,
                        x_max, y_min,
                        x_max, y_max,
                        x_min, y_max
                    ]
                    
                    obj = {
                        "bbox": [x_min, y_min, x_max, y_max],
                        "bbox_mode": BoxMode.XYXY_ABS,
                        "segmentation": [poly],  # 从 bbox 生成矩形多边形
                        "category_id": DETECTION_ID_MAP[orig_class_id],
                    }
                    annotations.append(obj)

        # --- 任务2: 处理分割标签 ---
        segment_label_path = os.path.join(segment_label_dir, f"{filename_no_ext}.txt")
        if os.path.exists(segment_label_path):
            with open(segment_label_path, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) < 7 or len(parts) % 2 != 1:  # 至少一个三角形
                        continue
                    
                    orig_class_id = int(parts[0])
                    poly_normalized = [float(p) for p in parts[1:]]
                    
                    # 将归一化的多边形坐标转换为绝对像素坐标
                    poly = np.array(poly_normalized).reshape(-1, 2)
                    poly[:, 0] *= width
                    poly[:, 1] *= height
                    poly = poly.flatten().tolist()

                    # 从多边形计算边界框
                    x_coords = [poly[i] for i in range(0, len(poly), 2)]
                    y_coords = [poly[i] for i in range(1, len(poly), 2)]
                    x_min, x_max = min(x_coords), max(x_coords)
                    y_min, y_max = min(y_coords), max(y_coords)

                    # 确保类别ID在我们的映射中
                    if orig_class_id not in SEGMENTATION_ID_MAP:
                        continue

                    obj = {
                        "bbox": [x_min, y_min, x_max, y_max],
                        "bbox_mode": BoxMode.XYXY_ABS,
                        "segmentation": [poly],  # Detectron2需要list of lists
                        "category_id": SEGMENTATION_ID_MAP[orig_class_id],
                    }
                    annotations.append(obj)

        record["annotations"] = annotations
        dataset_dicts.append(record)
        
    return dataset_dicts


def register_ship_dataset(data_root: str = None):
    """
    注册函数，将数据集注册到Detectron2的DatasetCatalog。
    """
    # 数据集根目录（需显式提供）
    if not data_root:
        return
    DATA_ROOT = data_root
    
    # 定义不同的数据集划分
    SPLITS = {
        "ship_multitask_train": ("images/train", "detect_labels/train", "segment_labels/train"),
        "ship_multitask_val": ("images/val", "detect_labels/val", "segment_labels/val"),
        "ship_multitask_test": ("images/test", "detect_labels/test", "segment_labels/test"),
    }
    
    for key, (img_dir, det_dir, seg_dir) in SPLITS.items():
        if key in DatasetCatalog.list():
            continue
        # 使用 lambda 函数延迟加载，这是Detectron2的推荐做法
        DatasetCatalog.register(key, lambda d=key: load_ship_data(
            os.path.join(DATA_ROOT, SPLITS[d][0]),
            os.path.join(DATA_ROOT, SPLITS[d][1]),
            os.path.join(DATA_ROOT, SPLITS[d][2])
        ))
        # 设置元数据
        MetadataCatalog.get(key).set(
            thing_classes=FINAL_CLASS_NAMES,  # 使用新的、正确的类别列表
            stuff_classes=FINAL_SEG_CLASSES,  # 用于语义分割可视化
            evaluator_type="coco"
        )

# 执行注册
register_ship_dataset()
