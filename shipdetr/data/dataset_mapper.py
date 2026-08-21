"""
数据集映射器 - 用于 ShipDETR 模型

数据预处理：
- 等比例缩放到 (1920, 1080) 尺寸
- 使用黑色 padding 填充
- 不做其他数据增强
"""

import copy
import logging
import numpy as np
import torch
from typing import List, Optional, Tuple

from detectron2.config import configurable
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from detectron2.structures import BoxMode, Boxes, Instances

logger = logging.getLogger(__name__)


class ResizeWithPadding(T.Augmentation):
    """
    等比例缩放图像，然后用 padding 填充到固定尺寸。
    
    工作流程：
    1. 计算缩放比例，使图像能完全放入目标尺寸内
    2. 等比例缩放图像
    3. 用指定颜色（默认黑色）填充到目标尺寸
    """
    
    def __init__(self, target_size_wh: Tuple[int, int], pad_value: int = 0):
        """
        参数:
            target_size_wh: 目标尺寸 (target_width, target_height)，如 (1920, 1080)
            pad_value: padding 填充值（0=黑色）
        """
        super().__init__()
        self.target_w, self.target_h = target_size_wh
        self.pad_value = pad_value
    
    def get_transform(self, image):
        h, w = image.shape[:2]
        
        # 计算缩放比例
        scale = min(self.target_w / w, self.target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # 计算 padding (居中对齐)
        pad_left = (self.target_w - new_w) // 2
        pad_top = (self.target_h - new_h) // 2
        pad_right = self.target_w - new_w - pad_left
        pad_bottom = self.target_h - new_h - pad_top
        
        return T.TransformList([
            T.ResizeTransform(h, w, new_h, new_w),
            PadTransform(pad_left, pad_top, pad_right, pad_bottom, self.pad_value)
        ])


class PadTransform(T.Transform):
    """
    对图像进行 padding 的变换
    """
    
    def __init__(self, left: int, top: int, right: int, bottom: int, pad_value: int = 0):
        super().__init__()
        self.left = left
        self.top = top
        self.right = right
        self.bottom = bottom
        self.pad_value = pad_value
    
    def apply_image(self, img):
        """对图像应用 padding"""
        if len(img.shape) == 3:
            padded = np.full(
                (img.shape[0] + self.top + self.bottom,
                 img.shape[1] + self.left + self.right,
                 img.shape[2]),
                self.pad_value,
                dtype=img.dtype
            )
            padded[self.top:self.top + img.shape[0],
                   self.left:self.left + img.shape[1], :] = img
        else:
            padded = np.full(
                (img.shape[0] + self.top + self.bottom,
                 img.shape[1] + self.left + self.right),
                self.pad_value,
                dtype=img.dtype
            )
            padded[self.top:self.top + img.shape[0],
                   self.left:self.left + img.shape[1]] = img
        return padded
    
    def apply_coords(self, coords):
        """对坐标应用偏移"""
        coords = coords.copy()
        coords[:, 0] += self.left  # x
        coords[:, 1] += self.top   # y
        return coords
    
    def apply_segmentation(self, segmentation):
        """对分割掩码应用 padding"""
        return self.apply_image(segmentation)
    
    def inverse(self):
        """返回逆变换"""
        return CropTransform(self.left, self.top, 
                            self.left + self.right,  # 这里需要原图宽度
                            self.top + self.bottom)  # 这里需要原图高度


class CropTransform(T.Transform):
    """
    裁剪变换 (PadTransform 的逆变换)
    """
    def __init__(self, x0: int, y0: int, w: int, h: int):
        super().__init__()
        self.x0 = x0
        self.y0 = y0
        self.w = w
        self.h = h
    
    def apply_image(self, img):
        return img[self.y0:self.y0 + self.h, self.x0:self.x0 + self.w]
    
    def apply_coords(self, coords):
        coords = coords.copy()
        coords[:, 0] -= self.x0
        coords[:, 1] -= self.y0
        return coords


class ShipComponentDatasetMapper:
    """
    船舶部件检测数据集映射器
    
    将数据集字典转换为模型输入格式：
    - 等比例缩放图像到目标尺寸
    - 使用黑色 padding 填充
    - 不做其他数据增强
    """
    
    @configurable
    def __init__(
        self,
        is_train: bool,
        *,
        image_format: str,
        target_size_wh: Tuple[int, int] = (1920, 1080),
        pad_value: int = 0,
    ):
        """
        Args:
            is_train: 是否为训练模式
            image_format: 图像格式 ("RGB" 或 "BGR")
            target_size_wh: 目标尺寸 (width, height)
            pad_value: padding 填充值
        """
        self.is_train = is_train
        self.image_format = image_format
        self.target_size_wh = target_size_wh
        self.pad_value = pad_value
        
        # 构建数据增强 (只有等比例缩放 + padding)
        self.augmentation = ResizeWithPadding(target_size_wh, pad_value)
        
        logger.info(f"ShipComponentDatasetMapper initialized:")
        logger.info(f"  is_train: {is_train}")
        logger.info(f"  target_size: {target_size_wh}")
        logger.info(f"  image_format: {image_format}")
    
    @classmethod
    def from_config(cls, cfg, is_train: bool = True):
        """从配置文件创建映射器"""
        return {
            "is_train": is_train,
            "image_format": cfg.INPUT.FORMAT,
            "target_size_wh": tuple(cfg.INPUT.IMAGE_SIZE),
            "pad_value": 0,
        }
    
    def __call__(self, dataset_dict):
        """
        处理单个数据样本
        
        Args:
            dataset_dict: 数据集字典，包含 file_name, annotations 等
        
        Returns:
            处理后的字典，包含 image, instances 等
        """
        dataset_dict = copy.deepcopy(dataset_dict)
        
        # 读取图像
        image = utils.read_image(dataset_dict["file_name"], format=self.image_format)
        
        # 获取实际图像尺寸并更新 (避免宽高记录错误导致的问题)
        actual_height, actual_width = image.shape[:2]
        
        # 🔥【关键】计算变换参数（与 ResizeWithPadding.get_transform 一致）
        scale = min(self.target_size_wh[0] / actual_width, self.target_size_wh[1] / actual_height)
        new_w = int(actual_width * scale)
        new_h = int(actual_height * scale)
        pad_left = (self.target_size_wh[0] - new_w) // 2
        pad_top = (self.target_size_wh[1] - new_h) // 2
        
        # 🔥【关键】记录原始图像信息，用于推理时的坐标逆变换
        dataset_dict["orig_height"] = actual_height
        dataset_dict["orig_width"] = actual_width
        dataset_dict["resize_scale"] = float(scale)
        dataset_dict["pad_left"] = int(pad_left)
        dataset_dict["pad_top"] = int(pad_top)
        
        # 暂时保持原始尺寸，在变换后更新为 padding 后尺寸
        dataset_dict["height"] = actual_height
        dataset_dict["width"] = actual_width
        
        # 应用数据增强 (等比例缩放 + padding)
        aug_input = T.AugInput(image)
        transforms = self.augmentation(aug_input)
        image = aug_input.image
        
        # 🔥【关键】更新为变换后的图像尺寸 (padding 后的尺寸)
        # 但 orig_height/orig_width 保持原始值，用于推理时坐标逆变换
        dataset_dict["height"] = image.shape[0]  # padding 后: 540
        dataset_dict["width"] = image.shape[1]   # padding 后: 960
        
        # 转换图像为 tensor
        dataset_dict["image"] = torch.as_tensor(
            np.ascontiguousarray(image.transpose(2, 0, 1))
        )
        
        # 处理标注 (训练和验证都需要)
        if "annotations" in dataset_dict:
            annos = dataset_dict.pop("annotations")
            
            # 转换边界框坐标
            boxes = []
            classes = []
            for anno in annos:
                bbox = anno["bbox"]
                bbox_mode = anno["bbox_mode"]
                
                # 转换为 XYXY_ABS 格式
                bbox = BoxMode.convert(bbox, bbox_mode, BoxMode.XYXY_ABS)
                
                # 应用变换到坐标
                coords = np.array([[bbox[0], bbox[1]], [bbox[2], bbox[3]]])
                transformed_coords = transforms.apply_coords(coords)
                
                # 提取变换后的坐标
                x1, y1 = transformed_coords[0]
                x2, y2 = transformed_coords[1]
                
                # 裁剪到图像范围内
                x1 = max(0, min(x1, self.target_size_wh[0]))
                y1 = max(0, min(y1, self.target_size_wh[1]))
                x2 = max(0, min(x2, self.target_size_wh[0]))
                y2 = max(0, min(y2, self.target_size_wh[1]))
                
                # 跳过无效框
                if x2 <= x1 or y2 <= y1:
                    continue
                
                boxes.append([x1, y1, x2, y2])
                classes.append(anno["category_id"])
            
            # 创建 Instances 对象
            instances = Instances((self.target_size_wh[1], self.target_size_wh[0]))
            
            if len(boxes) > 0:
                instances.gt_boxes = Boxes(torch.tensor(boxes, dtype=torch.float32))
                instances.gt_classes = torch.tensor(classes, dtype=torch.int64)
            else:
                instances.gt_boxes = Boxes(torch.zeros((0, 4), dtype=torch.float32))
                instances.gt_classes = torch.tensor([], dtype=torch.int64)
            
            dataset_dict["instances"] = instances
        
        return dataset_dict


def build_train_loader(cfg):
    """构建训练数据加载器"""
    from detectron2.data import build_detection_train_loader
    
    mapper = ShipComponentDatasetMapper(
        is_train=True,
        image_format=cfg.INPUT.FORMAT,
        target_size_wh=tuple(cfg.INPUT.IMAGE_SIZE),
        pad_value=0,
    )
    return build_detection_train_loader(cfg, mapper=mapper)


def build_test_loader(cfg, dataset_name):
    """构建测试数据加载器"""
    from detectron2.data import build_detection_test_loader
    
    mapper = ShipComponentDatasetMapper(
        is_train=False,
        image_format=cfg.INPUT.FORMAT,
        target_size_wh=tuple(cfg.INPUT.IMAGE_SIZE),
        pad_value=0,
    )
    return build_detection_test_loader(cfg, dataset_name, mapper=mapper)
