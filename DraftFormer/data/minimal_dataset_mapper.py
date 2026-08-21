# ------------------------------------------------------------------------
# 极简数据映射器 - 避免破坏性数据增强
# ------------------------------------------------------------------------
"""
一个极简的DatasetMapper，只进行必要的缩放和格式转换，
避免了随机裁剪、翻转等可能破坏多任务数据的复杂增强。

特别适用于：
- 小目标检测（如船舶刻度数字）
- 方向敏感的目标（数字翻转后会失效）
- 需要保持完整标注的多任务学习场景

🔥 简化版本：统一使用等比例缩放 + Padding 到固定尺寸 (target_w, target_h)
正方形只是 target_w == target_h 的特例，无需特殊处理分支
"""

import copy
import logging
import numpy as np
import torch
from typing import List, Optional, Union

from detectron2.config import configurable
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T


class ResizeWithPadding(T.Augmentation):
    """
    等比例缩放图像，然后用padding填充到固定尺寸。
    
    🔥 统一使用 (target_w, target_h) 元组格式，正方形只是 target_w == target_h 的特例。
    
    工作流程：
    1. 计算缩放比例，使图像能完全放入目标尺寸内
    2. 等比例缩放图像
    3. 用指定颜色（默认黑色）填充到目标尺寸
    
    这种方式：
    - ✅ 保持原始宽高比，不扭曲图像
    - ✅ 输出固定尺寸，方便批处理
    - ✅ 所有目标都被保留，不会被裁剪
    - ✅ 支持矩形输入，减少无效padding
    """
    
    def __init__(self, target_size_wh: tuple, pad_value: int = 0):
        """
        参数:
            target_size_wh: 目标尺寸 (target_width, target_height)，如 (256, 640) 或 (512, 512)
            pad_value: padding填充值（0=黑色，128=灰色）
        """
        super().__init__()
        # 🔥 统一转换为 (w, h) 元组格式
        if isinstance(target_size_wh, int):
            # 兼容单整数输入，转为正方形
            self.target_w = self.target_h = target_size_wh
        elif isinstance(target_size_wh, (tuple, list)) and len(target_size_wh) == 2:
            self.target_w, self.target_h = target_size_wh
        else:
            raise ValueError(f"target_size_wh must be int or (w, h) tuple, got {target_size_wh}")
        self.pad_value = pad_value
    
    def compute_resize_params(self, height: int, width: int):
        """计算与ResizeWithPadding匹配的缩放和padding参数"""
        # 计算缩放比例，确保图像能完全放入目标尺寸
        scale = min(self.target_w / width, self.target_h / height)
        new_w = int(width * scale)
        new_h = int(height * scale)
        # 居中padding
        pad_left = (self.target_w - new_w) // 2
        pad_top = (self.target_h - new_h) // 2
        pad_right = self.target_w - new_w - pad_left
        pad_bottom = self.target_h - new_h - pad_top
        return {
            "scale": scale,
            "new_w": new_w,
            "new_h": new_h,
            "pad_left": pad_left,
            "pad_top": pad_top,
            "pad_right": pad_right,
            "pad_bottom": pad_bottom,
            "target_w": self.target_w,
            "target_h": self.target_h,
        }

    def get_transform(self, image):
        h, w = image.shape[:2]
        params = self.compute_resize_params(h, w)
        new_h = params["new_h"]
        new_w = params["new_w"]
        pad_left = params["pad_left"]
        pad_top = params["pad_top"]
        pad_right = params["pad_right"]
        pad_bottom = params["pad_bottom"]
        
        # 组合变换：先缩放，再padding
        return T.TransformList([
            T.ResizeTransform(h, w, new_h, new_w),
            PadTransform(pad_left, pad_top, pad_right, pad_bottom, self.pad_value)
        ])


class PadTransform(T.Transform):
    """
    对图像进行padding的变换。
    """
    
    def __init__(self, left: int, top: int, right: int, bottom: int, pad_value: int = 0):
        super().__init__()
        self.left = left
        self.top = top
        self.right = right
        self.bottom = bottom
        self.pad_value = pad_value
    
    def apply_image(self, img):
        """对图像应用padding"""
        if len(img.shape) == 3:
            # 彩色图像 (H, W, C)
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
            # 灰度图像 (H, W)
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
        coords[:, 0] += self.left  # x坐标
        coords[:, 1] += self.top   # y坐标
        return coords
    
    def apply_segmentation(self, segmentation):
        """对分割mask应用padding"""
        return self.apply_image(segmentation)


class MinimalDatasetMapper:
    """
    一个最小化的DatasetMapper实现。
    
    与默认的DatasetMapper不同，它只执行以下操作：
    1. 读取图像
    2. 将图像和标注按比例缩放到指定尺寸
    3. 转换为Tensor格式
    
    不执行以下操作：
    - 随机裁剪（会切掉小目标）
    - 随机翻转（会破坏方向敏感的目标如数字）
    - 随机色彩变换（对于船舶刻度识别可能不必要）
    
    🔥 简化版本 - 统一使用等比例缩放+Padding到固定尺寸 (target_w, target_h)
    正方形只是 target_w == target_h 的特例，无需特殊处理
    """

    @configurable
    def __init__(
        self,
        is_train: bool,
        *,
        image_format: str,
        target_size_wh: tuple,  # 🔥 统一使用 (width, height) 格式
        pad_value: int = 0,
    ):
        """
        参数:
            is_train: 是否用于训练模式
            image_format: 输入图像格式（如 "BGR" 或 "RGB"）
            target_size_wh: 目标尺寸 (target_width, target_height)，如 (256, 640) 或 (512, 512)
            pad_value: padding填充值（0=黑色）
        """
        self.is_train = is_train
        self.image_format = image_format
        self.pad_value = pad_value
        self.target_size_wh = tuple(target_size_wh)  # 🔥 确保为元组
        
        logger = logging.getLogger(__name__)
        mode = "训练" if is_train else "推理"
        logger.info(f"[MinimalDatasetMapper] {mode}模式: 固定尺寸（等比例缩放+Padding）")
        logger.info(f"   - 输出尺寸: {self.target_size_wh[0]}×{self.target_size_wh[1]} (宽×高), Padding值: {self.pad_value}")

    @classmethod
    def from_config(cls, cfg, is_train: bool = True):
        """从配置文件构建Mapper
        
        🔥 简化版本：统一解析 MIN_SIZE_TRAIN 为 (target_w, target_h) 格式
        配置格式：
        - (256, 640) -> 矩形 256×640 (宽×高)
        - (512, 512) -> 正方形 512×512
        - (512,) 或 512 -> 正方形 512×512 (向后兼容)
        """
        # 获取配置值
        train_min_size = cfg.INPUT.MIN_SIZE_TRAIN
        
        # 🔥 统一转换为 (width, height) 元组
        if isinstance(train_min_size, (list, tuple)):
            if len(train_min_size) == 2:
                # (w, h) 格式
                target_size_wh = tuple(train_min_size)
            elif len(train_min_size) == 1:
                # (size,) 格式 -> 正方形
                target_size_wh = (train_min_size[0], train_min_size[0])
            else:
                raise ValueError(f"MIN_SIZE_TRAIN must be (w, h) or (size,), got {train_min_size}")
        else:
            # 单个整数 -> 正方形
            target_size_wh = (int(train_min_size), int(train_min_size))
        
        return {
            "is_train": is_train,
            "image_format": cfg.INPUT.FORMAT,
            "target_size_wh": target_size_wh,
            "pad_value": 0,  # 默认黑色padding
        }

    def __call__(self, dataset_dict):
        """
        将数据集字典转换为模型所需的格式。
        
        参数:
            dataset_dict (dict): Detectron2标准格式的数据字典
        
        返回:
            dict: 模型可以接受的格式
        """
        # 创建副本以避免修改原始数据
        dataset_dict = copy.deepcopy(dataset_dict)
        
        # 1. 读取图像
        image = utils.read_image(dataset_dict["file_name"], format=self.image_format)
        utils.check_image_size(dataset_dict, image)
        orig_h, orig_w = image.shape[:2]
        dataset_dict["height"] = orig_h
        dataset_dict["width"] = orig_w

        # 2. 创建变换 - 🔥 统一使用 ResizeWithPadding
        resize_aug = ResizeWithPadding(self.target_size_wh, self.pad_value)
        resize_padding_meta = resize_aug.compute_resize_params(orig_h, orig_w)
        tfm_gens = [resize_aug]
        
        # 应用变换到图像
        image, transforms = T.apply_transform_gens(tfm_gens, image)
        
        # 转换为Tensor (C, H, W)格式
        dataset_dict["image"] = torch.as_tensor(
            np.ascontiguousarray(image.transpose(2, 0, 1))
        )

        # 🔥 记录缩放/填充信息，供推理阶段还原坐标（统一格式）
        dataset_dict["resize_padding"] = {
            **resize_padding_meta,  # 包含 target_w, target_h, scale, pad_left, pad_top 等
            "orig_h": orig_h,
            "orig_w": orig_w,
        }

        # 3. 处理标注数据（如果存在）
        if "annotations" in dataset_dict:
            # 对标注应用相同的变换
            annos = [
                utils.transform_instance_annotations(
                    obj, transforms, image.shape[:2]
                )
                for obj in dataset_dict.pop("annotations")
                if obj.get("iscrowd", 0) == 0  # 过滤掉crowd标注
            ]
            
            # 将标注转换为Instances对象
            instances = utils.annotations_to_instances(
                annos, image.shape[:2]
            )
            
            # 🔥【关键修复】将PolygonMasks转换为BitMasks格式
            # BitMasks既有nonempty()方法（供filter_empty_instances使用），
            # 又可以通过.tensor属性访问底层tensor（供prepare_targets使用）
            if hasattr(instances, 'gt_masks') and len(instances) > 0:
                from detectron2.structures import BitMasks, PolygonMasks
                if isinstance(instances.gt_masks, PolygonMasks):
                    # 将多边形转换为完整分辨率的二值化mask tensor
                    h, w = image.shape[:2]
                    bitmasks = []
                    for polygons in instances.gt_masks.polygons:
                        # 每个目标可能有多个多边形，需要合并
                        from pycocotools import mask as mask_utils
                        rles = mask_utils.frPyObjects(polygons, h, w)
                        rle = mask_utils.merge(rles)
                        bitmask = mask_utils.decode(rle)
                        bitmasks.append(torch.from_numpy(bitmask))
                    # 包装为BitMasks对象，形状为 (N, H, W)
                    instances.gt_masks = BitMasks(torch.stack(bitmasks))
            
            # 过滤掉空的实例（如边界框面积为0）
            dataset_dict["instances"] = utils.filter_empty_instances(instances)
        
        return dataset_dict

