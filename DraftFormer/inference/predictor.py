#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DraftFormer 多任务预测器 - 简洁可复用的接口

使用命令:
python DraftFormer/inference/predictor.py \
    --config configs/DraftFormer_HybridBackbone_HybridEncoderPixelDecoder_Dual-QuerySharedDecoder.yaml \
    --weights /path/to/model_0017999.pth \
    --input /path/to/hybrid_reading/images/test/000001.jpg

提供一个干净的API，将DraftFormer模型的输出封装为易于使用的格式。
设计目标：
1. 简洁 - 最小化的依赖和代码
2. 可复用 - 可以轻松集成到各种应用中
3. 兼容 - 输出格式与现有YOLO工作流兼容
"""

import torch
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import os

from detectron2.config import get_cfg
from detectron2.engine.defaults import DefaultPredictor
from detectron2.data.detection_utils import read_image
from detectron2.projects.deeplab import add_deeplab_config

from DraftFormer import add_draftformer_config
# 确保数据集被注册
from DraftFormer.data.datasets.register_ship_dataset import (
    FINAL_DET_CLASSES,
    register_ship_dataset,
)
# 导入与训练相同的预处理类
from DraftFormer.data.minimal_dataset_mapper import ResizeWithPadding


# ═══════════════════════════════════════════════════════════════
# 数据结构定义 - 设计为与YOLO结果对象兼容
# ═══════════════════════════════════════════════════════════════

@dataclass
class DetectionBox:
    """单个检测框的数据结构"""
    xyxy: np.ndarray  # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str


@dataclass
class DetectionResults:
    """检测任务的结果"""
    boxes: List[DetectionBox]
    names: Dict[int, str]  # 类别ID到名称的映射
    
    def __len__(self):
        return len(self.boxes)
    
    def get_boxes_array(self) -> np.ndarray:
        """返回 (N, 6) 数组: [x1, y1, x2, y2, conf, cls_id]"""
        if not self.boxes:
            return np.zeros((0, 6))
        
        boxes_data = []
        for box in self.boxes:
            boxes_data.append([
                *box.xyxy,
                box.confidence,
                box.class_id
            ])
        return np.array(boxes_data)


@dataclass
class SegmentationResults:
    """分割任务的结果"""
    masks: np.ndarray  # (num_classes, H, W) or (H, W)
    orig_shape: Tuple[int, int]  # (height, width)
    
    def get_binary_mask(self, threshold: float = 0.5, class_id: int = 0) -> np.ndarray:
        """
        获取二值化的分割mask
        
        Args:
            threshold: 二值化阈值
            class_id: 类别ID (默认0，即水体类别)
        
        Returns:
            (H, W) 的二值mask
        """
        if self.masks.ndim == 2:
            mask = self.masks
        else:
            mask = self.masks[class_id]
        
        return (mask > threshold).astype(np.uint8)


@dataclass
class MultiTaskPrediction:
    """
    多任务预测结果的封装
    
    使用方法:
        prediction = predictor.predict(image_path)
        
        # 获取检测结果
        det = prediction.detection
        for box in det.boxes:
            print(f"检测到 {box.class_name}: {box.confidence:.2f}")
        
        # 获取分割结果
        seg = prediction.segmentation
        water_mask = seg.get_binary_mask(threshold=0.5)
    """
    detection: DetectionResults
    segmentation: SegmentationResults
    image_path: Optional[str] = None


# ═══════════════════════════════════════════════════════════════
# 预测器主类
# ═══════════════════════════════════════════════════════════════

class DraftFormerPredictor:
    """
    DraftFormer 多任务预测器
    
    使用示例:
        # 初始化
        predictor = DraftFormerPredictor(
            config_file="output/ship_multitask_r502/config.yaml",
            weights_path="output/ship_multitask_r502/model_final.pth"
        )
        
        # 单张图片预测
        result = predictor.predict("path/to/image.jpg")
        
        # 批量预测
        results = predictor.predict_batch(["img1.jpg", "img2.jpg"])
    """
    
    def __init__(
        self,
        config_file: str,
        weights_path: str,
        confidence_threshold: Optional[float] = None,
        device: str = "cuda"
    ):
        """
        初始化预测器
        
        Args:
            config_file: 模型配置文件路径
            weights_path: 模型权重文件路径
            confidence_threshold: 可选的置信度阈值过滤；默认None表示不额外筛选
            device: 计算设备 ("cuda" or "cpu")
        """
        print("🔧 正在初始化 DraftFormer 多任务预测器...")
        
        # 配置并加载模型
        self.cfg = self._setup_cfg(config_file, weights_path, device)
        self._register_dataset_if_needed()
        self.predictor = DefaultPredictor(self.cfg)
        
        # 🔥【关键修复】检查是否使用固定尺寸模式（与训练保持一致）
        # 支持正方形和矩形两种固定尺寸模式
        min_size_train = self.cfg.INPUT.MIN_SIZE_TRAIN
        min_size_test = self.cfg.INPUT.MIN_SIZE_TEST
        max_size_test = self.cfg.INPUT.MAX_SIZE_TEST
        
        self.use_fixed_size = False
        self.target_size = None  # 正方形模式
        self.target_size_wh = None  # 矩形模式 (width, height)
        
        # 检测矩形模式：MIN_SIZE_TRAIN 是 (width, height) 元组且两值不同
        if isinstance(min_size_train, (list, tuple)) and len(min_size_train) == 2:
            if min_size_train[0] != min_size_train[1]:
                # 🔥 矩形固定尺寸模式
                self.use_fixed_size = True
                self.target_size_wh = tuple(min_size_train)  # (width, height)
                self.resize_with_padding = ResizeWithPadding(self.target_size_wh, pad_value=0)
                print(f"   - 🔧 使用矩形固定尺寸模式: {self.target_size_wh[0]}×{self.target_size_wh[1]} (宽×高, 等比例缩放+Padding)")
            elif min_size_train[0] == max_size_test:
                # 正方形固定尺寸模式（两个相同值）
                self.use_fixed_size = True
                self.target_size = min_size_train[0]
                self.resize_with_padding = ResizeWithPadding(self.target_size, pad_value=0)
                print(f"   - 🔧 使用正方形固定尺寸模式: {self.target_size}×{self.target_size} (等比例缩放+Padding)")
        elif isinstance(min_size_train, (list, tuple)) and len(min_size_train) == 1:
            if min_size_train[0] == max_size_test:
                # 正方形固定尺寸模式
                self.use_fixed_size = True
                self.target_size = min_size_train[0]
                self.resize_with_padding = ResizeWithPadding(self.target_size, pad_value=0)
                print(f"   - 🔧 使用正方形固定尺寸模式: {self.target_size}×{self.target_size} (等比例缩放+Padding)")
        elif min_size_test == max_size_test:
            # 兼容旧配置：MIN_SIZE_TEST == MAX_SIZE_TEST
            self.use_fixed_size = True
            self.target_size = min_size_test
            self.resize_with_padding = ResizeWithPadding(self.target_size, pad_value=0)
            print(f"   - 🔧 使用正方形固定尺寸模式: {self.target_size}×{self.target_size} (等比例缩放+Padding)")
        
        if not self.use_fixed_size:
            print(f"   - 🔧 使用标准模式: ResizeShortestEdge({min_size_test}, {max_size_test})")
        
        # 保存类别信息
        self.num_det_classes = self.cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES
        self.num_seg_classes = self.cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES_SEG
        
        # 从数据集元数据获取类别名称
        from detectron2.data import MetadataCatalog
        dataset_name = self._get_dataset_name()
        metadata = MetadataCatalog.get(dataset_name) if dataset_name else None
        metadata_classes = getattr(metadata, "thing_classes", None) if metadata else None
        class_names = self._resolve_detection_class_names(metadata_classes)
        
        # 检测任务的类别名称 (0-8)
        self.detection_names = {
            i: class_names[i]
            for i in range(self.num_det_classes)
        }
        
        # 分割任务的类别名称 (通常只有'water')
        self.segmentation_names = {
            0: 'water'  # 默认分割类别
        }
        
        self.confidence_threshold = confidence_threshold
        
        print("✅ 预测器初始化成功！")
        print(f"   - 检测任务: {self.num_det_classes}个类别")
        print(f"   - 分割任务: {self.num_seg_classes}个类别")
        if self.confidence_threshold is not None:
            print(f"   - 置信度过滤: {self.confidence_threshold}")

    def _get_dataset_name(self) -> Optional[str]:
        """返回用于读取元数据的数据集名称（优先 TRAIN，其次 TEST）。"""
        if len(self.cfg.DATASETS.TRAIN) > 0:
            return self.cfg.DATASETS.TRAIN[0]
        if len(self.cfg.DATASETS.TEST) > 0:
            return self.cfg.DATASETS.TEST[0]
        return None

    def _register_dataset_if_needed(self) -> None:
        """在推理阶段按配置显式注册 ship_multitask 数据集。"""
        dataset_name = self._get_dataset_name()
        if not dataset_name or not dataset_name.startswith("ship_multitask"):
            return

        data_root = getattr(self.cfg.DATASETS.SHIP_MULTITASK, "ROOT", "")
        register_ship_dataset(data_root)

    def _resolve_detection_class_names(self, metadata_classes: Optional[List[str]]) -> List[str]:
        """解析检测类别名称；元数据缺失时回退到默认定义。"""
        if metadata_classes and len(metadata_classes) >= self.num_det_classes:
            return metadata_classes
        if len(FINAL_DET_CLASSES) >= self.num_det_classes:
            return FINAL_DET_CLASSES
        return [f"class_{i}" for i in range(self.num_det_classes)]
    
    def _setup_cfg(
        self,
        config_file: str,
        weights_path: str,
        device: str
    ):
        """配置模型"""
        from detectron2.config import CfgNode
        import yaml
        from pathlib import Path
        import re
        
        # 首先设置基础配置
        cfg = get_cfg()
        add_deeplab_config(cfg)
        add_draftformer_config(cfg)
        
        # 检查配置文件是否存在
        config_path = Path(config_file)
        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_file}")
        
        # 直接加载配置文件（已修复的配置文件不需要特殊处理）
        cfg.merge_from_file(config_file)
        
        # 更新权重、设备和阈值
        cfg.MODEL.WEIGHTS = weights_path
        cfg.MODEL.DEVICE = device
        # 🔥【关键】必须设置为True才能输出instances和sem_seg！
        cfg.MODEL.DraftFormer.TEST.INSTANCE_ON = True
        cfg.MODEL.DraftFormer.TEST.SEMANTIC_ON = True
        
        cfg.freeze()
        return cfg
    
    def predict(self, image_path: str) -> MultiTaskPrediction:
        """
        对单张图片进行预测
        
        Args:
            image_path: 图片路径
        
        Returns:
            MultiTaskPrediction: 包含检测和分割结果的预测对象
        """
        # 读取图片
        img = read_image(image_path, format="BGR")
        orig_shape = img.shape[:2]  # (H, W)
        
        # 🔥【关键修复】使用与训练相同的预处理
        if self.use_fixed_size:
            # 使用自定义推理（等比例缩放+Padding）
            outputs, padding_info = self._predict_with_padding(img)
            # 解析结果时需要考虑padding偏移
            detection_results = self._parse_detection_with_padding(outputs, orig_shape, padding_info)
            segmentation_results = self._parse_segmentation_with_padding(outputs, orig_shape, padding_info)
        else:
            # 使用默认推理
            outputs = self.predictor(img)
            detection_results = self._parse_detection(outputs, orig_shape)
            segmentation_results = self._parse_segmentation(outputs, orig_shape)
        
        return MultiTaskPrediction(
            detection=detection_results,
            segmentation=segmentation_results,
            image_path=image_path
        )
    
    def _predict_with_padding(self, img: np.ndarray) -> Tuple[Dict, Dict]:
        """
        使用与训练相同的ResizeWithPadding进行推理
        
        支持正方形和矩形两种固定尺寸模式
        
        Args:
            img: 原始图像 (H, W, C) BGR格式
        
        Returns:
            outputs: 模型输出
            padding_info: padding信息，用于坐标还原
        """
        h, w = img.shape[:2]
        
        # 🔥 确定目标尺寸（支持矩形和正方形）
        if self.target_size_wh is not None:
            # 矩形模式
            target_w, target_h = self.target_size_wh
        else:
            # 正方形模式
            target_w = target_h = self.target_size
        
        # 计算缩放和padding参数（与训练时ResizeWithPadding相同逻辑）
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # 居中padding
        pad_left = (target_w - new_w) // 2
        pad_top = (target_h - new_h) // 2
        pad_right = target_w - new_w - pad_left
        pad_bottom = target_h - new_h - pad_top
        
        # 应用变换
        import cv2
        # 1. 缩放
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        # 2. Padding
        padded = cv2.copyMakeBorder(
            resized, 
            pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, 
            value=(0, 0, 0)
        )
        
        # 3. 转换格式并执行推理
        # 直接调用模型，绕过DefaultPredictor的预处理
        with torch.no_grad():
            # 转换为模型输入格式
            image_tensor = torch.as_tensor(padded.astype("float32").transpose(2, 0, 1))
            
            # 🔥【关键修复】height/width 必须传入原始图像尺寸
            # 这样 _restore_boxes_from_padding 才能正确还原到原始坐标系
            inputs = [{
                "image": image_tensor,
                "height": h,  # 🔥 原始图像高度
                "width": w,   # 🔥 原始图像宽度
                # 🔥 传入resize_padding信息供模型内部使用
                "resize_padding": {
                    "scale": scale,
                    "pad_left": pad_left,
                    "pad_top": pad_top,
                    "pad_right": pad_right,
                    "pad_bottom": pad_bottom,
                    "target_h": target_h,
                    "target_w": target_w,
                }
            }]
            
            outputs = self.predictor.model(inputs)[0]
        
        padding_info = {
            "scale": scale,
            "orig_h": h,
            "orig_w": w,
            "new_w": new_w,
            "new_h": new_h,
            "pad_left": pad_left,
            "pad_top": pad_top,
            "pad_right": pad_right,
            "pad_bottom": pad_bottom,
            "target_w": target_w,
            "target_h": target_h,
        }
        
        return outputs, padding_info
    
    def _parse_detection_with_padding(
        self,
        outputs: Dict,
        orig_shape: Tuple[int, int],
        padding_info: Dict
    ) -> DetectionResults:
        """
        解析检测结果（考虑padding偏移）- 支持矩形输入
        
        注意：模型内部的 _restore_boxes_from_padding 已完成坐标转换，
        此处直接使用模型输出的原始图像坐标。
        """
        if "instances" not in outputs:
            return DetectionResults(boxes=[], names=self.detection_names)
        
        instances = outputs["instances"].to("cpu")
        
        # 过滤掉低置信度和非检测类别
        if self.confidence_threshold is not None:
            score_mask = instances.scores > self.confidence_threshold
            instances = instances[score_mask]

        class_mask = instances.pred_classes < self.num_det_classes
        instances = instances[class_mask]
        
        # 获取padding参数（仅用于参考，模型内部已完成坐标转换）
        # pad_left = padding_info["pad_left"]
        # pad_top = padding_info["pad_top"]
        # scale = padding_info["scale"]
        
        # 转换为DetectionBox对象列表
        boxes = []
        orig_h, orig_w = orig_shape
        
        for i in range(len(instances)):
            # 🔥【修复】模型内部的 _restore_boxes_from_padding 已经完成了坐标转换
            # 这里直接使用模型输出的坐标，无需再次转换
            box_orig = instances.pred_boxes.tensor[i].numpy().copy()  # [x1, y1, x2, y2]
            
            # 仅做边界裁剪，确保坐标在有效范围内
            box_orig[0] = np.clip(box_orig[0], 0, orig_w)
            box_orig[1] = np.clip(box_orig[1], 0, orig_h)
            box_orig[2] = np.clip(box_orig[2], 0, orig_w)
            box_orig[3] = np.clip(box_orig[3], 0, orig_h)
            
            class_id = int(instances.pred_classes[i].item())
            
            box = DetectionBox(
                xyxy=box_orig,
                confidence=float(instances.scores[i].item()),
                class_id=class_id,
                class_name=self.detection_names.get(class_id, f"class_{class_id}")
            )
            boxes.append(box)
        
        return DetectionResults(
            boxes=boxes,
            names=self.detection_names
        )
    
    def _parse_segmentation_with_padding(
        self,
        outputs: Dict,
        orig_shape: Tuple[int, int],
        padding_info: Dict
    ) -> SegmentationResults:
        """
        解析分割结果（考虑padding偏移）- 支持矩形输入
        
        🔥【重要】模型内部的 _restore_segmentation_from_padding 已经完成了：
        1. 裁剪掉padding区域
        2. resize回原始图像尺寸
        
        所以这里直接使用模型输出的 sem_seg，无需再次处理
        """
        if "sem_seg" not in outputs:
            return SegmentationResults(
                masks=np.zeros((self.num_seg_classes, *orig_shape)),
                orig_shape=orig_shape
            )
        
        # 🔥【修复】模型内部已完成坐标还原，直接使用输出
        sem_seg = outputs["sem_seg"].to("cpu").numpy()  # (num_seg_classes, orig_h, orig_w)
        
        return SegmentationResults(
            masks=sem_seg,
            orig_shape=orig_shape
        )
    
    def predict_batch(
        self,
        image_paths: List[str],
        show_progress: bool = True
    ) -> List[MultiTaskPrediction]:
        """
        批量预测
        
        Args:
            image_paths: 图片路径列表
            show_progress: 是否显示进度条
        
        Returns:
            预测结果列表
        """
        results = []
        
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(image_paths, desc="批量预测")
            except ImportError:
                iterator = image_paths
                print(f"正在处理 {len(image_paths)} 张图片...")
        else:
            iterator = image_paths
        
        for img_path in iterator:
            try:
                result = self.predict(img_path)
                results.append(result)
            except Exception as e:
                print(f"⚠️ 预测失败: {img_path}, 错误: {e}")
                results.append(None)
        
        return results
    
    def _parse_detection(
        self,
        outputs: Dict,
        image_shape: Tuple[int, int]
    ) -> DetectionResults:
        """
        解析检测结果
        
        Args:
            outputs: 模型输出
            image_shape: 图片形状 (H, W)
        
        Returns:
            DetectionResults: 检测结果
        """
        if "instances" not in outputs:
            return DetectionResults(boxes=[], names=self.detection_names)
        
        instances = outputs["instances"].to("cpu")
        
        # 过滤掉低置信度和非检测类别
        if self.confidence_threshold is not None:
            score_mask = instances.scores > self.confidence_threshold
            instances = instances[score_mask]

        class_mask = instances.pred_classes < self.num_det_classes
        instances = instances[class_mask]
        
        # 转换为DetectionBox对象列表
        boxes = []
        for i in range(len(instances)):
            box_tensor = instances.pred_boxes.tensor[i].numpy()
            class_id = int(instances.pred_classes[i].item())
            
            box = DetectionBox(
                xyxy=box_tensor,
                confidence=float(instances.scores[i].item()),
                class_id=class_id,
                class_name=self.detection_names.get(class_id, f"class_{class_id}")
            )
            boxes.append(box)
        
        return DetectionResults(
            boxes=boxes,
            names=self.detection_names
        )
    
    def _parse_segmentation(
        self,
        outputs: Dict,
        image_shape: Tuple[int, int]
    ) -> SegmentationResults:
        """
        解析分割结果
        
        Args:
            outputs: 模型输出
            image_shape: 图片形状 (H, W)
        
        Returns:
            SegmentationResults: 分割结果
        """
        if "sem_seg" not in outputs:
            # 返回空的分割结果
            return SegmentationResults(
                masks=np.zeros((self.num_seg_classes, *image_shape)),
                orig_shape=image_shape
            )
        
        sem_seg = outputs["sem_seg"].to("cpu").numpy()  # (num_seg_classes, H, W)
        
        return SegmentationResults(
            masks=sem_seg,
            orig_shape=image_shape
        )


# ═══════════════════════════════════════════════════════════════
# 命令行接口（可选）
# ═══════════════════════════════════════════════════════════════

def main():
    """命令行测试接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="DraftFormer多任务预测器")
    parser.add_argument("--config", required=True, help="配置文件路径")
    parser.add_argument("--weights", required=True, help="模型权重路径")
    parser.add_argument("--input", required=True, help="输入图片路径")
    
    args = parser.parse_args()
    
    # 初始化预测器
    predictor = DraftFormerPredictor(
        config_file=args.config,
        weights_path=args.weights,
    )
    
    # 预测
    result = predictor.predict(args.input)
    
    # 输出结果
    print("\n" + "="*60)
    print("📊 预测结果")
    print("="*60)
    
    print(f"\n🎯 检测结果: {len(result.detection.boxes)} 个目标")
    for box in result.detection.boxes:
        print(f"  - {box.class_name}: {box.confidence:.3f} at {box.xyxy}")
    
    print(f"\n🌊 分割结果:")
    water_mask = result.segmentation.get_binary_mask()
    water_ratio = water_mask.sum() / water_mask.size
    print(f"  - 水体占比: {water_ratio*100:.2f}%")
    
    print("="*60)


if __name__ == "__main__":
    main()

