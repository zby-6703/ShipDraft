#!/usr/bin/env python3
"""
混合多任务模型精度评估脚本

评估指标:
- mAP@0.5, mAP@0.5:0.95 (检测任务)
- mIoU (分割任务)
- MAVD (水线检测任务)
- MADDE (深度估计任务)
- 模型性能指标: 参数量、GFLOPs、FPS

使用方法:
    python scripts/evaluate_draftformer.py \
        --config-file configs/DraftFormer_HybridBackbone_HybridEncoderPixelDecoder_Dual-QuerySharedDecoder.yaml \
        --data-dir /home/zby/data/hybrid_reading \
        --output-dir ./output/DraftFormer_hybridbackbone_v2_m35+HybridEncoderPixelDecoder+decoderv3-T \
        --split test \
        --csv-output ./output/DraftFormer_hybridbackbone_v2_m35+HybridEncoderPixelDecoder+decoderv3-T/test.csv \
        --weights /home/zby/weights/DraftFormer/ablation/DraftFormer_hybridbackbone_v2_m35+HybridEncoderPixelDecoder+decoderv3-T/model_0021999.pth
"""
import os
import sys
import csv
import glob
import argparse
import time
from pathlib import Path
from tqdm import tqdm
import json
from datetime import datetime

import cv2
import numpy as np
import torch


# Detectron2 相关
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.modeling import build_model
from detectron2.data import transforms as T
from detectron2.projects.deeplab import add_deeplab_config

# DraftFormer 配置
from DraftFormer import add_draftformer_config
# 逐样本评估记录器
from utils.metrics import EvaluationRecorder
# 🔥 从数据集注册模块导入类别定义
from DraftFormer.data.datasets.register_ship_dataset import (
    FINAL_DET_CLASSES,
    FINAL_SEG_CLASSES,
    DETECTION_ID_MAP,
    YOLO_ID_TO_NAME,
    NAME_TO_FINAL_ID,
)
from DraftFormer.data.minimal_dataset_mapper import ResizeWithPadding

# 独立精度评估模块
from utils import (
    DetectionMetrics,
    SegmentationMetrics,
    WaterlineMetrics,
    DepthMetrics,
    UnifiedEvaluator,
    StructureConstrainedVesselDraftDepthEstimation,  # 深度估计器 
    BaselineDepthEstimator,  # Baseline深度估计器 (MTL-VDR论文算法)
    PerformanceMetrics,  # 性能指标评估器
)


def parse_args():
    parser = argparse.ArgumentParser(description="混合多任务模型精度评估")
    parser.add_argument(
        "--config-file",
        required=True,
        help="配置文件路径",
    )
    parser.add_argument(
        "--weights",
        required=True,
        help="模型权重路径",
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        help="数据集根目录",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=["train", "val", "test", "all"],
        help="评估的数据集分割",
    )
    parser.add_argument(
        "--output-dir",
        default="./evaluation_results",
        help="输出目录",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="是否保存预测结果",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="设备 (cuda 或 cpu)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="批大小（当前仅支持1）",
    )
    parser.add_argument(
        "--use-depth-estimator",
        action="store_true",
        default=True,
        help="使用深度估计器从检测+分割结果计算深度（当模型未启用深度估计时）",
    )
    parser.add_argument(
        "--depth-min-confidence",
        type=float,
        default=0.01,
        help="深度估计时的最小检测置信度",
    )
    parser.add_argument(
        "--measure-performance",
        action="store_true",
        default=True,
        help="是否测量模型性能指标（参数量、GFLOPs、FPS）",
    )
    parser.add_argument(
        "--fps-iterations",
        type=int,
        default=100,
        help="FPS测量的迭代次数",
    )
    parser.add_argument(
        "--skip-fps",
        action="store_true",
        help="跳过FPS测量（仅计算参数量和GFLOPs）",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="启用调试模式，打印分割输出的详细信息",
    )
    parser.add_argument(
        "--csv-output",
        type=str,
        default=None,
        help="保存主要指标摘要的CSV文件路径（追加模式，若文件为空则创建表头）",
    )
    return parser.parse_args()


def load_depth_csv(csv_path: str) -> dict:
    """加载深度标注CSV文件"""
    depth_map = {}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = str(row.get("filename", "")).strip()
            if not filename:
                continue
            value_str = row.get("true_depth", "").strip()
            if value_str == "":
                continue
            try:
                value = float(value_str)
            except ValueError:
                continue
            # 存储文件名（不含扩展名）到深度的映射
            base = os.path.splitext(filename)[0]
            depth_map[base] = value
    return depth_map


def save_metrics_to_csv(
    csv_path: str,
    primary_metrics: dict,
    eval_meta: dict,
    eval_results: dict,
    perf_evaluator=None,
):
    """
    将主要指标摘要保存到CSV文件
    
    Args:
        csv_path: CSV文件路径
        primary_metrics: 主要指标字典 (mAP@0.5, mAP@0.5:0.95, mIoU, MAVD, MADDE, MADDE_baseline)
        eval_meta: 评估元信息
        eval_results: 完整评估结果（用于获取有效样本数量）
        perf_evaluator: 性能评估器（可选）
    """
    # 定义CSV列顺序
    csv_columns = [
        'timestamp',
        'model_weights',
        'data_dir',
        'mAP@0.5',
        'mAP@0.5:0.95',
        'mIoU',
        'MAVD',
        'MADDE',
        'MADDE_valid',
        'MADDE_baseline',
        'MADDE_baseline_valid',
        'params_M',
        'total_fps',
    ]
    
    # 获取深度有效样本数量
    madde_valid = ''
    madde_baseline_valid = ''
    if 'tasks' in eval_results:
        if 'depth' in eval_results['tasks']:
            depth_info = eval_results['tasks']['depth']
            valid = depth_info.get('valid_samples', 0)
            total = depth_info.get('total_samples', 0)
            madde_valid = f"{valid}/{total}"
        if 'depth_baseline' in eval_results['tasks']:
            depth_baseline_info = eval_results['tasks']['depth_baseline']
            valid = depth_baseline_info.get('valid_samples', 0)
            total = depth_baseline_info.get('total_samples', 0)
            madde_baseline_valid = f"{valid}/{total}"
    
    # 构建行数据
    row_data = {
        'timestamp': eval_meta.get('evaluation_time', ''),
        'model_weights': eval_meta.get('model_weights', ''),
        'data_dir': eval_meta.get('data_dir', ''),
        'mAP@0.5': f"{primary_metrics.get('mAP@0.5', 0):.4f}" if 'mAP@0.5' in primary_metrics else '',
        'mAP@0.5:0.95': f"{primary_metrics.get('mAP@0.5:0.95', 0):.4f}" if 'mAP@0.5:0.95' in primary_metrics else '',
        'mIoU': f"{primary_metrics.get('mIoU', 0):.4f}" if 'mIoU' in primary_metrics else '',
        'MAVD': f"{primary_metrics.get('MAVD', 0):.2f}" if 'MAVD' in primary_metrics else '',
        'MADDE': f"{primary_metrics.get('MADDE', 0):.4f}" if 'MADDE' in primary_metrics else '',
        'MADDE_valid': madde_valid,
        'MADDE_baseline': f"{primary_metrics.get('MADDE_baseline', 0):.4f}" if 'MADDE_baseline' in primary_metrics else '',
        'MADDE_baseline_valid': madde_baseline_valid,
        'params_M': '',
        'total_fps': '',
    }
    
    # 添加性能指标
    if perf_evaluator is not None:
        if perf_evaluator.param_stats:
            row_data['params_M'] = f"{perf_evaluator.param_stats.total_params_M:.2f}"
        if perf_evaluator.fps_stats:
            row_data['total_fps'] = f"{perf_evaluator.fps_stats.total_fps:.2f}"
    
    # 检查文件是否存在且有内容
    file_exists = os.path.isfile(csv_path)
    file_has_content = False
    if file_exists:
        with open(csv_path, 'r', encoding='utf-8') as f:
            first_line = f.readline().strip()
            # 检查首行是否包含预期的列名（至少包含timestamp和mAP）
            if first_line and 'timestamp' in first_line and 'mAP' in first_line:
                file_has_content = True
    
    # 写入CSV
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=csv_columns)
        
        # 如果文件为空或不存在有效表头，写入表头
        if not file_has_content:
            writer.writeheader()
        
        # 写入数据行
        writer.writerow(row_data)
    
    print(f"主要指标已追加到CSV: {csv_path}")


def load_detection_labels(label_path: str, img_width: int, img_height: int) -> tuple:
    """
    加载YOLO格式的检测标注
    
    Returns:
        boxes: np.ndarray, shape (N, 4), [x1, y1, x2, y2]
        labels: np.ndarray, shape (N,)
    """
    boxes = []
    labels = []
    
    if not os.path.isfile(label_path):
        return np.array([]).reshape(0, 4), np.array([])
    
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            class_id, cx, cy, w, h = map(float, parts)
            class_id = int(class_id)
            
            # 跳过不在检测类别映射中的类别
            if class_id not in DETECTION_ID_MAP:
                continue
            
            # YOLO归一化坐标转绝对坐标
            x_center_abs = cx * img_width
            y_center_abs = cy * img_height
            w_abs = w * img_width
            h_abs = h * img_height
            
            x_min = x_center_abs - w_abs / 2
            y_min = y_center_abs - h_abs / 2
            x_max = x_center_abs + w_abs / 2
            y_max = y_center_abs + h_abs / 2
            
            boxes.append([x_min, y_min, x_max, y_max])
            labels.append(DETECTION_ID_MAP[class_id])
    
    if len(boxes) == 0:
        return np.array([]).reshape(0, 4), np.array([])
    
    return np.array(boxes), np.array(labels)


def load_segmentation_labels(label_path: str, img_width: int, img_height: int) -> np.ndarray:
    """
    加载分割标注并生成掩码
    
    Returns:
        mask: np.ndarray, shape (H, W), 0=背景, 1=水体
    """
    mask = np.zeros((img_height, img_width), dtype=np.uint8)
    
    if not os.path.isfile(label_path):
        return mask
    
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7 or len(parts) % 2 == 0:
                continue
            
            class_id = int(parts[0])
            if class_id != 0:  # 只处理水体类别（在分割标签中是0）
                continue
            
            coords = list(map(float, parts[1:]))
            points = []
            for i in range(0, len(coords), 2):
                x_abs = int(coords[i] * img_width)
                y_abs = int(coords[i + 1] * img_height)
                points.append([x_abs, y_abs])
            
            if len(points) >= 3:
                pts = np.array(points, dtype=np.int32)
                cv2.fillPoly(mask, [pts], 1)  # 水体类别设为1
    
    return mask


def setup_cfg(args):
    """设置配置"""
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_draftformer_config(cfg)
    cfg.merge_from_file(args.config_file)
    
    # 覆盖模型权重
    cfg.MODEL.WEIGHTS = args.weights
    cfg.MODEL.DEVICE = args.device
    
    # 确保推理设置正确
    cfg.MODEL.DraftFormer.TEST.INSTANCE_ON = True
    cfg.MODEL.DraftFormer.TEST.SEMANTIC_ON = True
    
    cfg.freeze()
    return cfg


class MultiTaskPredictor:
    """多任务预测器封装"""
    
    def __init__(self, cfg):
        self.cfg = cfg
        self.model = build_model(cfg)
        self.model.eval()
        
        # 加载权重
        checkpointer = DetectionCheckpointer(self.model)
        checkpointer.load(cfg.MODEL.WEIGHTS)
        
        self.device = torch.device(cfg.MODEL.DEVICE)
        
        # 输入变换 - 使用与训练一致的等比例缩放+padding
        # 🔥 检查训练配置以确定是否使用固定尺寸模式
        min_size_train = cfg.INPUT.MIN_SIZE_TRAIN
        min_size_test = cfg.INPUT.MIN_SIZE_TEST
        max_size_test = cfg.INPUT.MAX_SIZE_TEST
        
        # 检测矩形模式：MIN_SIZE_TRAIN 是 (width, height) 元组且两值不同
        self.use_fixed_size = False
        self.target_size_wh = None
        
        if isinstance(min_size_train, (list, tuple)) and len(min_size_train) == 2:
            if min_size_train[0] != min_size_train[1]:
                # 矩形固定尺寸模式
                self.use_fixed_size = True
                self.target_size_wh = tuple(min_size_train)  # (width, height)
                self.aug = ResizeWithPadding(self.target_size_wh, pad_value=0)
                print(f"[INFO] 使用矩形固定尺寸模式: {self.target_size_wh[0]}x{self.target_size_wh[1]} (宽x高, 等比例缩放+padding)")
            elif min_size_train[0] == max_size_test:
                # 正方形固定尺寸模式（两个相同值）
                self.use_fixed_size = True
                self.target_size_wh = (min_size_train[0], min_size_train[0])
                self.aug = ResizeWithPadding(self.target_size_wh, pad_value=0)
                print(f"[INFO] 使用正方形固定尺寸模式: {self.target_size_wh[0]}x{self.target_size_wh[1]} (等比例缩放+padding)")
        elif isinstance(min_size_train, (list, tuple)) and len(min_size_train) == 1:
            if min_size_train[0] == max_size_test:
                # 正方形固定尺寸模式
                self.use_fixed_size = True
                self.target_size_wh = (min_size_train[0], min_size_train[0])
                self.aug = ResizeWithPadding(self.target_size_wh, pad_value=0)
                print(f"[INFO] 使用正方形固定尺寸模式: {self.target_size_wh[0]}x{self.target_size_wh[1]} (等比例缩放+padding)")
        
        if not self.use_fixed_size:
            # 标准模式：使用ResizeShortestEdge
            # 需要提供两个值作为范围
            self.aug = T.ResizeShortestEdge([min_size_test, min_size_test], max_size_test)
            print(f"[INFO] 使用标准模式: ResizeShortestEdge({min_size_test}, {max_size_test})")
        
        # 类别信息
        self.num_det_classes = len(FINAL_DET_CLASSES)
        self.num_seg_classes = len(FINAL_SEG_CLASSES)
        
    def __call__(self, image: np.ndarray) -> dict:
        """
        运行推理
        
        Args:
            image: BGR格式的图像，shape (H, W, 3)
            
        Returns:
            dict: {
                'instances': Instances对象（包含检测结果）,
                'sem_seg': 语义分割结果,
                'pred_depth': 预测深度值（如果启用）,
                'depth_confidence': 深度置信度
            }
        """
        with torch.no_grad():
            height, width = image.shape[:2]
            
            # 应用变换
            transform = self.aug.get_transform(image)
            image_transformed = transform.apply_image(image)
            image_tensor = torch.as_tensor(
                image_transformed.astype("float32").transpose(2, 0, 1)
            )
            
            inputs = {
                "image": image_tensor,
                "height": height,
                "width": width,
            }
            
            # 如果使用固定尺寸模式，记录resize_padding信息
            if self.use_fixed_size:
                resize_params = self.aug.compute_resize_params(height, width)
                inputs["resize_padding"] = {
                    "scale": resize_params["scale"],
                    "pad_left": resize_params["pad_left"],
                    "pad_top": resize_params["pad_top"],
                    "pad_right": resize_params.get("pad_right", 0),
                    "pad_bottom": resize_params.get("pad_bottom", 0),
                    # 统一使用 target_h 和 target_w
                    "target_h": resize_params["target_h"],
                    "target_w": resize_params["target_w"],
                }
            
            outputs = self.model([inputs])[0]
            
            return outputs


def extract_predictions(outputs: dict, img_height: int, img_width: int, debug: bool = False) -> dict:
    """
    从模型输出中提取预测结果
    
    🔥【修复】支持 unified 模式和 full 模式的分割输出
    - unified 模式: sem_seg 是多个 query 的加权和，值范围可能 > 1
    - full 模式: sem_seg 是多个 query 的加权和，值范围可能 > 1
    
    两种模式下 sem_seg 的形状都是 (1, H, W)，表示水体概率图
    
    Returns:
        dict: {
            'boxes': np.ndarray (N, 4),
            'scores': np.ndarray (N,),
            'labels': np.ndarray (N,),
            'seg_mask': np.ndarray (H, W),
            'pred_depth': float or None
        }
    """
    result = {
        'boxes': np.array([]).reshape(0, 4),
        'scores': np.array([]),
        'labels': np.array([]),
        'seg_mask': np.zeros((img_height, img_width), dtype=np.uint8),
        'pred_depth': None,
    }
    
    # 提取检测结果
    if "instances" in outputs:
        instances = outputs["instances"]
        if len(instances) > 0:
            boxes = instances.pred_boxes.tensor.cpu().numpy()
            scores = instances.scores.cpu().numpy()
            labels = instances.pred_classes.cpu().numpy()
            
            result['boxes'] = boxes
            result['scores'] = scores
            result['labels'] = labels
    
    # 提取分割结果
    if "sem_seg" in outputs:
        sem_seg = outputs["sem_seg"]  # (num_classes, H, W) 或 (1, H, W)
        if isinstance(sem_seg, torch.Tensor):
            sem_seg = sem_seg.cpu().numpy()
        
        if debug:
            print(f"[DEBUG] sem_seg shape: {sem_seg.shape}")
            print(f"[DEBUG] sem_seg min: {sem_seg.min():.4f}, max: {sem_seg.max():.4f}, mean: {sem_seg.mean():.4f}")
        
        # 🔥【修复】处理分割输出
        # sem_seg 是通过 einsum("qc,qhw->chw", scores, masks) 计算的
        # 其中 scores 是 sigmoid 后的分类分数，masks 是 sigmoid 后的 mask
        # 因此 sem_seg 的值范围是 [0, num_queries]（多个 query 的加权和）
        # 需要进行归一化或使用合适的阈值
        if sem_seg.ndim == 3:
            if sem_seg.shape[0] == 1:
                # 单通道表示水体概率图
                water_prob = sem_seg[0]
                
                # 🔥【关键修复】使用自适应阈值
                # 由于 sem_seg 是多个 query 的加权和，值可能 > 1
                # 方法1: 使用固定阈值（适用于值范围较小的情况）
                # 方法2: 使用 Otsu 自适应阈值
                # 方法3: 使用百分位数阈值
                
                max_val = water_prob.max()
                if max_val > 1.0:
                    # 值范围超过1，说明是多个query的加权和
                    # 使用相对阈值：取最大值的一定比例
                    threshold = max(0.1, max_val * 0.3)  # 至少0.1，或最大值的30%
                    if debug:
                        print(f"[DEBUG] 使用相对阈值: {threshold:.4f} (max={max_val:.4f})")
                else:
                    # 值范围在0-1之间，使用标准阈值
                    threshold = 0.5
                    if debug:
                        print(f"[DEBUG] 使用标准阈值: {threshold:.4f}")
                
                seg_mask = (water_prob > threshold).astype(np.uint8)
                
                if debug:
                    water_pixels = seg_mask.sum()
                    total_pixels = seg_mask.size
                    print(f"[DEBUG] 水体像素: {water_pixels}/{total_pixels} ({100*water_pixels/total_pixels:.2f}%)")
            else:
                # 多通道，取 argmax
                seg_mask = sem_seg.argmax(axis=0).astype(np.uint8)
        else:
            seg_mask = sem_seg.astype(np.uint8)
        
        # 确保尺寸匹配
        if seg_mask.shape != (img_height, img_width):
            seg_mask = cv2.resize(
                seg_mask.astype(np.float32),
                (img_width, img_height),
                interpolation=cv2.INTER_NEAREST
            ).astype(np.uint8)
        
        result['seg_mask'] = seg_mask
    
    # 提取深度预测
    if "pred_depth" in outputs:
        result['pred_depth'] = outputs["pred_depth"]
    
    return result


def main():
    args = parse_args()
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 设置配置
    print("=" * 60)
    print("混合多任务模型精度评估")
    print("=" * 60)
    print(f"配置文件: {args.config_file}")
    print(f"模型权重: {args.weights}")
    print(f"数据目录: {args.data_dir}")
    print(f"评估分割: {args.split}")
    print(f"输出目录: {args.output_dir}")
    print("=" * 60)
    
    cfg = setup_cfg(args)
    
    # 初始化预测器
    print("\n正在加载模型...")
    predictor = MultiTaskPredictor(cfg)
    print("模型加载完成！")
    
    # 数据路径
    image_dir = os.path.join(args.data_dir, "images", args.split)
    detect_label_dir = os.path.join(args.data_dir, "detect_labels", args.split)
    segment_label_dir = os.path.join(args.data_dir, "segment_labels", args.split)
    depth_csv_path = os.path.join(args.data_dir, f"{args.split}_draft_values.csv")
    
    # 获取图像列表（提前获取，用于性能测量）
    image_paths_jpg = glob.glob(os.path.join(image_dir, "*.jpg"))
    image_paths_png = glob.glob(os.path.join(image_dir, "*.png"))
    image_paths = sorted(image_paths_jpg + image_paths_png)
    print(f"找到 {len(image_paths)} 张测试图像")
    
    # 初始化深度估计器（提前初始化，用于性能测量）
    depth_estimator = None
    baseline_depth_estimator = None
    if args.use_depth_estimator:
        print("\n初始化深度估计器...")
        # Ours: Global Grid Matching
        depth_estimator = StructureConstrainedVesselDraftDepthEstimation(
            class_names=FINAL_DET_CLASSES,  # ['0', '1', '2', '3', '4', '6', '8', 'M', '5']
            water_class_id=1,  # 分割掩码中水体的类别ID
            min_confidence=args.depth_min_confidence,
        )
        print("  - Ours (Global Grid Matching) 初始化完成")
        
        # Baseline: MTL-VDR论文算法
        baseline_depth_estimator = BaselineDepthEstimator(
            class_names=FINAL_DET_CLASSES,  # ['0', '1', '2', '3', '4', '6', '8', 'M', '5']
            water_class_id=1,
            min_confidence=args.depth_min_confidence,
        )
        print("  - Baseline (MTL-VDR) 初始化完成")
        print("深度估计器初始化完成！")
    
    # ==================== 模型性能指标计算 ====================
    perf_evaluator = None
    if args.measure_performance:
        print("\n" + "=" * 60)
        print("正在计算模型性能指标...")
        print("=" * 60)
        
        # 读取第一张图像用于FPS测量
        test_image = None
        if len(image_paths) > 0 and not args.skip_fps:
            test_image = cv2.imread(image_paths[0])
            if test_image is None:
                print("警告: 无法读取测试图像，将跳过FPS测量")
        
        # 创建性能评估器
        perf_evaluator = PerformanceMetrics(device=args.device)
        
        # 计算参数量
        perf_evaluator.count_parameters(predictor.model)
        
        # 计算GFLOPs (对于Detectron2模型可能会失败)
        min_size = cfg.INPUT.MIN_SIZE_TEST
        input_size = (3, min_size, min_size)
        perf_evaluator.calculate_flops(predictor.model, input_size)
        
        # 测量FPS（三种：模型推理、后处理、总体）
        if test_image is not None and not args.skip_fps:
            # 定义推理函数
            def inference_fn(image):
                outputs = predictor(image)
                preds = extract_predictions(outputs, image.shape[0], image.shape[1])
                return {'outputs': outputs, 'preds': preds}
            
            # 定义后处理函数（深度估计）
            def postprocess_fn(result):
                preds = result['preds']
                if depth_estimator is not None:
                    try:
                        depth = depth_estimator.estimate(
                            det_boxes=preds['boxes'],
                            det_labels=preds['labels'],
                            det_scores=preds['scores'],
                            seg_mask=preds['seg_mask'],
                        )
                        return depth
                    except:
                        return None
                return None
            
            perf_evaluator.measure_fps(
                inference_fn=inference_fn,
                test_input=test_image,
                postprocess_fn=postprocess_fn,
                num_warmup=10,
                num_iterations=args.fps_iterations,
            )
        
        # 打印性能指标
        print("\n" + perf_evaluator.summary())
    
    # ==================== 加载标注数据 ====================
    # 加载深度标注
    print(f"\n正在加载深度标注: {depth_csv_path}")
    depth_map = load_depth_csv(depth_csv_path)
    print(f"加载了 {len(depth_map)} 个深度标注")
    
    # 初始化统一评估器（包含双深度算法评估）
    tasks = ['detection', 'segmentation', 'waterline', 'depth']
    if args.use_depth_estimator:
        tasks.append('depth_baseline')  # 同时评估Baseline算法
    
    evaluator = UnifiedEvaluator(
        tasks=tasks,
        detection_config={
            'num_classes': len(FINAL_DET_CLASSES),
            'class_names': FINAL_DET_CLASSES,
        },
        segmentation_config={
            'num_classes': 2,  # 背景 + 水体
            'class_names': ['background', 'water'],
        },
        waterline_config={
            'water_class_id': 1,  # 水体类别ID
        },
        depth_config={
            'epsilon_list': [0.05, 0.1, 0.2, 0.5],
        },
    )
    
    # 🔥 初始化逐样本评估记录器
    # 从配置文件名推断模型名称
    _cfg_stem = os.path.splitext(os.path.basename(args.config_file))[0]
    recorder = EvaluationRecorder(
        model_name=_cfg_stem,
        output_dir=str(output_dir),
        enabled=True,
    )
    
    # 存储预测结果（可选）
    all_predictions = []
    
    # 评估循环
    print("\n开始评估...")
    for idx, image_path in enumerate(tqdm(image_paths, desc="评估进度")):
        filename = os.path.basename(image_path)
        filename_no_ext = os.path.splitext(filename)[0]
        
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            print(f"警告: 无法读取图像 {image_path}")
            continue
        
        img_height, img_width = image.shape[:2]
        
        # 加载真值标注
        detect_label_path = os.path.join(detect_label_dir, f"{filename_no_ext}.txt")
        segment_label_path = os.path.join(segment_label_dir, f"{filename_no_ext}.txt")
        
        gt_boxes, gt_labels = load_detection_labels(detect_label_path, img_width, img_height)
        gt_seg_mask = load_segmentation_labels(segment_label_path, img_width, img_height)
        gt_depth = depth_map.get(filename_no_ext, None)
        
        # 运行推理
        outputs = predictor(image)
        
        # 提取预测结果
        # 🔥【修复】添加调试模式支持，仅在前几张图像打印调试信息
        debug_this_image = args.debug and idx < 3
        preds = extract_predictions(outputs, img_height, img_width, debug=debug_this_image)
        
        if debug_this_image:
            print(f"[DEBUG] 图像 {filename}: 检测到 {len(preds['boxes'])} 个目标, 水体像素占比 {100*preds['seg_mask'].sum()/preds['seg_mask'].size:.2f}%")
        
        # ==================== Ours: Global Grid Matching ====================
        pred_depth = preds['pred_depth']
        depth_valid = True
        depth_failure_reason = None
        
        if pred_depth is None and depth_estimator is not None:
            try:
                # 使用深度估计器从检测和分割结果计算深度（获取详细信息）
                result = depth_estimator.estimate_with_details(
                    det_boxes=preds['boxes'],
                    det_labels=preds['labels'],
                    det_scores=preds['scores'],
                    seg_mask=preds['seg_mask'],
                )
                pred_depth = result.depth
                preds['pred_depth'] = pred_depth
                
                # 如果深度为None，记录详细失败原因
                if pred_depth is None:
                    if not result.success:
                        error_msg = result.debug_info.get('msg', '') if result.debug_info else ''
                        error_detail = result.debug_info.get('error', '') if result.debug_info else ''
                        if error_msg:
                            depth_failure_reason = f"深度估计失败: {error_msg}"
                        elif error_detail:
                            depth_failure_reason = f"深度估计失败: {error_detail}"
                        elif len(result.scales) == 0:
                            depth_failure_reason = "无有效刻度（模板匹配失败）"
                        elif result.waterline_y < 0:
                            depth_failure_reason = "水线提取失败"
                        else:
                            depth_failure_reason = f"深度估计失败（水线y={result.waterline_y:.1f}, 刻度数={len(result.scales)}）"
                    else:
                        depth_failure_reason = "深度计算返回None（回归失败）"
            except Exception as e:
                depth_failure_reason = f"深度估计异常: {str(e)}"
        
        # 检查深度估计是否有效
        if pred_depth is None:
            depth_valid = False
            if depth_failure_reason is None:
                depth_failure_reason = "深度估计返回None（无检测结果）"
        
        if gt_depth is None:
            depth_valid = False
            depth_failure_reason = "无真值深度标注"
        
        # ==================== Baseline: MTL-VDR论文算法 ====================
        pred_depth_baseline = None
        depth_baseline_valid = True
        depth_baseline_failure_reason = None
        
        if baseline_depth_estimator is not None:
            try:
                result_baseline = baseline_depth_estimator.estimate_with_details(
                    det_boxes=preds['boxes'],
                    det_labels=preds['labels'],
                    det_scores=preds['scores'],
                    seg_mask=preds['seg_mask'],
                )
                pred_depth_baseline = result_baseline.depth
                
                if pred_depth_baseline is None:
                    depth_baseline_valid = False
                    if not result_baseline.success:
                        error_msg = result_baseline.debug_info.get('msg', '') if result_baseline.debug_info else ''
                        if error_msg:
                            depth_baseline_failure_reason = f"Baseline失败: {error_msg}"
                        elif result_baseline.waterline_y < 0:
                            depth_baseline_failure_reason = "水线提取失败"
                        else:
                            depth_baseline_failure_reason = f"Baseline失败（刻度数={len(result_baseline.scales)}）"
                    else:
                        depth_baseline_failure_reason = "Baseline返回None"
            except Exception as e:
                depth_baseline_valid = False
                depth_baseline_failure_reason = f"Baseline异常: {str(e)}"
        
        if gt_depth is None:
            depth_baseline_valid = False
            depth_baseline_failure_reason = "无真值深度标注"
        
        # 添加到评估器
        evaluator.add_sample(
            image_id=idx,
            filename=filename,
            # 检测数据
            pred_boxes=preds['boxes'],
            pred_scores=preds['scores'],
            pred_labels=preds['labels'],
            gt_boxes=gt_boxes,
            gt_labels=gt_labels,
            # 分割数据
            pred_mask=preds['seg_mask'],
            gt_mask=gt_seg_mask,
            # 深度数据 (Ours)
            pred_depth=pred_depth if pred_depth is not None else 0.0,
            gt_depth=gt_depth if gt_depth is not None else 0.0,
            depth_valid=depth_valid,
            depth_failure_reason=depth_failure_reason,
            # 深度数据 (Baseline)
            pred_depth_baseline=pred_depth_baseline if pred_depth_baseline is not None else 0.0,
            depth_baseline_valid=depth_baseline_valid,
            depth_baseline_failure_reason=depth_baseline_failure_reason,
        )
        
        # 🔥 逐样本记录器: 提取水线 MAVD (evaluator 内部已计算)
        _wl_mavd = None
        _wl_valid = True
        _wl_reason = ''
        if 'waterline' in evaluator.evaluators and evaluator.evaluators['waterline'].samples:
            _last_wl = evaluator.evaluators['waterline'].samples[-1]
            _wl_mavd = _last_wl.mavd if _last_wl.valid else None
            _wl_valid = _last_wl.valid
            _wl_reason = _last_wl.failure_reason or ''

        recorder.add_sample(
            image_id=idx,
            filename=filename,
            # 检测
            pred_boxes=preds['boxes'],
            pred_scores=preds['scores'],
            pred_labels=preds['labels'],
            gt_boxes=gt_boxes,
            gt_labels=gt_labels,
            # 分割
            pred_mask=preds['seg_mask'],
            gt_mask=gt_seg_mask,
            # 水线
            mavd=_wl_mavd,
            mavd_valid=_wl_valid,
            mavd_failure_reason=_wl_reason,
            # 深度 (Ours)
            pred_depth=pred_depth if pred_depth is not None else None,
            gt_depth=gt_depth,
            depth_valid=depth_valid,
            depth_failure_reason=depth_failure_reason or '',
            # 深度 (Baseline)
            pred_depth_baseline=pred_depth_baseline if pred_depth_baseline is not None else None,
            depth_baseline_valid=depth_baseline_valid,
            depth_baseline_failure_reason=depth_baseline_failure_reason or '',
        )

        # 保存预测结果（可选）
        if args.save_predictions:
            pred_record = {
                'filename': filename,
                'pred_boxes': preds['boxes'].tolist() if len(preds['boxes']) > 0 else [],
                'pred_scores': preds['scores'].tolist() if len(preds['scores']) > 0 else [],
                'pred_labels': preds['labels'].tolist() if len(preds['labels']) > 0 else [],
                'pred_depth': preds['pred_depth'],
                'pred_depth_baseline': pred_depth_baseline,  # 新增Baseline结果
                'gt_depth': gt_depth,
            }
            all_predictions.append(pred_record)
    
    # 🔥 保存逐样本记录到 CSV
    recorder_csv_path = recorder.save()
    if recorder_csv_path:
        print(f"逐样本评估记录已保存: {recorder_csv_path}")
        print(recorder.summary())

    # 计算并打印结果
    print("\n" + "=" * 60)
    print(evaluator.summary(show_top_k=5, show_failed=True))
    
    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 构建评估元信息
    eval_meta = {
        'evaluation_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'config_file': args.config_file,
        'model_weights': args.weights,
        'data_dir': args.data_dir,
        'split': args.split,
        'num_images': len(image_paths),
        'device': args.device,
        'use_depth_estimator': args.use_depth_estimator,
        'depth_min_confidence': args.depth_min_confidence,
    }
    
    # JSON格式（包含性能指标和元信息）

    json_path = output_dir / f"evaluation_results_{timestamp}.json"
    results = evaluator.compute()
    results['meta'] = eval_meta  # 添加元信息
    if perf_evaluator is not None:
        results['performance'] = perf_evaluator.compute()
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nJSON结果已保存到: {json_path}")
    
    # TXT格式（包含性能指标和元信息）
    txt_path = output_dir / f"evaluation_results_{timestamp}.txt"
    with open(txt_path, 'w', encoding='utf-8') as f:
        # 写入评估元信息
        f.write("=" * 60 + "\n")
        f.write("评估配置信息\n")
        f.write("=" * 60 + "\n")
        f.write(f"评估时间:       {eval_meta['evaluation_time']}\n")
        f.write(f"配置文件:       {eval_meta['config_file']}\n")
        f.write(f"模型权重:       {eval_meta['model_weights']}\n")
        f.write(f"数据目录:       {eval_meta['data_dir']}\n")
        f.write(f"数据分割:       {eval_meta['split']}\n")
        f.write(f"测试图像数量:   {eval_meta['num_images']}\n")
        f.write(f"设备:           {eval_meta['device']}\n")
        f.write(f"深度估计器:     {'启用' if eval_meta['use_depth_estimator'] else '禁用'}\n")
        if eval_meta['use_depth_estimator']:
            f.write(f"深度最小置信度: {eval_meta['depth_min_confidence']}\n")
        f.write("\n")
        
        # 写入评估结果
        f.write(evaluator.summary(show_top_k=5, show_failed=True))
        if perf_evaluator is not None:
            f.write("\n\n")
            f.write(perf_evaluator.summary())
    print(f"TXT结果已保存到: {txt_path}")
    
    # 保存预测结果（可选）
    if args.save_predictions and all_predictions:
        pred_path = output_dir / f"predictions_{timestamp}.json"
        with open(pred_path, 'w', encoding='utf-8') as f:
            json.dump(all_predictions, f, indent=2, ensure_ascii=False)
        print(f"预测结果已保存到: {pred_path}")
    
    # 打印主要指标摘要
    print("\n" + "=" * 60)
    print("主要指标摘要:")
    print("=" * 60)
    primary = evaluator.get_primary_metrics()
    for key, value in primary.items():
        if key == 'MAVD':
            print(f"  {key}: {value:.2f} pixels")
        elif key in ['MADDE', 'MADDE_baseline']:
            label = "MADDE (Ours)" if key == 'MADDE' else "MADDE (Baseline)"
            print(f"  {label}: {value:.4f} m")
        else:
            print(f"  {key}: {value:.4f}")
    
    # 打印性能指标摘要
    if perf_evaluator is not None and perf_evaluator.fps_stats is not None:
        fps_stats = perf_evaluator.fps_stats
        param_stats = perf_evaluator.param_stats
        flops_stats = perf_evaluator.flops_stats
        print("\n模型性能:")
        if param_stats:
            print(f"  参数量: {param_stats.total_params_M:.2f} M")
        if flops_stats and flops_stats.total_gflops > 0:
            print(f"  GFLOPs: {flops_stats.total_gflops:.2f}")
        if fps_stats:
            print(f"  模型推理 FPS: {fps_stats.model_fps:.2f} ({fps_stats.model_latency_ms:.1f}ms)")
            if fps_stats.postprocess_latency_ms > 0:
                print(f"  后处理 FPS:   {fps_stats.postprocess_fps:.2f} ({fps_stats.postprocess_latency_ms:.1f}ms)")
            print(f"  总体 FPS:     {fps_stats.total_fps:.2f} ({fps_stats.total_latency_ms:.1f}ms)")
    
    # 保存主要指标到CSV文件
    if args.csv_output:
        save_metrics_to_csv(
            csv_path=args.csv_output,
            primary_metrics=primary,
            eval_meta=eval_meta,
            eval_results=results,
            perf_evaluator=perf_evaluator,
        )
    
    print(f"\n评估完成！结果已保存到: {output_dir}")


if __name__ == "__main__":
    main()
