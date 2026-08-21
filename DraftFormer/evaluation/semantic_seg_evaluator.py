# DraftFormer/evaluation/semantic_seg_evaluator.py
"""
语义分割任务评估器 - 专门用于 water 类别的像素级分割评估
计算 IoU, mIoU, Pixel Accuracy 等指标
"""
from typing import Any, Dict, List
import numpy as np
import torch
from detectron2.evaluation import DatasetEvaluator
from detectron2.data import DatasetCatalog, MetadataCatalog

# 🔥 从数据集注册模块获取 water 类别的 category_id
from DraftFormer.data.datasets.register_ship_dataset import WATER_CATEGORY_ID


class SemanticSegEvaluator(DatasetEvaluator):
    """
    语义分割评估器：计算像素级的IoU和mIoU
    
    适用于 water 分割任务，评估模型输出的 sem_seg 与 GT 多边形 mask 之间的匹配度
    
    Metrics:
    - water_iou: water 类别的 IoU
    - water_pixel_acc: water 类别的像素准确率
    - water_precision: 精确率 (TP / (TP + FP))
    - water_recall: 召回率 (TP / (TP + FN))
    - water_f1: F1 分数
    - waterline_mavd: 水线平均绝对垂直距离（像素）
    - waterline_mavd_std: MAVD标准差
    - waterline_valid_ratio: 有效样本比例
    """

    def __init__(self, num_classes: int = 1, ignore_label: int = 255, 
                 class_names: List[str] = None, dataset_name: str = None):
        """
        Args:
            num_classes: 语义分割类别数（water = 1）
            ignore_label: 忽略的标签值
            class_names: 类别名称列表，用于输出
            dataset_name: 数据集名称，用于获取GT标注
        """
        self.num_classes = num_classes
        self.ignore_label = ignore_label
        self.class_names = class_names or ["water"]
        self.dataset_name = dataset_name
        
        # 预加载数据集标注（用于获取GT）
        self._gt_annotations = {}
        if dataset_name:
            try:
                dataset_dicts = DatasetCatalog.get(dataset_name)
                for d in dataset_dicts:
                    self._gt_annotations[d["image_id"]] = d.get("annotations", [])
                print(f"   📦 SemanticSegEvaluator: 预加载 {len(self._gt_annotations)} 张图的GT标注")
            except Exception as e:
                print(f"   ⚠️ SemanticSegEvaluator: 无法预加载GT标注: {e}")
        
        # 累积统计量
        self._intersection = np.zeros(num_classes, dtype=np.int64)
        self._union = np.zeros(num_classes, dtype=np.int64)
        self._pred_positive = np.zeros(num_classes, dtype=np.int64)  # TP + FP
        self._gt_positive = np.zeros(num_classes, dtype=np.int64)    # TP + FN
        self._correct_pixels = 0
        self._total_pixels = 0
        
        # 调试统计
        self._num_images_processed = 0
        self._num_skipped_no_semseg = 0
        self._num_skipped_no_gt = 0
        self._pred_max_val = float('-inf')
        self._pred_min_val = float('inf')
        
        # 🔥🔥【新增】水线评估相关
        self._waterline_mavds: List[float] = []  # 收集每张图片的MAVD
        self._waterline_total_samples = 0  # 总样本数
        self._waterline_valid_samples = 0  # 有效样本数

    def reset(self) -> None:
        self._intersection = np.zeros(self.num_classes, dtype=np.int64)
        self._union = np.zeros(self.num_classes, dtype=np.int64)
        self._pred_positive = np.zeros(self.num_classes, dtype=np.int64)
        self._gt_positive = np.zeros(self.num_classes, dtype=np.int64)
        self._correct_pixels = 0
        self._total_pixels = 0
        # 调试统计
        self._num_images_processed = 0
        self._num_skipped_no_semseg = 0
        self._num_skipped_no_gt = 0
        self._pred_max_val = float('-inf')
        self._pred_min_val = float('inf')
        # 🔥🔥【新增】重置水线评估相关
        self._waterline_mavds.clear()
        self._waterline_total_samples = 0
        self._waterline_valid_samples = 0

    def process(
        self,
        inputs: List[Dict[str, Any]],
        outputs: List[Dict[str, Any]],
    ) -> None:
        """
        处理一个 batch 的预测结果
        
        预期:
        - outputs[i]["sem_seg"]: (num_classes, H, W) 语义分割 logit map
        - inputs[i]["instances"]: GT instances，其中包含 water 类别的多边形 mask
        """
        for input_item, output_item in zip(inputs, outputs):
            # 1. 获取预测的语义分割结果
            if "sem_seg" not in output_item:
                self._num_skipped_no_semseg += 1
                continue
            
            sem_seg_pred = output_item["sem_seg"]  # (num_classes, H, W)
            
            # 转换为二值 mask（阈值 0.5）
            if isinstance(sem_seg_pred, torch.Tensor):
                # sem_seg 是多个 query 的加权和，值范围可能 > 1
                # 使用固定阈值 0.5 进行二值化
                pred_mask = (sem_seg_pred[0] > 0.5).cpu().numpy()  # 取第一个类别 (water)
                # 记录预测统计
                self._pred_max_val = max(self._pred_max_val, sem_seg_pred[0].max().item())
                self._pred_min_val = min(self._pred_min_val, sem_seg_pred[0].min().item())
            else:
                pred_mask = (sem_seg_pred[0] > 0.5)
            
            # 2. 获取 GT mask（从 annotations 中提取 water 类别）
            gt_mask = self._extract_gt_water_mask(input_item, pred_mask.shape)
            
            if gt_mask is None:
                # 没有 GT water mask，跳过这张图
                self._num_skipped_no_gt += 1
                continue
            
            # 3. 计算统计量
            pred_binary = pred_mask.astype(bool)
            gt_binary = gt_mask.astype(bool)
            
            intersection = np.logical_and(pred_binary, gt_binary).sum()
            union = np.logical_or(pred_binary, gt_binary).sum()
            pred_positive = pred_binary.sum()
            gt_positive = gt_binary.sum()
            
            self._intersection[0] += intersection
            self._union[0] += union
            self._pred_positive[0] += pred_positive
            self._gt_positive[0] += gt_positive
            self._num_images_processed += 1
            
            # 像素准确率统计
            correct = (pred_binary == gt_binary).sum()
            total = pred_binary.size
            self._correct_pixels += correct
            self._total_pixels += total
            
            # 🔥🔥【新增】计算水线指标
            self._compute_waterline_for_image(pred_binary, gt_binary)

    def _extract_gt_water_mask(self, input_item: Dict, target_shape: tuple) -> np.ndarray:
        """
        从输入数据中提取 water 类别的 GT mask
        
        water 类别的 category_id = 9（假设 NUM_CLASSES = 9）
        
        优先使用预加载的标注（通过 image_id 查找）
        """
        import pycocotools.mask as mask_util
        
        H, W = target_shape
        orig_h = input_item.get("height", H)
        orig_w = input_item.get("width", W)
        
        # 获取标注：优先使用预加载的，否则从 input_item 获取
        annotations = None
        image_id = input_item.get("image_id")
        
        if image_id is not None and image_id in self._gt_annotations:
            annotations = self._gt_annotations[image_id]
        elif "annotations" in input_item:
            annotations = input_item["annotations"]
        
        if annotations is None or len(annotations) == 0:
            # 尝试从 instances 中提取
            return self._extract_from_instances(input_item, (H, W))
        
        # 从 annotations 中提取 water mask
        combined_mask = np.zeros((H, W), dtype=bool)
        found_water = False
        
        for anno in annotations:
            # 🔥 water 类别的 category_id 从配置中获取
            if anno.get("category_id", -1) >= WATER_CATEGORY_ID:
                found_water = True
                segmentation = anno.get("segmentation", [])
                
                if isinstance(segmentation, list) and len(segmentation) > 0:
                    # 多边形格式
                    for poly in segmentation:
                        if len(poly) >= 6:  # 至少3个点
                            try:
                                # 多边形坐标是原始图像坐标，需要缩放到 target_shape
                                if (orig_h != H) or (orig_w != W):
                                    scale_x = W / orig_w
                                    scale_y = H / orig_h
                                    scaled_poly = []
                                    for i in range(0, len(poly), 2):
                                        scaled_poly.append(poly[i] * scale_x)
                                        scaled_poly.append(poly[i+1] * scale_y)
                                    rle = mask_util.frPyObjects([scaled_poly], H, W)
                                else:
                                    rle = mask_util.frPyObjects([poly], H, W)
                                mask = mask_util.decode(rle)[:, :, 0]
                                combined_mask = np.logical_or(combined_mask, mask > 0)
                            except Exception as e:
                                pass
        
        if found_water:
            return combined_mask
        
        return None
    
    def _extract_from_instances(self, input_item: Dict, target_shape: tuple) -> np.ndarray:
        """从 instances 中提取 water mask（备用方法）"""
        H, W = target_shape
        
        if "instances" not in input_item:
            return None
            
        instances = input_item["instances"]
        
        if not hasattr(instances, "gt_classes"):
            return None
            
        gt_classes = instances.gt_classes.cpu().numpy()
        
        if not hasattr(instances, "gt_masks") or len(gt_classes) == 0:
            return None
            
        gt_masks = instances.gt_masks
        # 🔥 water 类别的 category_id 从配置中获取
        water_indices = np.where(gt_classes >= WATER_CATEGORY_ID)[0]
        
        if len(water_indices) == 0:
            return None
        
        combined_mask = np.zeros((H, W), dtype=bool)
        
        if hasattr(gt_masks, 'tensor'):
            masks_tensor = gt_masks.tensor.cpu().numpy()
            for idx in water_indices:
                mask = masks_tensor[idx]
                if mask.shape != (H, W):
                    from PIL import Image
                    mask_pil = Image.fromarray(mask.astype(np.uint8) * 255)
                    mask_pil = mask_pil.resize((W, H), Image.NEAREST)
                    mask = np.array(mask_pil) > 127
                combined_mask = np.logical_or(combined_mask, mask)
        elif hasattr(gt_masks, 'polygons'):
            import pycocotools.mask as mask_util
            for idx in water_indices:
                polygons = gt_masks.polygons[idx]
                for poly in polygons:
                    rle = mask_util.frPyObjects([poly.tolist()], H, W)
                    mask = mask_util.decode(rle)[:, :, 0]
                    combined_mask = np.logical_or(combined_mask, mask > 0)
        else:
            return None
        
        return combined_mask

    def evaluate(self) -> Dict[str, float]:
        """
        计算并返回评估指标
        """
        results = {}
        
        # IoU for each class
        for i in range(self.num_classes):
            class_name = self.class_names[i] if i < len(self.class_names) else f"class_{i}"
            
            if self._union[i] > 0:
                iou = self._intersection[i] / self._union[i]
            else:
                iou = 0.0
            
            # Precision = TP / (TP + FP)
            if self._pred_positive[i] > 0:
                precision = self._intersection[i] / self._pred_positive[i]
            else:
                precision = 0.0
            
            # Recall = TP / (TP + FN)
            if self._gt_positive[i] > 0:
                recall = self._intersection[i] / self._gt_positive[i]
            else:
                recall = 0.0
            
            # F1 Score
            if precision + recall > 0:
                f1 = 2 * precision * recall / (precision + recall)
            else:
                f1 = 0.0
            
            results[f"{class_name}_iou"] = float(iou)
            results[f"{class_name}_precision"] = float(precision)
            results[f"{class_name}_recall"] = float(recall)
            results[f"{class_name}_f1"] = float(f1)
        
        # mIoU (mean IoU across all classes)
        valid_ious = [self._intersection[i] / self._union[i] 
                      for i in range(self.num_classes) if self._union[i] > 0]
        if valid_ious:
            results["seg_mIoU"] = float(np.mean(valid_ious))
        else:
            results["seg_mIoU"] = 0.0
        
        # Pixel Accuracy
        if self._total_pixels > 0:
            results["seg_pixel_acc"] = float(self._correct_pixels / self._total_pixels)
        else:
            results["seg_pixel_acc"] = 0.0
        
        # 🔥🔥【新增】计算水线评估指标
        waterline_results = self._compute_waterline_statistics()
        results.update(waterline_results)
        
        # 输出调试信息
        print(f"\n📊 [SemanticSegEvaluator] 调试统计:")
        print(f"   - 处理图像数: {self._num_images_processed}")
        print(f"   - 跳过(无sem_seg): {self._num_skipped_no_semseg}")
        print(f"   - 跳过(无GT water): {self._num_skipped_no_gt}")
        print(f"   - 预测值范围: [{self._pred_min_val:.4f}, {self._pred_max_val:.4f}]")
        print(f"   - GT正样本总数: {self._gt_positive[0]}")
        print(f"   - 预测正样本总数: {self._pred_positive[0]}")
        print(f"   - 交集总数: {self._intersection[0]}")
        print(f"   - 并集总数: {self._union[0]}")
        if "waterline_mavd" in results:
            print(f"   - 水线MAVD: {results['waterline_mavd']:.2f} 像素")
            print(f"   - 水线有效样本比例: {results['waterline_valid_ratio']:.2%}")
        
        return results


    # ==============================================================================
    # 🔥🔥【新增】水线评估方法
    # ==============================================================================
    
    def _compute_waterline_for_image(
        self,
        pred_mask: np.ndarray,
        gt_mask: np.ndarray,
    ) -> None:
        """
        计算单张图片的水线MAVD
        
        Args:
            pred_mask: [H, W] 预测的二值mask
            gt_mask: [H, W] 真值的二值mask
        """
        self._waterline_total_samples += 1
        
        try:
            mavd, valid = self._compute_waterline_mavd(pred_mask, gt_mask)
            
            if valid:
                self._waterline_mavds.append(mavd)
                self._waterline_valid_samples += 1
        except Exception as e:
            pass  # 静默处理异常
    
    def _extract_waterline(self, mask: np.ndarray) -> tuple:
        """
        从二值mask中提取水线位置（每列最上方的水体像素）
        
        水线定义：每列中y值最小的水体像素位置（在左上角坐标系中）
        
        Args:
            mask: [H, W] 二值mask，True/1表示水体
            
        Returns:
            waterline: [W] 每列的水线位置（行索引），无效列为-1
            valid_mask: [W] 每列是否有效（是否有水体像素）
        """
        H, W = mask.shape
        waterline = np.full(W, -1, dtype=np.float32)
        valid_mask = np.zeros(W, dtype=bool)
        
        # 对每列找到最小的水体像素行索引（最上方）
        for col in range(W):
            column = mask[:, col]
            water_rows = np.where(column > 0.5)[0]
            
            if len(water_rows) > 0:
                waterline[col] = water_rows[0]  # 最上方的水体像素（y值最小）
                valid_mask[col] = True
        
        return waterline, valid_mask
    
    def _compute_waterline_mavd(
        self,
        pred_mask: np.ndarray,
        gt_mask: np.ndarray,
    ) -> tuple:
        """
        计算单张图片的MAVD (Mean Absolute Vertical Distance)
        
        MAVD = 预测水线与真值水线在每列的绝对垂直距离的平均值
        
        Args:
            pred_mask: [H, W] 预测的二值mask
            gt_mask: [H, W] 真值的二值mask
            
        Returns:
            mavd: MAVD值（像素单位），如果无效则为0
            valid: 是否有效（是否有足够的有效列）
        """
        # 提取水线
        pred_waterline, pred_valid = self._extract_waterline(pred_mask)
        gt_waterline, gt_valid = self._extract_waterline(gt_mask)
        
        # 只考虑两者都有效的列
        both_valid = pred_valid & gt_valid
        num_valid_cols = both_valid.sum()
        
        if num_valid_cols == 0:
            return 0.0, False
        
        # 计算有效列的绝对垂直距离
        valid_pred = pred_waterline[both_valid]
        valid_gt = gt_waterline[both_valid]
        
        abs_distances = np.abs(valid_pred - valid_gt)
        mavd = float(np.mean(abs_distances))
        
        return mavd, True
    
    def _compute_waterline_statistics(self) -> Dict[str, float]:
        """
        计算水线评估的统计指标
        
        Returns:
            包含 waterline_mavd, waterline_mavd_std, waterline_valid_ratio 的字典
        """
        results = {}
        
        # 计算有效样本比例
        if self._waterline_total_samples > 0:
            valid_ratio = self._waterline_valid_samples / self._waterline_total_samples
        else:
            valid_ratio = 0.0
        results["waterline_valid_ratio"] = valid_ratio
        
        # 计算MAVD统计
        if len(self._waterline_mavds) > 0:
            mavds = np.array(self._waterline_mavds)
            results["waterline_mavd"] = float(np.mean(mavds))
            results["waterline_mavd_std"] = float(np.std(mavds))
        else:
            results["waterline_mavd"] = 0.0
            results["waterline_mavd_std"] = 0.0
        
        return results
