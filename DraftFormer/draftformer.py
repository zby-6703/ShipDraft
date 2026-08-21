# ------------------------------------------------------------------------
# DraftFormer: Ship Draft Reading Multi-task Model
# A Detectron2-based multi-task learning framework for ship draft reading
# 
# Core Capabilities:
#   - Multi-scale object detection for draft scale digits (0-9, M)
#   - Semantic segmentation for waterline detection
#   - End-to-end detection and segmentation for draft reading
#
# Architecture Overview:
#   - Backbone: ResNet/Swin/MambaVision (configurable)
#   - Pixel Decoder: Hybrid Encoder (RT-DETR style AIFI + CCFF)
#   - Transformer Decoder: DETR-style decoder with task-specific queries
#
# Historical Note:
#   This codebase was originally derived from MaskDINO (IDEA, 2022) and 
#   Mask2Former (Facebook Research). It has been substantially restructured 
#   and extended for the ship draft reading task.
#
# Copyright (c) 2024-2025. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
# Author: ZBY
# ------------------------------------------------------------------------
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import nms

from detectron2.config import configurable
from detectron2.data import MetadataCatalog
from detectron2.modeling import META_ARCH_REGISTRY, build_backbone, build_sem_seg_head
from detectron2.modeling.backbone import Backbone
from detectron2.modeling.postprocessing import sem_seg_postprocess
from detectron2.structures import Boxes, ImageList, Instances
from detectron2.utils.memory import retry_if_cuda_oom

from .modeling.criterion import SetCriterion
from .modeling.matcher import HungarianMatcher
from .modeling.dynamic_task_balancer import build_task_balancer
from .utils import box_ops


@META_ARCH_REGISTRY.register()
class DraftFormer(nn.Module):
    """
    DraftFormer: Multi-task architecture for ship draft reading.
    
    Combines object detection (draft scale digits) and semantic segmentation
    (waterline) in a unified end-to-end framework.
    """

    @configurable
    def __init__(
        self,
        *,
        backbone: Backbone,
        sem_seg_head: nn.Module,
        criterion: nn.Module,
        num_queries: int,
        object_mask_threshold: float,
        metadata,
        size_divisibility: int,
        sem_seg_postprocess_before_inference: bool,
        pixel_mean: Tuple[float],
        pixel_std: Tuple[float],
        # inference
        semantic_on: bool,
        instance_on: bool,
        test_topk_per_image: int,
        data_loader: str,
        focus_on_box: bool = False,
        semantic_ce_loss: bool = False,
        num_detection_queries: int, # 接收检测查询数
        cfg=None,
    ):
        """
        Args:
            backbone: a backbone module, must follow detectron2's backbone interface
            sem_seg_head: a module that predicts semantic segmentation from backbone features
            criterion: a module that defines the loss
            num_queries: int, number of queries
            object_mask_threshold: float, threshold to filter query based on classification score
            metadata: dataset meta
            size_divisibility: Some backbones require the input height and width to be divisible by a
                specific integer. We can use this to override such requirement.
            sem_seg_postprocess_before_inference: whether to resize the prediction back
                to original input size before semantic segmentation inference or after.
                For high-resolution dataset like Mapillary, resizing predictions before
                inference will cause OOM error.
            pixel_mean, pixel_std: list or tuple with #channels element, representing
                the per-channel mean and std to be used to normalize the input image
            semantic_on: bool, whether to output semantic segmentation prediction
            instance_on: bool, whether to output instance segmentation prediction
            test_topk_per_image: int, instance segmentation parameter, keep topk instances per image
            semantic_ce_loss: whether use cross-entroy loss in classification
        """
        super().__init__()
        self.backbone = backbone
        self.sem_seg_head = sem_seg_head
        self.criterion = criterion
        self.num_queries = num_queries
        self.object_mask_threshold = object_mask_threshold
        self.metadata = metadata
        if size_divisibility < 0:
            # use backbone size_divisibility if not set
            size_divisibility = self.backbone.size_divisibility
        self.size_divisibility = size_divisibility
        self.sem_seg_postprocess_before_inference = sem_seg_postprocess_before_inference
        self.register_buffer("pixel_mean", torch.Tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor(pixel_std).view(-1, 1, 1), False)

        # additional args
        self.semantic_on = semantic_on
        self.instance_on = instance_on
        self.test_topk_per_image = test_topk_per_image
        self.num_detection_queries = num_detection_queries # 存储检测查询数
        self.data_loader = data_loader
        self.focus_on_box = focus_on_box
        self.semantic_ce_loss = semantic_ce_loss

        if not self.semantic_on:
            assert self.sem_seg_postprocess_before_inference

        print('criterion.weight_dict ', self.criterion.weight_dict)

        self.cfg = cfg

    @classmethod
    def from_config(cls, cfg):
        backbone = build_backbone(cfg)
        sem_seg_head = build_sem_seg_head(cfg, backbone.output_shape())

        # Loss parameters:
        deep_supervision = cfg.MODEL.DraftFormer.DEEP_SUPERVISION
        no_object_weight = cfg.MODEL.DraftFormer.NO_OBJECT_WEIGHT

        # loss weights
        class_weight = cfg.MODEL.DraftFormer.CLASS_WEIGHT
        cost_class_weight = cfg.MODEL.DraftFormer.COST_CLASS_WEIGHT
        cost_dice_weight = cfg.MODEL.DraftFormer.COST_DICE_WEIGHT
        dice_weight = cfg.MODEL.DraftFormer.DICE_WEIGHT  #
        cost_mask_weight = cfg.MODEL.DraftFormer.COST_MASK_WEIGHT  #
        mask_weight = cfg.MODEL.DraftFormer.MASK_WEIGHT
        cost_box_weight = cfg.MODEL.DraftFormer.COST_BOX_WEIGHT
        box_weight = cfg.MODEL.DraftFormer.BOX_WEIGHT  #
        cost_giou_weight = cfg.MODEL.DraftFormer.COST_GIOU_WEIGHT
        giou_weight = cfg.MODEL.DraftFormer.GIOU_WEIGHT  #
        
        # 创建两个独立的匹配器
        matcher_det = HungarianMatcher(
            cost_class=cost_class_weight,
            cost_mask=0.0,
            cost_dice=0.0,
            cost_box=cost_box_weight,
            cost_giou=cost_giou_weight,
            num_points=cfg.MODEL.DraftFormer.TRAIN_NUM_POINTS,
        )
        matcher_seg = HungarianMatcher(
            cost_class=cost_class_weight,
            cost_mask=cost_mask_weight,
            cost_dice=cost_dice_weight,
            cost_box=0.0,
            cost_giou=0.0,
            num_points=cfg.MODEL.DraftFormer.TRAIN_NUM_POINTS,
        )

        # 多任务损失权重
        weight_dict = {
            'loss_ce_det': class_weight,
            'loss_bbox_det': box_weight,
            'loss_giou_det': giou_weight,
            'loss_ce_seg': class_weight,
            'loss_mask_seg': mask_weight,
            'loss_dice_seg': dice_weight,
        }

        if deep_supervision:
            dec_layers = cfg.MODEL.DraftFormer.DEC_LAYERS
            aux_weight_dict = {}
            for i in range(dec_layers):
                for k, v in weight_dict.items():
                    aux_weight_dict.update({k + f"_{i}": v})
            weight_dict.update(aux_weight_dict)

        num_denoising = getattr(cfg.MODEL.DraftFormer, 'NUM_DENOISING', 0)
        if num_denoising > 0 and deep_supervision:
            dec_layers = cfg.MODEL.DraftFormer.DEC_LAYERS
            for i in range(dec_layers):
                weight_dict[f'loss_ce_dn_{i}'] = class_weight
                weight_dict[f'loss_bbox_dn_{i}'] = box_weight
                weight_dict[f'loss_giou_dn_{i}'] = giou_weight
        
        if cfg.MODEL.DraftFormer.BOX_LOSS:
            losses = ["labels", "masks","boxes"]
        else:
            losses = ["labels", "masks"]
        
        # 构建动态任务平衡器
        # 定义任务名称（用于损失中的关键词匹配）
        task_names = ['det', 'seg']
        
        task_balancer = build_task_balancer(cfg, task_names)
            
        # 将匹配器和任务平衡器传递给Criterion
        # building criterion
        criterion = SetCriterion(
            sem_seg_head.num_classes,
            matcher_det=matcher_det,
            matcher_seg=matcher_seg,
            weight_dict=weight_dict,
            eos_coef=no_object_weight,
            losses=losses,
            num_points=cfg.MODEL.DraftFormer.TRAIN_NUM_POINTS,
            oversample_ratio=cfg.MODEL.DraftFormer.OVERSAMPLE_RATIO,
            importance_sample_ratio=cfg.MODEL.DraftFormer.IMPORTANCE_SAMPLE_RATIO,
            # 传递多任务参数
            num_detection_queries=cfg.MODEL.DraftFormer.NUM_DETECTION_QUERIES,
            num_classes_seg=cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES_SEG,
            semantic_ce_loss=cfg.MODEL.DraftFormer.TEST.SEMANTIC_ON and cfg.MODEL.DraftFormer.SEMANTIC_CE_LOSS,
            task_balancer=task_balancer,  # 传递任务平衡器
        )

        return {
            "backbone": backbone,
            "sem_seg_head": sem_seg_head,
            "criterion": criterion,
            "num_queries": cfg.MODEL.DraftFormer.NUM_OBJECT_QUERIES,
            "object_mask_threshold": cfg.MODEL.DraftFormer.TEST.OBJECT_MASK_THRESHOLD,
            "metadata": MetadataCatalog.get(cfg.DATASETS.TRAIN[0]),
            "size_divisibility": cfg.MODEL.DraftFormer.SIZE_DIVISIBILITY,
            "sem_seg_postprocess_before_inference": (
                cfg.MODEL.DraftFormer.TEST.SEM_SEG_POSTPROCESSING_BEFORE_INFERENCE
                or cfg.MODEL.DraftFormer.TEST.INSTANCE_ON
            ),
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
            # inference
            "semantic_on": cfg.MODEL.DraftFormer.TEST.SEMANTIC_ON,
            "instance_on": cfg.MODEL.DraftFormer.TEST.INSTANCE_ON,
            "test_topk_per_image": cfg.TEST.DETECTIONS_PER_IMAGE,
            "data_loader": cfg.INPUT.DATASET_MAPPER_NAME,
            "focus_on_box": cfg.MODEL.DraftFormer.TEST.TEST_FOUCUS_ON_BOX,
            "semantic_ce_loss": cfg.MODEL.DraftFormer.TEST.SEMANTIC_ON and cfg.MODEL.DraftFormer.SEMANTIC_CE_LOSS,
            # 传递检测查询数
            "num_detection_queries": cfg.MODEL.DraftFormer.NUM_DETECTION_QUERIES,
            "cfg": cfg,
        }

    @property
    def device(self):
        return self.pixel_mean.device

    def forward(self, batched_inputs):
        """
        Args:
            batched_inputs: a list, batched outputs of :class:`DatasetMapper`.
                Each item in the list contains the inputs for one image.
                For now, each item in the list is a dict that contains:
                   * "image": Tensor, image in (C, H, W) format.
                   * "instances": per-region ground truth
                   * Other information that's included in the original dicts, such as:
                     "height", "width" (int): the output resolution of the model (may be different
                     from input resolution), used in inference.
        Returns:
            list[dict]:
                each dict has the results for one image. The dict contains the following keys:

                * "sem_seg":
                    A Tensor that represents the
                    per-pixel segmentation prediced by the head.
                    The prediction has shape KxHxW that represents the logits of
                    each class for each pixel.
        """
        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images, self.size_divisibility)

        features = self.backbone(images.tensor)

        if self.training:
            # mask classification target
            if "instances" in batched_inputs[0]:
                gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
                if 'detr' in self.data_loader:
                    targets = self.prepare_targets_detr(gt_instances, images)
                else:
                    targets = self.prepare_targets(gt_instances, images)
            else:
                targets = None
            outputs, mask_dict = self.sem_seg_head(features, targets=targets)

            image_sizes = [(x["height"], x["width"]) for x in batched_inputs]
            
            # 正常训练模式:计算检测/分割损失
            losses = self.criterion(outputs, targets, mask_dict)

            # 使用动态任务平衡
            if self.criterion.task_balancer is not None:
                balanced_losses = self.criterion.task_balancer(losses)
                
                # 记录原始损失用于 Tensorboard 展示 (可选，但推荐)
                for k, v in losses.items():
                    if "loss" in k and "raw" not in k:
                        balanced_losses[f"raw_{k}"] = v.detach()
                
                return balanced_losses
            else:
                # 如果没有平衡器，使用静态权重
                for k in list(losses.keys()):
                    if k in self.criterion.weight_dict:
                        losses[k] *= self.criterion.weight_dict[k]
                    else:
                        # remove this loss if not specified in `weight_dict`
                        losses.pop(k)
                
                return losses
        else:
            # 全新的推理逻辑
            outputs, _ = self.sem_seg_head(features)

            image_sizes = [
                (
                    x.get("height", images.tensor.shape[-2]),
                    x.get("width", images.tensor.shape[-1]),
                )
                for x in batched_inputs
            ]
            decoder_states = outputs.get("decoder_hidden_states")
            
            k = self.num_detection_queries
            num_classes_det = self.sem_seg_head.num_classes
            num_classes_seg = self.sem_seg_head.num_classes_seg

            # 检测任务的预测
            logits_det = outputs["pred_logits"][:, :k, :num_classes_det]
            masks_det = outputs["pred_masks"][:, :k, :, :]
            boxes_det = outputs["pred_boxes"][:, :k, :]

            # 分割任务的预测
            logits_seg = outputs["pred_logits"][:, k:, :num_classes_seg]
            masks_seg = outputs["pred_masks"][:, k:, :, :]

            # 上采样所有mask
            # 添加try-except处理CUDA错误，并在发生错误时清理显存
            try:
                # 检测任务的mask其实不需要（因为是dummy），但为了保持代码一致性仍然上采样
                # 如果发生CUDA错误，说明显存不足，尝试清理后重试
                masks_det = F.interpolate(
                    masks_det, size=images.tensor.shape[-2:], mode="bilinear", align_corners=False
                )
                masks_seg = F.interpolate(
                    masks_seg, size=images.tensor.shape[-2:], mode="bilinear", align_corners=False
                )
            except RuntimeError as e:
                if "CUDA" in str(e):
                    # CUDA错误，清理显存后重试
                    torch.cuda.empty_cache()
                    masks_det = F.interpolate(
                        masks_det, size=images.tensor.shape[-2:], mode="bilinear", align_corners=False
                    )
                    masks_seg = F.interpolate(
                        masks_seg, size=images.tensor.shape[-2:], mode="bilinear", align_corners=False
                    )
                else:
                    raise e
            
            del outputs
            torch.cuda.empty_cache()  # 清理显存碎片
            
            processed_results = []
            for i in range(len(batched_inputs)):
                input_per_image = batched_inputs[i]
                image_size = images.image_sizes[i]
                height = input_per_image.get("height", image_size[0])
                width = input_per_image.get("width", image_size[1])
                pad_info = input_per_image.get("resize_padding")
                
                # 统一使用 target_h/target_w（由 ResizeWithPadding 提供）
                box_height = height
                box_width = width
                if pad_info is not None:
                    box_height = pad_info["target_h"]
                    box_width = pad_info["target_w"]
                
                result = {}
                
                # 2. 处理检测任务 (Pure Object Detection - 纯目标检测)
                # 使用纯检测推理函数，只输出bbox，不输出mask
                if self.instance_on:
                    # 获取单张图片的结果
                    logits_det_per_image = logits_det[i]
                    boxes_det_per_image = boxes_det[i]
                    
                    # 后处理boxes：从 cxcywh 归一化坐标转换为 xyxy 绝对坐标
                    boxes_det_post = retry_if_cuda_oom(self.box_postprocess)(
                        boxes_det_per_image, box_height, box_width
                    )
                    
                    # 调用纯检测推理函数（不需要mask）
                    detection_r = retry_if_cuda_oom(self.detection_inference)(
                        logits_det_per_image, boxes_det_post
                    )
                    
                    # 设置正确的图像尺寸
                    detection_r._image_size = (height, width)
                    if pad_info is not None:
                        detection_r = self._restore_boxes_from_padding(
                            detection_r, pad_info, height, width
                        )
                    
                    result["instances"] = detection_r
                
                # 3. 处理分割任务 (Semantic Segmentation)
                if self.semantic_on or True:  # 强制开启以输出水体分割
                    # 获取单张图片的结果
                    logits_seg_per_image = logits_seg[i]
                    masks_seg_per_image = masks_seg[i]

                    # 处理带padding的分割mask
                    # 标准的 sem_seg_postprocess 会直接从 (H_pad, W_pad) resize到 (orig_h, orig_w)
                    # 但当使用 ResizeWithPadding 时，需要先去除 padding 再 resize
                    if pad_info is not None:
                        masks_seg_post = retry_if_cuda_oom(self._restore_segmentation_from_padding)(
                            masks_seg_per_image, pad_info, height, width
                        )
                    else:
                        # 无padding时使用标准后处理
                        masks_seg_post = retry_if_cuda_oom(sem_seg_postprocess)(
                            masks_seg_per_image, image_size, height, width
                        )
                    
                    # 调用新增的语义推理函数
                    semantic_r = retry_if_cuda_oom(self.semantic_inference_multitask)(
                        logits_seg_per_image, masks_seg_post
                    )
                    result["sem_seg"] = semantic_r

                processed_results.append(result)

            return processed_results

    def prepare_targets(self, targets, images):
        """
        准备训练目标（Ground Truth）
        
        注意：对于多任务学习：
        - 检测任务（category_id 0-8）：虽然masks是从bbox生成的矩形，但匹配时只使用 cost=["cls", "box"]，不使用mask
        - 分割任务（category_id 9）：虽然boxes是从多边形计算的粗略bbox，但匹配时只使用 cost=["cls", "mask"]，不使用box
        因此不会相互干扰，是真正的跨目标多任务学习
        """
        h_pad, w_pad = images.tensor.shape[-2:]
        new_targets = []
        for targets_per_image in targets:
            # pad gt
            h, w = targets_per_image.image_size
            image_size_xyxy = torch.as_tensor([w, h, w, h], dtype=torch.float, device=self.device)

            gt_masks = targets_per_image.gt_masks
            # 处理BitMasks对象，通过.tensor属性访问底层tensor
            if hasattr(gt_masks, 'tensor'):
                gt_masks = gt_masks.tensor
            padded_masks = torch.zeros((gt_masks.shape[0], h_pad, w_pad), dtype=gt_masks.dtype, device=gt_masks.device)
            padded_masks[:, : gt_masks.shape[1], : gt_masks.shape[2]] = gt_masks
            new_targets.append(
                {
                    "labels": targets_per_image.gt_classes,
                    "masks": padded_masks,
                    "boxes":box_ops.box_xyxy_to_cxcywh(targets_per_image.gt_boxes.tensor)/image_size_xyxy
                }
            )
        return new_targets

    def prepare_targets_detr(self, targets, images):
        h_pad, w_pad = images.tensor.shape[-2:]
        new_targets = []
        for targets_per_image in targets:
            # pad gt
            h, w = targets_per_image.image_size
            image_size_xyxy = torch.as_tensor([w, h, w, h], dtype=torch.float, device=self.device)

            gt_masks = targets_per_image.gt_masks
            # 处理BitMasks对象，通过.tensor属性访问底层tensor
            if hasattr(gt_masks, 'tensor'):
                gt_masks = gt_masks.tensor
            padded_masks = torch.zeros((gt_masks.shape[0], h_pad, w_pad), dtype=gt_masks.dtype, device=gt_masks.device)
            padded_masks[:, : gt_masks.shape[1], : gt_masks.shape[2]] = gt_masks
            new_targets.append(
                {
                    "labels": targets_per_image.gt_classes,
                    "masks": padded_masks,
                    "boxes": box_ops.box_xyxy_to_cxcywh(targets_per_image.gt_boxes.tensor) / image_size_xyxy
                }
            )
        return new_targets

    # 🔥专门用于多任务的语义分割推理函数
    def semantic_inference_multitask(self, mask_cls, mask_pred):
        """
        Generates a single semantic segmentation map from segmentation queries.
        Args:
            mask_cls: (num_seg_queries, num_seg_classes) logits
            mask_pred: (num_seg_queries, H, W) mask predictions
        Returns:
            semseg: (num_seg_classes, H, W) semantic segmentation map
        """
        # 使用sigmoid获取每个query对每个类别的分数
        scores = mask_cls.sigmoid()  # (num_seg_queries, num_seg_classes)

        # 使用mask prediction
        masks = mask_pred.sigmoid()  # (num_seg_queries, H, W)

        # 将每个query的mask与其对应的类别分数相乘
        # (num_seg_queries, num_seg_classes) @ (num_seg_queries, H, W) -> (num_seg_classes, H, W)
        semseg = torch.einsum("qc,qhw->chw", scores, masks)

        # semseg now has shape (num_seg_classes, H, W) representing the logit map for each class
        # For binary segmentation (water), it's just (1, H, W)
        return semseg

    def detection_inference(self, mask_cls, mask_box_result):
        """
        纯检测推理函数：只输出bbox，不输出mask
        这是真正的目标检测任务
        
        Args:
            mask_cls: [num_det_queries, num_det_classes] 分类logits
            mask_box_result: [num_det_queries, 4] 边界框预测 (XYXY格式，绝对坐标)
        
        Returns:
            Instances: 只包含 pred_boxes, pred_classes, scores（不包含pred_masks）
        """
        # 使用虚拟的image_size，稍后会被设置为真实值
        image_size = (100, 100)
        scores = mask_cls.sigmoid()  # [num_det_queries, num_det_classes]

        # 为每个类别创建标签
        labels = (
            torch.arange(self.sem_seg_head.num_classes, device=self.device)
            .unsqueeze(0)
            .repeat(self.num_detection_queries, 1)
            .flatten(0, 1)
        )

        flat_scores = scores.flatten(0, 1)
        topk = min(self.test_topk_per_image, flat_scores.numel())
        scores_per_image, topk_indices = flat_scores.topk(topk, sorted=True)
        labels_per_image = labels[topk_indices]
        topk_indices = topk_indices // self.sem_seg_head.num_classes

        if self.object_mask_threshold > 0:
            keep = scores_per_image > self.object_mask_threshold
            scores_per_image = scores_per_image[keep]
            labels_per_image = labels_per_image[keep]
            topk_indices = topk_indices[keep]

        mask_box_result = mask_box_result[topk_indices]

        result = Instances(image_size)
        result.pred_boxes = Boxes(mask_box_result)
        result.scores = scores_per_image
        result.pred_classes = labels_per_image

        return result
    
    def _restore_boxes_from_padding(self, instances, pad_info, orig_h, orig_w):
        """还原经过padding/缩放后的bbox到原始图像坐标系"""
        if not hasattr(instances, "pred_boxes"):
            return instances
        boxes = instances.pred_boxes.tensor
        if boxes.numel() == 0:
            return instances
        scale = pad_info.get("scale", 1.0)
        if scale == 0:
            return instances
        pad_left = pad_info.get("pad_left", 0)
        pad_top = pad_info.get("pad_top", 0)
        # 还原顺序：先去padding，再除以缩放比例
        boxes[:, 0::2] -= pad_left
        boxes[:, 1::2] -= pad_top
        boxes[:, 0::2] /= scale
        boxes[:, 1::2] /= scale
        boxes[:, 0::2].clamp_(min=0, max=orig_w)
        boxes[:, 1::2].clamp_(min=0, max=orig_h)
        return instances

    def _restore_segmentation_from_padding(self, mask_pred, pad_info, orig_h, orig_w):
        """
        还原经过padding后的分割mask到原始图像坐标系
        
        Args:
            mask_pred: 分割预测 shape (num_queries, H_pad, W_pad) 或 (C, H_pad, W_pad)
            pad_info: padding信息字典，必须包含 target_h, target_w, pad_top, pad_bottom, pad_left, pad_right
            orig_h, orig_w: 原始图像尺寸
            
        Returns:
            还原后的分割预测 shape (num_queries, orig_h, orig_w) 或 (C, orig_h, orig_w)
        """
        # 🔥 统一使用 target_h/target_w（由 ResizeWithPadding 提供）
        target_h = pad_info["target_h"]
        target_w = pad_info["target_w"]
        pad_top = pad_info.get("pad_top", 0)
        pad_bottom = pad_info.get("pad_bottom", 0)
        pad_left = pad_info.get("pad_left", 0)
        pad_right = pad_info.get("pad_right", 0)
        
        # 计算去除 padding 后的有效区域
        h_start = pad_top
        h_end = target_h - pad_bottom
        w_start = pad_left
        w_end = target_w - pad_right
        
        # 检查边界
        if h_end <= h_start or w_end <= w_start:
            # 无效的 padding 参数，回退到标准处理
            return F.interpolate(
                mask_pred.unsqueeze(0), 
                size=(orig_h, orig_w), 
                mode="bilinear", 
                align_corners=False
            )[0]
        
        # 裁剪掉 padding 区域
        # mask_pred shape: (C, H_pad, W_pad) 或 (num_queries, H_pad, W_pad)
        cropped_mask = mask_pred[:, h_start:h_end, w_start:w_end]
        
        # resize 到原始尺寸
        restored_mask = F.interpolate(
            cropped_mask.unsqueeze(0),  # (1, C, H_crop, W_crop)
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False
        )[0]  # (C, orig_h, orig_w)
        
        return restored_mask

    def box_postprocess(self, out_bbox, img_h, img_w):
        # postprocess box height and width
        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        scale_fct = torch.tensor([img_w, img_h, img_w, img_h])
        scale_fct = scale_fct.to(out_bbox)
        boxes = boxes * scale_fct
        return boxes

    @staticmethod
    def _cxcywh_to_xyxy_abs(boxes: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
        if boxes.numel() == 0:
            return boxes.new_zeros((0, 4))
        h, w = image_size
        cx, cy, bw, bh = boxes.unbind(-1)
        x1 = (cx - bw / 2) * w
        y1 = (cy - bh / 2) * h
        x2 = (cx + bw / 2) * w
        y2 = (cy + bh / 2) * h
        return torch.stack([x1, y1, x2, y2], dim=-1)


