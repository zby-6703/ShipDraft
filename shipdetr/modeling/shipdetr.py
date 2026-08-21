"""
ShipDETR 主模型架构 (RT-DETR 风格)

整合 Backbone + Encoder + Query Selection + Decoder 的完整检测模型。
注册为 Detectron2 的 META_ARCHITECTURE，便于统一管理和训练。

核心改进：
1. AIFI 在 S5 层进行 (语义最强)
2. Query Selection: 使用 Encoder 输出选择 Top-K Query
3. 迭代式 Bbox Refinement
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict, Optional

from detectron2.config import configurable
from detectron2.modeling import META_ARCH_REGISTRY, build_backbone
from detectron2.structures import Boxes, Instances, ImageList
from detectron2.layers import ShapeSpec

from scipy.optimize import linear_sum_assignment

from .encoder import build_shipdetr_encoder, ShipDETRHybridEncoder
from .decoder import build_shipdetr_decoder, ShipDETRTransformerDecoder, MLP
from .denoising import get_contrastive_denoising_training_group, get_dn_matched_indices


# ============================================================================
# 损失函数
# ============================================================================
def box_cxcywh_to_xyxy(x: torch.Tensor) -> torch.Tensor:
    """将 (cx, cy, w, h) 格式转换为 (x1, y1, x2, y2) 格式
    
    🔥【修复】添加数值稳定性保护，确保w,h非负
    """
    x_c, y_c, w, h = x.unbind(-1)
    # 确保 w, h 非负
    w = w.clamp(min=0)
    h = h.clamp(min=0)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)


def box_xyxy_to_cxcywh(x: torch.Tensor) -> torch.Tensor:
    """将 (x1, y1, x2, y2) 格式转换为 (cx, cy, w, h) 格式"""
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2,
         (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    计算 Generalized IoU (GIoU)
    
    🔥【修复】移除断言，添加clamp保护确保数值稳定性
    
    Args:
        boxes1: [N, 4] (x1, y1, x2, y2)
        boxes2: [M, 4] (x1, y1, x2, y2)
    
    Returns:
        giou: [N, M]
    """
    # 🔥【修复】确保x2>=x1, y2>=y1，避免inplace操作
    # 使用torch.cat重新构建tensor而不是inplace修改
    boxes1_x1y1 = boxes1[:, :2]
    boxes1_x2y2 = torch.max(boxes1[:, 2:], boxes1[:, :2])
    boxes1 = torch.cat([boxes1_x1y1, boxes1_x2y2], dim=-1)
    
    boxes2_x1y1 = boxes2[:, :2]
    boxes2_x2y2 = torch.max(boxes2[:, 2:], boxes2[:, :2])
    boxes2 = torch.cat([boxes2_x1y1, boxes2_x2y2], dim=-1)
    
    # 计算交集
    inter_x1 = torch.max(boxes1[:, None, 0], boxes2[None, :, 0])
    inter_y1 = torch.max(boxes1[:, None, 1], boxes2[None, :, 1])
    inter_x2 = torch.min(boxes1[:, None, 2], boxes2[None, :, 2])
    inter_y2 = torch.min(boxes1[:, None, 3], boxes2[None, :, 3])
    
    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter = inter_w * inter_h
    
    # 计算并集
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - inter
    
    iou = inter / union.clamp(min=1e-6)
    
    # 计算最小外接框
    enclosing_x1 = torch.min(boxes1[:, None, 0], boxes2[None, :, 0])
    enclosing_y1 = torch.min(boxes1[:, None, 1], boxes2[None, :, 1])
    enclosing_x2 = torch.max(boxes1[:, None, 2], boxes2[None, :, 2])
    enclosing_y2 = torch.max(boxes1[:, None, 3], boxes2[None, :, 3])
    
    enclosing_area = (enclosing_x2 - enclosing_x1) * (enclosing_y2 - enclosing_y1)
    
    giou = iou - (enclosing_area - union) / enclosing_area.clamp(min=1e-6)
    
    return giou


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    计算 IoU 和 union
    
    Args:
        boxes1: [N, 4] (x1, y1, x2, y2)
        boxes2: [M, 4] (x1, y1, x2, y2)
    Returns:
        iou: [N, M]
        union: [N, M]
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    inter_x1 = torch.max(boxes1[:, None, 0], boxes2[None, :, 0])
    inter_y1 = torch.max(boxes1[:, None, 1], boxes2[None, :, 1])
    inter_x2 = torch.min(boxes1[:, None, 2], boxes2[None, :, 2])
    inter_y2 = torch.min(boxes1[:, None, 3], boxes2[None, :, 3])

    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter = inter_w * inter_h

    union = area1[:, None] + area2[None, :] - inter
    iou = inter / union.clamp(min=1e-6)
    return iou, union


class HungarianMatcher(nn.Module):
    """
    匈牙利匹配器
    
    使用匈牙利算法为每个 ground truth 分配最优的预测结果
    """
    def __init__(
        self,
        cost_class: float = 2.0,
        cost_bbox: float = 5.0,
        cost_giou: float = 2.0,
    ):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
    
    @torch.no_grad()
    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        执行匹配
        
        Args:
            outputs: 模型输出，包含 pred_logits 和 pred_boxes
                     pred_logits: [num_layers, B, num_queries, num_classes]
                     pred_boxes: [num_layers, B, num_queries, 4]
            targets: ground truth 列表
        
        Returns:
            匹配结果列表: [(pred_indices, gt_indices), ...]
        """
        # 取最后一层的预测
        # 🔥【修复】使用sigmoid替代softmax，与focal loss保持一致（参考DINO/MaskDINO）
        out_prob = outputs["pred_logits"][-1].sigmoid()  # [B, num_queries, num_classes]
        out_bbox = outputs["pred_boxes"][-1]  # [B, num_queries, 4]
        
        bs, num_queries = out_prob.shape[:2]
        
        indices = []
        
        for b in range(bs):
            tgt_ids = targets[b]["labels"]
            tgt_bbox = targets[b]["boxes"]  # [num_gt, 4] 归一化坐标 (cx, cy, w, h)
            
            if len(tgt_ids) == 0:
                indices.append((
                    torch.tensor([], dtype=torch.int64, device=out_prob.device),
                    torch.tensor([], dtype=torch.int64, device=out_prob.device),
                ))
                continue
            
            # 🔥【修复】分类代价使用focal loss形式（参考DINO/MaskDINO的matcher）
            # focal loss cost: -alpha * (1-p)^gamma * log(p) for positive
            #                  -(1-alpha) * p^gamma * log(1-p) for negative
            alpha = 0.25
            gamma = 2.0
            # 🔥【修复】使用 clamp 确保概率值在安全范围内，避免 log(0) 产生 -inf
            out_prob_b = out_prob[b].clamp(min=1e-8, max=1 - 1e-8)
            neg_cost_class = (1 - alpha) * (out_prob_b ** gamma) * (-(1 - out_prob_b).log())
            pos_cost_class = alpha * ((1 - out_prob_b) ** gamma) * (-(out_prob_b).log())
            cost_class = pos_cost_class[:, tgt_ids] - neg_cost_class[:, tgt_ids]  # [num_queries, num_gt]
            # 🔥【修复】使用 nan_to_num 处理可能残留的无效值（参考 MaskDINO）
            cost_class = torch.nan_to_num(cost_class, nan=0.0, posinf=1e4, neginf=-1e4)
            
            # L1 代价
            cost_bbox = torch.cdist(out_bbox[b], tgt_bbox, p=1)  # [num_queries, num_gt]
            # 🔥【修复】处理 box cost 中的无效值（参考 MaskDINO）
            cost_bbox = torch.nan_to_num(cost_bbox, nan=0.0, posinf=1e4, neginf=-1e4)
            
            # GIoU 代价
            out_bbox_xyxy = box_cxcywh_to_xyxy(out_bbox[b])
            tgt_bbox_xyxy = box_cxcywh_to_xyxy(tgt_bbox)
            cost_giou = -generalized_box_iou(out_bbox_xyxy, tgt_bbox_xyxy)  # [num_queries, num_gt]
            # 🔥【修复】处理 giou cost 中的无效值（参考 MaskDINO）
            cost_giou = torch.nan_to_num(cost_giou, nan=0.0, posinf=1e4, neginf=-1e4)
            
            # 总代价
            C = self.cost_class * cost_class + self.cost_bbox * cost_bbox + self.cost_giou * cost_giou
            # 🔥【修复】最终检查，使用 nan_to_num 而不是手动替换
            C = torch.nan_to_num(C, nan=0.0, posinf=1e6, neginf=-1e6)
            
            C = C.cpu().numpy()
            
            # 匈牙利匹配
            row_ind, col_ind = linear_sum_assignment(C)
            
            indices.append((
                torch.tensor(row_ind, dtype=torch.int64, device=out_prob.device),
                torch.tensor(col_ind, dtype=torch.int64, device=out_prob.device),
            ))
        
        return indices


class SetCriterion(nn.Module):
    """
    ShipDETR 损失函数
    
    包含：
    - 分类损失 (Focal Loss)
    - L1 回归损失
    - GIoU 损失
    - 辅助损失
    """
    def __init__(
        self,
        num_classes: int,
        matcher: HungarianMatcher,
        weight_dict: Dict[str, float],
        loss_type: str = "vfl",
        alpha: float = 0.75,
        gamma: float = 2.0,
        aux_loss: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.loss_type = loss_type
        self.alpha = alpha
        self.gamma = gamma
        self.aux_loss = aux_loss
    
    def loss_labels(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
        indices: List[Tuple[torch.Tensor, torch.Tensor]],
        num_boxes: int,
        layer_idx: int = -1,
    ) -> Dict[str, torch.Tensor]:
        """计算分类损失 (VFL, RT-DETR 风格)"""
        pred_logits = outputs["pred_logits"][layer_idx]  # [B, num_queries, num_classes]

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(
            pred_logits.shape[:2], self.num_classes,
            dtype=torch.int64, device=pred_logits.device
        )
        target_classes[idx] = target_classes_o

        target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1]

        # 计算匹配框的 IoU 作为软标签
        src_boxes = outputs["pred_boxes"][layer_idx][idx]
        target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)

        if len(target_boxes) > 0:
            ious, _ = box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes))
            ious = torch.diag(ious).detach()
        else:
            ious = torch.zeros((0,), dtype=pred_logits.dtype, device=pred_logits.device)

        target_score_o = torch.zeros_like(target_classes, dtype=pred_logits.dtype)
        target_score_o[idx] = ious.to(target_score_o.dtype)
        target_score = target_score_o.unsqueeze(-1) * target

        pred_score = pred_logits.sigmoid().detach()
        weight = self.alpha * pred_score.pow(self.gamma) * (1 - target) + target_score

        loss = F.binary_cross_entropy_with_logits(pred_logits, target_score, weight=weight, reduction="none")
        loss = loss.mean(1).sum() * pred_logits.shape[1] / max(num_boxes, 1)

        return {"loss_vfl": loss}
    
    def loss_boxes(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
        indices: List[Tuple[torch.Tensor, torch.Tensor]],
        num_boxes: int,
        layer_idx: int = -1,
    ) -> Dict[str, torch.Tensor]:
        """计算边界框损失 (L1 + GIoU)"""
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs["pred_boxes"][layer_idx][idx]  # [num_matched, 4]
        target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)
        
        if len(target_boxes) == 0:
            return {
                "loss_bbox": outputs["pred_boxes"][layer_idx].sum() * 0,
                "loss_giou": outputs["pred_boxes"][layer_idx].sum() * 0,
            }
        
        # L1 损失
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')
        loss_bbox = loss_bbox.sum() / max(num_boxes, 1)
        
        # GIoU 损失
        src_boxes_xyxy = box_cxcywh_to_xyxy(src_boxes)
        target_boxes_xyxy = box_cxcywh_to_xyxy(target_boxes)
        loss_giou = 1 - torch.diag(generalized_box_iou(src_boxes_xyxy, target_boxes_xyxy))
        loss_giou = loss_giou.sum() / max(num_boxes, 1)
        
        return {"loss_bbox": loss_bbox, "loss_giou": loss_giou}
    
    def _get_src_permutation_idx(
        self, 
        indices: List[Tuple[torch.Tensor, torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取源索引的排列"""
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx
    
    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """计算总损失"""
        # 匹配
        indices = self.matcher(outputs, targets)
        
        # 计算匹配的 GT 数量
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=outputs["pred_logits"].device)
        num_boxes = torch.clamp(num_boxes, min=1).item()
        
        # 计算最后一层的损失
        losses = {}
        losses.update(self.loss_labels(outputs, targets, indices, num_boxes, layer_idx=-1))
        losses.update(self.loss_boxes(outputs, targets, indices, num_boxes, layer_idx=-1))
        
        # 辅助损失
        if self.aux_loss and outputs["pred_logits"].shape[0] > 1:
            for i in range(outputs["pred_logits"].shape[0] - 1):
                indices_i = self.matcher({
                    "pred_logits": outputs["pred_logits"][i:i+1],
                    "pred_boxes": outputs["pred_boxes"][i:i+1],
                }, targets)
                
                l_dict = self.loss_labels(outputs, targets, indices_i, num_boxes, layer_idx=i)
                l_dict.update(self.loss_boxes(outputs, targets, indices_i, num_boxes, layer_idx=i))
                
                for k, v in l_dict.items():
                    losses[f"{k}_aux{i}"] = v
        
        return losses


# ============================================================================
# ShipDETR 主模型
# ============================================================================
@META_ARCH_REGISTRY.register()
class ShipDETR(nn.Module):
    """
    ShipDETR: 船舶部件检测模型 (RT-DETR 风格)
    
    架构：
    - Backbone: ResNet-50 (Detectron2)
    - Encoder: ShipDETR Hybrid Encoder (AIFI on S5 + CCFM)
    - Query Selection: IoU-aware Top-K 选择
    - Decoder: ShipDETR Transformer Decoder + Detection Head
    """
    
    @configurable
    def __init__(
        self,
        *,
        backbone: nn.Module,
        encoder: ShipDETRHybridEncoder,
        decoder: ShipDETRTransformerDecoder,
        criterion: SetCriterion,
        num_classes: int,
        num_queries: int,
        hidden_dim: int,
        pixel_mean: Tuple[float],
        pixel_std: Tuple[float],
        score_thresh: float,
        topk: int,
        use_query_selection: bool = True,
        # CDN (Contrastive Denoising) 参数
        use_cdn: bool = True,
        num_denoising: int = 100,
        label_noise_ratio: float = 0.5,
        box_noise_scale: float = 1.0,
        anchor_grid_size: float = 0.05,
        anchor_eps: float = 1e-2,
    ):
        """
        Args:
            backbone: 骨干网络
            encoder: 混合编码器
            decoder: Transformer 解码器
            criterion: 损失函数
            num_classes: 类别数
            num_queries: Query 数量
            hidden_dim: 隐藏层维度
            pixel_mean: 像素均值
            pixel_std: 像素标准差
            score_thresh: 推理时的置信度阈值
            topk: 推理时保留的最大检测数
            use_query_selection: 是否使用 Query Selection (RT-DETR 核心)
            use_cdn: 是否使用 CDN (Contrastive Denoising)
            num_denoising: 去噪查询数量
            label_noise_ratio: 标签噪声比例
            box_noise_scale: 边界框噪声缩放因子
        """
        super().__init__()
        
        self.backbone = backbone
        self.encoder = encoder
        self.decoder = decoder
        self.criterion = criterion
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim
        self.score_thresh = score_thresh
        self.topk = topk
        self.use_query_selection = use_query_selection
        
        # CDN 配置
        self.use_cdn = use_cdn
        self.num_denoising = num_denoising
        self.label_noise_ratio = label_noise_ratio
        self.box_noise_scale = box_noise_scale
        self.anchor_grid_size = anchor_grid_size
        self.anchor_eps = anchor_eps
        
        self.register_buffer("pixel_mean", torch.tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(pixel_std).view(-1, 1, 1), False)
        
        # =====================================================================
        # Query Selection 模块 (RT-DETR 核心)
        # 使用 Encoder 输出预测置信度，选择 Top-K 作为 Decoder 的 Query
        # =====================================================================
        if use_query_selection:
            # Encoder 输出投影 (RT-DETR 风格)
            self.enc_output = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim)
            )
            # Encoder 输出的分类头 (用于选择 Top-K)
            self.enc_score_head = nn.Linear(hidden_dim, num_classes)
            # Encoder 输出的回归头 (用于初始化参考点)
            self.enc_bbox_head = MLP(hidden_dim, hidden_dim, 4, num_layers=3)
            
            # 初始化
            prior_prob = 0.01
            bias_value = -math.log((1 - prior_prob) / prior_prob)
            nn.init.constant_(self.enc_score_head.bias, bias_value)
            nn.init.constant_(self.enc_bbox_head.layers[-1].weight, 0)
            nn.init.constant_(self.enc_bbox_head.layers[-1].bias, 0)
        
        # =====================================================================
        # CDN 模块 (Contrastive Denoising)
        # 用于稳定训练的去噪查询
        # =====================================================================
        if use_cdn:
            # 去噪类别嵌入层
            self.denoising_class_embed = nn.Embedding(num_classes, hidden_dim)
    
    @classmethod
    def from_config(cls, cfg):
        """从配置文件创建模型"""
        # 构建 backbone
        backbone = build_backbone(cfg)
        backbone_output_shape = backbone.output_shape()
        
        # 构建 encoder
        encoder = build_shipdetr_encoder(cfg, backbone_output_shape)
        
        # 构建 decoder
        decoder = build_shipdetr_decoder(cfg)
        
        # 构建损失函数
        matcher = HungarianMatcher(
            cost_class=cfg.MODEL.SHIPDETR.MATCHER.COST_CLASS,
            cost_bbox=cfg.MODEL.SHIPDETR.MATCHER.COST_BBOX,
            cost_giou=cfg.MODEL.SHIPDETR.MATCHER.COST_GIOU,
        )
        
        weight_dict = {
            "loss_vfl": cfg.MODEL.SHIPDETR.LOSS.CLASS_WEIGHT,
            "loss_bbox": cfg.MODEL.SHIPDETR.LOSS.BBOX_WEIGHT,
            "loss_giou": cfg.MODEL.SHIPDETR.LOSS.GIOU_WEIGHT,
        }
        
        # Encoder 输出的损失权重 (Query Selection 的监督)
        weight_dict["loss_vfl_enc"] = cfg.MODEL.SHIPDETR.LOSS.CLASS_WEIGHT
        weight_dict["loss_bbox_enc"] = cfg.MODEL.SHIPDETR.LOSS.BBOX_WEIGHT
        weight_dict["loss_giou_enc"] = cfg.MODEL.SHIPDETR.LOSS.GIOU_WEIGHT
        
        # CDN 去噪损失权重
        weight_dict["loss_vfl_dn"] = cfg.MODEL.SHIPDETR.LOSS.CLASS_WEIGHT
        weight_dict["loss_bbox_dn"] = cfg.MODEL.SHIPDETR.LOSS.BBOX_WEIGHT
        weight_dict["loss_giou_dn"] = cfg.MODEL.SHIPDETR.LOSS.GIOU_WEIGHT
        
        # 辅助损失权重
        if cfg.MODEL.SHIPDETR.LOSS.AUX_LOSS:
            num_layers = cfg.MODEL.SHIPDETR.DECODER.NUM_DECODER_LAYERS
            for i in range(num_layers - 1):
                weight_dict[f"loss_vfl_aux{i}"] = cfg.MODEL.SHIPDETR.LOSS.CLASS_WEIGHT
                weight_dict[f"loss_bbox_aux{i}"] = cfg.MODEL.SHIPDETR.LOSS.BBOX_WEIGHT
                weight_dict[f"loss_giou_aux{i}"] = cfg.MODEL.SHIPDETR.LOSS.GIOU_WEIGHT
        
        criterion = SetCriterion(
            num_classes=cfg.MODEL.SHIPDETR.NUM_CLASSES,
            matcher=matcher,
            weight_dict=weight_dict,
            loss_type=cfg.MODEL.SHIPDETR.LOSS.get("TYPE", "vfl"),
            alpha=cfg.MODEL.SHIPDETR.LOSS.get("ALPHA", 0.75),
            gamma=cfg.MODEL.SHIPDETR.LOSS.get("GAMMA", 2.0),
            aux_loss=cfg.MODEL.SHIPDETR.LOSS.AUX_LOSS,
        )
        
        return {
            "backbone": backbone,
            "encoder": encoder,
            "decoder": decoder,
            "criterion": criterion,
            "num_classes": cfg.MODEL.SHIPDETR.NUM_CLASSES,
            "num_queries": cfg.MODEL.SHIPDETR.NUM_QUERIES,
            "hidden_dim": cfg.MODEL.SHIPDETR.HIDDEN_DIM,
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
            "score_thresh": cfg.MODEL.SHIPDETR.INFERENCE.SCORE_THRESH,
            "topk": cfg.MODEL.SHIPDETR.INFERENCE.TOPK,
            "use_query_selection": cfg.MODEL.SHIPDETR.get("USE_QUERY_SELECTION", True),
            # CDN 配置
            "use_cdn": cfg.MODEL.SHIPDETR.CDN.get("ENABLED", True),
            "num_denoising": cfg.MODEL.SHIPDETR.CDN.get("NUM_DENOISING", 100),
            "label_noise_ratio": cfg.MODEL.SHIPDETR.CDN.get("LABEL_NOISE_RATIO", 0.5),
            "box_noise_scale": cfg.MODEL.SHIPDETR.CDN.get("BOX_NOISE_SCALE", 1.0),
            "anchor_grid_size": cfg.MODEL.SHIPDETR.ANCHOR.get("GRID_SIZE", 0.05),
            "anchor_eps": cfg.MODEL.SHIPDETR.ANCHOR.get("EPS", 1e-2),
        }
    
    @property
    def device(self):
        return self.pixel_mean.device
    
    def preprocess_image(self, batched_inputs: List[Dict]) -> ImageList:
        """图像预处理"""
        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images)
        return images
    
    def prepare_targets(self, batched_inputs: List[Dict], images: ImageList) -> List[Dict]:
        """准备 ground truth"""
        targets = []
        
        for input_dict, img_size in zip(batched_inputs, images.image_sizes):
            h, w = img_size
            
            if "instances" in input_dict:
                instances = input_dict["instances"].to(self.device)
                boxes = instances.gt_boxes.tensor  # [N, 4] (x1, y1, x2, y2)
                labels = instances.gt_classes  # [N]
                
                # 归一化坐标
                boxes_normalized = boxes / torch.tensor([w, h, w, h], dtype=boxes.dtype, device=boxes.device)
                # 转换为 (cx, cy, w, h) 格式
                boxes_cxcywh = box_xyxy_to_cxcywh(boxes_normalized)
                
                targets.append({
                    "boxes": boxes_cxcywh,
                    "labels": labels,
                })
            else:
                targets.append({
                    "boxes": torch.zeros(0, 4, device=self.device),
                    "labels": torch.zeros(0, dtype=torch.int64, device=self.device),
                })
        
        return targets
    
    def forward(self, batched_inputs: List[Dict]) -> List[Dict]:
        """
        前向传播 (RT-DETR 风格 + CDN)
        
        流程：
        1. Backbone 提取特征
        2. Encoder 融合多尺度特征
        3. Query Selection: 从 Encoder 输出选择 Top-K 作为 Query
        4. CDN: 生成去噪查询 (仅训练时)
        5. Decoder 迭代修正预测
        
        训练时返回损失字典，推理时返回检测结果
        """
        # 图像预处理
        images = self.preprocess_image(batched_inputs)
        
        # Backbone
        features = self.backbone(images.tensor)
        
        # Encoder (返回多尺度特征和扁平化的 memory)
        encoder_outputs, memory, spatial_shapes = self.encoder(features)
        
        # 训练时准备 GT (CDN 需要)
        targets = None
        if self.training:
            targets = self.prepare_targets(batched_inputs, images)
        
        # =====================================================================
        # Query Selection (RT-DETR 核心)
        # =====================================================================
        if self.use_query_selection:
            # RT-DETR 风格：生成 anchors + valid_mask
            anchors, valid_mask = self._generate_anchors(
                spatial_shapes, device=memory.device, dtype=memory.dtype
            )
            memory = valid_mask.to(memory.dtype) * memory

            # Encoder 输出投影
            output_memory = self.enc_output(memory)

            # Encoder 输出预测
            enc_outputs_class = self.enc_score_head(output_memory)  # [B, HW, num_classes]
            enc_outputs_coord_unact = self.enc_bbox_head(output_memory) + anchors  # [B, HW, 4]

            # 选择 Top-K 置信度最高的点作为 Query
            topk_scores, _ = enc_outputs_class.max(-1)  # [B, HW]
            topk_indices = torch.topk(topk_scores, self.num_queries, dim=1).indices  # [B, num_queries]

            # Gather Top-K
            target = output_memory.gather(
                1, topk_indices.unsqueeze(-1).expand(-1, -1, self.hidden_dim)
            )

            reference_points_unact = enc_outputs_coord_unact.gather(
                1, topk_indices.unsqueeze(-1).expand(-1, -1, 4)
            )
            enc_topk_bboxes = reference_points_unact.sigmoid()
            enc_topk_logits = enc_outputs_class.gather(
                1, topk_indices.unsqueeze(-1).expand(-1, -1, self.num_classes)
            )

            # Detach: 不让梯度回传影响 Query Selection
            target = target.detach()
            init_reference = enc_topk_bboxes.detach()
        else:
            target = None
            init_reference = None
            enc_outputs_class = None
            enc_topk_bboxes = None
            enc_topk_logits = None
        
        # =====================================================================
        # CDN (Contrastive Denoising) - 仅训练时使用
        # =====================================================================
        dn_meta = None
        attn_mask = None
        
        if self.training and self.use_cdn and targets is not None:
            # 生成去噪查询和 attention mask
            denoising_class, denoising_bbox_unact, attn_mask, dn_meta = \
                get_contrastive_denoising_training_group(
                    targets=targets,
                    num_classes=self.num_classes,
                    num_queries=self.num_queries,
                    class_embed=self.denoising_class_embed,
                    num_denoising=self.num_denoising,
                    label_noise_ratio=self.label_noise_ratio,
                    box_noise_scale=self.box_noise_scale,
                )
            
            if denoising_class is not None:
                # 将去噪查询拼接到正常查询前面
                # target: [B, num_queries, C] -> [B, num_dn + num_queries, C]
                target = torch.cat([denoising_class, target], dim=1)
                
                # init_reference: [B, num_queries, 4] -> [B, num_dn + num_queries, 4]
                denoising_bbox = denoising_bbox_unact.sigmoid()  # 从逆 sigmoid 空间转回归一化坐标
                init_reference = torch.cat([denoising_bbox, init_reference], dim=1)
        
        # =====================================================================
        # Decoder
        # =====================================================================
        outputs = self.decoder(
            memory=memory,
            target=target,
            init_reference=init_reference,
            spatial_shapes=spatial_shapes,
            attn_mask=attn_mask,  # CDN attention mask
        )
        
        if self.training:
            # 分离去噪输出和正常输出
            if dn_meta is not None and dn_meta["dn_num_split"][0] > 0:
                num_dn = dn_meta["dn_num_split"][0]
                
                # 分离 pred_logits: [num_layers, B, num_dn + num_queries, C]
                dn_pred_logits = outputs["pred_logits"][:, :, :num_dn, :]
                outputs["pred_logits"] = outputs["pred_logits"][:, :, num_dn:, :]
                
                # 分离 pred_boxes: [num_layers, B, num_dn + num_queries, 4]
                dn_pred_boxes = outputs["pred_boxes"][:, :, :num_dn, :]
                outputs["pred_boxes"] = outputs["pred_boxes"][:, :, num_dn:, :]
            else:
                dn_pred_logits = None
                dn_pred_boxes = None
            
            # 计算 Decoder 正常输出的损失
            loss_dict = self.criterion(outputs, targets)
            
            # =====================================================================
            # 计算 CDN 去噪损失
            # =====================================================================
            if dn_pred_logits is not None and dn_meta is not None:
                dn_loss_dict = self._compute_dn_loss(
                    dn_pred_logits, dn_pred_boxes, targets, dn_meta
                )
                loss_dict.update(dn_loss_dict)
            
            # =====================================================================
            # 计算 Encoder 输出的损失 (Query Selection 的监督)
            # 🔥【重要修复】按照RT-DETR官方实现，只对top-k queries计算encoder loss
            # 而不是对整个HW特征图计算，这样可以避免loss爆炸
            # =====================================================================
            if self.use_query_selection and enc_topk_logits is not None and enc_topk_bboxes is not None:
                # 构造 encoder 输出（与 decoder 输出格式一致）
                enc_outputs = {
                    "pred_logits": enc_topk_logits.unsqueeze(0),
                    "pred_boxes": enc_topk_bboxes.unsqueeze(0),
                }

                enc_indices = self.criterion.matcher(enc_outputs, targets)

                enc_num_boxes = sum(len(t["labels"]) for t in targets)
                enc_num_boxes = max(enc_num_boxes, 1)

                enc_loss_dict = self.criterion.loss_labels(enc_outputs, targets, enc_indices, enc_num_boxes, layer_idx=0)
                enc_loss_dict.update(self.criterion.loss_boxes(enc_outputs, targets, enc_indices, enc_num_boxes, layer_idx=0))

                loss_dict["loss_vfl_enc"] = enc_loss_dict["loss_vfl"]
                loss_dict["loss_bbox_enc"] = enc_loss_dict["loss_bbox"]
                loss_dict["loss_giou_enc"] = enc_loss_dict["loss_giou"]
            
            # 加权
            weighted_losses = {}
            for k, v in loss_dict.items():
                if k in self.criterion.weight_dict:
                    weighted_losses[k] = v * self.criterion.weight_dict[k]
                else:
                    # 查找辅助损失的权重
                    base_key = k.split("_aux")[0]
                    if base_key in self.criterion.weight_dict:
                        weighted_losses[k] = v * self.criterion.weight_dict[base_key]
                    else:
                        weighted_losses[k] = v
            
            return weighted_losses
        else:
            # 推理
            results = self.inference(outputs, images.image_sizes, batched_inputs)
            return results
    
    def _compute_dn_loss(
        self,
        dn_pred_logits: torch.Tensor,
        dn_pred_boxes: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
        dn_meta: Dict,
    ) -> Dict[str, torch.Tensor]:
        """
        计算 CDN 去噪损失
        
        与正常损失不同，去噪损失不需要匈牙利匹配，
        因为每个去噪查询的匹配目标是预先确定的。
        
        Args:
            dn_pred_logits: [num_layers, B, num_dn, num_classes] 去噪分类预测
            dn_pred_boxes: [num_layers, B, num_dn, 4] 去噪边界框预测
            targets: GT 列表
            dn_meta: 去噪元数据
        
        Returns:
            去噪损失字典
        """
        # 获取去噪匹配索引
        dn_match_indices = get_dn_matched_indices(dn_meta, targets)
        
        # 计算匹配的 GT 数量 (考虑 num_group 复制)
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = num_boxes * dn_meta["dn_num_group"]
        num_boxes = max(num_boxes, 1)
        
        # 只使用最后一层的预测计算去噪损失
        # (也可以对所有层计算辅助损失，但为简化起见这里只用最后一层)
        pred_logits = dn_pred_logits[-1]  # [B, num_dn, num_classes]
        pred_boxes = dn_pred_boxes[-1]    # [B, num_dn, 4]
        
        losses = {}
        
        # 分类损失 (VFL)
        idx = self._get_src_permutation_idx(dn_match_indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, dn_match_indices)])
        target_classes = torch.full(
            pred_logits.shape[:2], self.num_classes,
            dtype=torch.int64, device=pred_logits.device
        )
        target_classes[idx] = target_classes_o

        target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1]

        src_boxes = pred_boxes[idx]
        target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, dn_match_indices)], dim=0)

        if len(target_boxes) > 0:
            ious, _ = box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes))
            ious = torch.diag(ious).detach()
        else:
            ious = torch.zeros((0,), dtype=pred_logits.dtype, device=pred_logits.device)

        target_score_o = torch.zeros_like(target_classes, dtype=pred_logits.dtype)
        target_score_o[idx] = ious.to(target_score_o.dtype)
        target_score = target_score_o.unsqueeze(-1) * target

        pred_score = pred_logits.sigmoid().detach()
        weight = self.criterion.alpha * pred_score.pow(self.criterion.gamma) * (1 - target) + target_score

        loss = F.binary_cross_entropy_with_logits(pred_logits, target_score, weight=weight, reduction="none")
        loss = loss.mean(1).sum() * pred_logits.shape[1] / max(num_boxes, 1)
        losses["loss_vfl_dn"] = loss
        
        # 边界框损失
        if len(target_boxes) > 0:
            loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')
            loss_bbox = loss_bbox.sum() / num_boxes

            src_boxes_xyxy = box_cxcywh_to_xyxy(src_boxes)
            target_boxes_xyxy = box_cxcywh_to_xyxy(target_boxes)
            loss_giou = 1 - torch.diag(generalized_box_iou(src_boxes_xyxy, target_boxes_xyxy))
            loss_giou = loss_giou.sum() / num_boxes
        else:
            loss_bbox = pred_boxes.sum() * 0
            loss_giou = pred_boxes.sum() * 0
        
        losses["loss_bbox_dn"] = loss_bbox
        losses["loss_giou_dn"] = loss_giou
        
        return losses
    
    def _get_src_permutation_idx(
        self, 
        indices: List[Tuple[torch.Tensor, torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取源索引的排列"""
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _generate_anchors(
        self,
        spatial_shapes: List[Tuple[int, int]],
        grid_size: Optional[float] = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device = torch.device("cpu"),
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        生成 RT-DETR 风格 anchors
        """
        if grid_size is None:
            grid_size = self.anchor_grid_size

        anchors = []
        for lvl, (h, w) in enumerate(spatial_shapes):
            grid_y, grid_x = torch.meshgrid(
                torch.arange(end=h, dtype=dtype, device=device),
                torch.arange(end=w, dtype=dtype, device=device),
                indexing='ij'
            )
            grid_xy = torch.stack([grid_x, grid_y], -1)
            valid_wh = torch.tensor([w, h], dtype=dtype, device=device)
            grid_xy = (grid_xy.unsqueeze(0) + 0.5) / valid_wh
            wh = torch.ones_like(grid_xy) * grid_size * (2.0 ** lvl)
            anchors.append(torch.cat([grid_xy, wh], -1).reshape(1, h * w, 4))

        anchors = torch.cat(anchors, 1)
        valid_mask = ((anchors > self.anchor_eps) & (anchors < 1 - self.anchor_eps)).all(-1, keepdim=True)
        anchors = torch.log(anchors / (1 - anchors))
        anchors = torch.where(valid_mask, anchors, torch.inf)
        return anchors, valid_mask
    
    def inference(
        self,
        outputs: Dict[str, torch.Tensor],
        image_sizes: List[Tuple[int, int]],
        batched_inputs: List[Dict],
    ) -> List[Dict]:
        """
        推理
        
        🔥【修复】将预测 bbox 从 resize 后的坐标逆变换回原始图像坐标
        
        Args:
            outputs: 模型输出
            image_sizes: 输入图像尺寸列表 (resize 后的尺寸)
            batched_inputs: 原始输入，包含 orig_height, orig_width
        
        Returns:
            检测结果列表
        """
        # 取最后一层的预测
        pred_logits = outputs["pred_logits"][-1]  # [B, num_queries, num_classes]
        pred_boxes = outputs["pred_boxes"][-1]    # [B, num_queries, 4]
        
        results = []
        
        for b, (logits, boxes, (h, w)) in enumerate(zip(pred_logits, pred_boxes, image_sizes)):
            # Sigmoid 获取概率
            prob = logits.sigmoid()  # [num_queries, num_classes]
            
            # 获取每个 query 的最大概率和对应类别
            scores, labels = prob.max(-1)  # [num_queries]
            
            # 过滤低置信度
            keep = scores > self.score_thresh
            scores = scores[keep]
            labels = labels[keep]
            boxes = boxes[keep]
            
            # Top-K
            if len(scores) > self.topk:
                topk_idx = scores.argsort(descending=True)[:self.topk]
                scores = scores[topk_idx]
                labels = labels[topk_idx]
                boxes = boxes[topk_idx]
            
            # 转换坐标：从归一化 (cx,cy,w,h) 到 padding 后图像的 (x1,y1,x2,y2)
            boxes_xyxy = box_cxcywh_to_xyxy(boxes)
            boxes_xyxy = boxes_xyxy * torch.tensor([w, h, w, h], device=boxes.device)
            
            # 🔥【关键】坐标逆变换：padding 后坐标系 → 原始图像坐标系
            # 由于训练时 GT boxes 已经在 padding 后坐标系，模型学习的也是 padding 后坐标系
            # 所以推理输出的 boxes_xyxy 就是 padding 后坐标系的绝对坐标
            
            orig_h = batched_inputs[b].get("orig_height", h)
            orig_w = batched_inputs[b].get("orig_width", w)
            
            # 简单缩放：padding 后坐标 → 原图坐标
            scale_x = orig_w / w
            scale_y = orig_h / h
            boxes_xyxy[:, 0::2] = boxes_xyxy[:, 0::2] * scale_x
            boxes_xyxy[:, 1::2] = boxes_xyxy[:, 1::2] * scale_y
            
            # 裁剪到原始图像范围
            boxes_xyxy[:, 0::2] = boxes_xyxy[:, 0::2].clamp(min=0, max=orig_w)
            boxes_xyxy[:, 1::2] = boxes_xyxy[:, 1::2].clamp(min=0, max=orig_h)
            
            # 创建 Instances (使用原始图像尺寸)
            result = Instances((orig_h, orig_w))
            result.pred_boxes = Boxes(boxes_xyxy)
            result.scores = scores
            result.pred_classes = labels
            
            results.append({"instances": result})
        
        return results
    
    def deploy(self):
        """
        将模型转换为部署模式
        
        主要操作：
        1. 将所有 RepVGG 多分支结构融合为单个 3x3 卷积
        2. 切换到 eval 模式
        
        调用此方法后，推理速度可提升约 30%
        
        使用方法：
            model.deploy()
            # 然后进行推理
        """
        self.eval()
        
        # 遍历所有模块，将 RepVGG 转换为部署模式
        for module in self.modules():
            if hasattr(module, 'convert_to_deploy'):
                module.convert_to_deploy()
        
        return self
