# ------------------------------------------------------------------------
# RT-DETR Style Transformer Decoder for DraftFormer
# Integrates advanced techniques from RT-DETRv2:
#   - IoU-aware Query Selection
#   - Contrastive Denoising Training
#   - Improved Multi-Scale Deformable Attention
#   - Iterative Bounding Box Refinement
#
# Copyright (c) 2024-2025. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
# ------------------------------------------------------------------------
import math
import copy
import logging
from typing import Optional, List, Tuple
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

from detectron2.config import configurable
from detectron2.layers import Conv2d
import fvcore.nn.weight_init as weight_init

from .draftformer_decoder import TRANSFORMER_DECODER_REGISTRY
from ...utils.utils import MLP, gen_encoder_output_proposals, inverse_sigmoid
from ...utils import box_ops


__all__ = ['DraftFormerDecoder_v2']


def bias_init_with_prob(prior_prob=0.01):
    """Initialize conv/fc bias value according to a given probability value."""
    return float(-math.log((1 - prior_prob) / prior_prob))


def get_activation(act: str, inplace: bool = True):
    """Get activation function by name."""
    if act is None:
        return nn.Identity()
    
    act = act.lower()
    if act == 'silu' or act == 'swish':
        m = nn.SiLU()
    elif act == 'relu':
        m = nn.ReLU()
    elif act == 'leaky_relu':
        m = nn.LeakyReLU()
    elif act == 'gelu':
        m = nn.GELU()
    elif act == 'hardsigmoid':
        m = nn.Hardsigmoid()
    else:
        raise RuntimeError(f'Unknown activation: {act}')
    
    if hasattr(m, 'inplace'):
        m.inplace = inplace
    return m


def gen_sineembed_for_position(pos_tensor, d_model=256):
    """Generate sine position embedding for reference points.
    
    Args:
        pos_tensor: (n_query, bs, 2/4) - reference points
        d_model: embedding dimension
    
    Returns:
        pos_embed: (n_query, bs, d_model * 2) for 2D, (n_query, bs, d_model * 4) for 4D
    """
    scale = 2 * math.pi
    dim_t = torch.arange(d_model // 2, dtype=torch.float32, device=pos_tensor.device)
    dim_t = 10000 ** (2 * (dim_t // 2) / (d_model // 2))
    
    if pos_tensor.size(-1) == 2:
        x_embed = pos_tensor[:, :, 0] * scale
        y_embed = pos_tensor[:, :, 1] * scale
        pos_x = x_embed[:, :, None] / dim_t
        pos_y = y_embed[:, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
        pos = torch.cat((pos_y, pos_x), dim=2)
    elif pos_tensor.size(-1) == 4:
        x_embed = pos_tensor[:, :, 0] * scale
        y_embed = pos_tensor[:, :, 1] * scale
        w_embed = pos_tensor[:, :, 2] * scale
        h_embed = pos_tensor[:, :, 3] * scale
        pos_x = x_embed[:, :, None] / dim_t
        pos_y = y_embed[:, :, None] / dim_t
        pos_w = w_embed[:, :, None] / dim_t
        pos_h = h_embed[:, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_w = torch.stack((pos_w[:, :, 0::2].sin(), pos_w[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_h = torch.stack((pos_h[:, :, 0::2].sin(), pos_h[:, :, 1::2].cos()), dim=3).flatten(2)
        pos = torch.cat((pos_y, pos_x, pos_w, pos_h), dim=2)
    else:
        raise ValueError(f"Unknown pos_tensor shape: {pos_tensor.size(-1)}")
    
    return pos


# =============================================================================
# Contrastive Denoising Training Module
# =============================================================================
def get_contrastive_denoising_training_group(
    targets,
    num_classes,
    num_queries,
    class_embed,
    num_denoising=100,
    label_noise_ratio=0.5,
    box_noise_scale=1.0,
):
    """Generate contrastive denoising training groups.
    
    This creates positive and negative query groups for denoising training,
    which helps the model learn to distinguish between correct and incorrect
    predictions.
    
    Args:
        targets: List of target dicts with 'labels' and 'boxes'
        num_classes: Number of object classes
        num_queries: Number of decoder queries
        class_embed: Class embedding layer
        num_denoising: Number of denoising queries
        label_noise_ratio: Ratio of label noise
        box_noise_scale: Scale of box noise
    
    Returns:
        input_query_logits: Denoising query class embeddings
        input_query_bbox_unact: Denoising query box coordinates (before sigmoid)
        attn_mask: Attention mask for denoising
        dn_meta: Metadata for denoising
    """
    if num_denoising <= 0:
        return None, None, None, None
    
    num_gts = [len(t['labels']) for t in targets]
    device = targets[0]['labels'].device
    
    max_gt_num = max(num_gts)
    if max_gt_num == 0:
        return None, None, None, None
    
    num_group = num_denoising // max_gt_num
    num_group = 1 if num_group == 0 else num_group
    
    bs = len(num_gts)
    
    # Pad GT to max_num of a batch
    input_query_class = torch.full([bs, max_gt_num], num_classes, dtype=torch.int32, device=device)
    input_query_bbox = torch.zeros([bs, max_gt_num, 4], device=device)
    pad_gt_mask = torch.zeros([bs, max_gt_num], dtype=torch.bool, device=device)
    
    for i in range(bs):
        num_gt = num_gts[i]
        if num_gt > 0:
            input_query_class[i, :num_gt] = targets[i]['labels']
            input_query_bbox[i, :num_gt] = targets[i]['boxes']
            pad_gt_mask[i, :num_gt] = 1
    
    # Each group has positive and negative queries
    input_query_class = input_query_class.tile([1, 2 * num_group])
    input_query_bbox = input_query_bbox.tile([1, 2 * num_group, 1])
    pad_gt_mask = pad_gt_mask.tile([1, 2 * num_group])
    
    # Positive and negative mask
    negative_gt_mask = torch.zeros([bs, max_gt_num * 2, 1], device=device)
    negative_gt_mask[:, max_gt_num:] = 1
    negative_gt_mask = negative_gt_mask.tile([1, num_group, 1])
    positive_gt_mask = 1 - negative_gt_mask
    
    # Contrastive denoising training positive index
    positive_gt_mask = positive_gt_mask.squeeze(-1) * pad_gt_mask
    dn_positive_idx = torch.nonzero(positive_gt_mask)[:, 1]
    dn_positive_idx = torch.split(dn_positive_idx, [n * num_group for n in num_gts])
    
    # Total denoising queries
    num_denoising = int(max_gt_num * 2 * num_group)
    
    # Add label noise
    if label_noise_ratio > 0:
        mask = torch.rand_like(input_query_class, dtype=torch.float) < (label_noise_ratio * 0.5)
        new_label = torch.randint_like(mask, 0, num_classes, dtype=input_query_class.dtype)
        input_query_class = torch.where(mask & pad_gt_mask, new_label, input_query_class)
    
    # Add box noise
    if box_noise_scale > 0:
        known_bbox = box_ops.box_cxcywh_to_xyxy(input_query_bbox)
        diff = torch.tile(input_query_bbox[..., 2:] * 0.5, [1, 1, 2]) * box_noise_scale
        rand_sign = torch.randint_like(input_query_bbox, 0, 2) * 2.0 - 1.0
        rand_part = torch.rand_like(input_query_bbox)
        rand_part = (rand_part + 1.0) * negative_gt_mask + rand_part * (1 - negative_gt_mask)
        known_bbox += (rand_sign * rand_part * diff)
        known_bbox = torch.clip(known_bbox, min=0.0, max=1.0)
        input_query_bbox = box_ops.box_xyxy_to_cxcywh(known_bbox)
        input_query_bbox_unact = inverse_sigmoid(input_query_bbox)
    
    input_query_logits = class_embed(input_query_class)
    
    # Build attention mask
    tgt_size = num_denoising + num_queries
    attn_mask = torch.full([tgt_size, tgt_size], False, dtype=torch.bool, device=device)
    
    # Match query cannot see the reconstruction
    attn_mask[num_denoising:, :num_denoising] = True
    
    # Reconstruct cannot see each other
    for i in range(num_group):
        if i == 0:
            attn_mask[max_gt_num * 2 * i: max_gt_num * 2 * (i + 1), max_gt_num * 2 * (i + 1): num_denoising] = True
        if i == num_group - 1:
            attn_mask[max_gt_num * 2 * i: max_gt_num * 2 * (i + 1), :max_gt_num * i * 2] = True
        else:
            attn_mask[max_gt_num * 2 * i: max_gt_num * 2 * (i + 1), max_gt_num * 2 * (i + 1): num_denoising] = True
            attn_mask[max_gt_num * 2 * i: max_gt_num * 2 * (i + 1), :max_gt_num * 2 * i] = True
    
    dn_meta = {
        "dn_positive_idx": dn_positive_idx,
        "dn_num_group": num_group,
        "dn_num_split": [num_denoising, num_queries]
    }
    
    return input_query_logits, input_query_bbox_unact, attn_mask, dn_meta


# =============================================================================
# RT-DETR Style Multi-Scale Deformable Attention
# =============================================================================
class RTDETRMSDeformableAttention(nn.Module):
    """Multi-Scale Deformable Attention with variable points per level.
    
    This is an improved version that supports different number of sampling
    points for different feature levels, following RT-DETRv2.
    """
    
    def __init__(
        self,
        embed_dim=256,
        num_heads=8,
        num_levels=4,
        num_points=4,
        offset_scale=0.5,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.offset_scale = offset_scale
        
        # Support variable points per level
        if isinstance(num_points, list):
            assert len(num_points) == num_levels
            num_points_list = num_points
        else:
            num_points_list = [num_points for _ in range(num_levels)]
        
        self.num_points_list = num_points_list
        
        # Scale factors for each point
        num_points_scale = [1/n for n in num_points_list for _ in range(n)]
        self.register_buffer('num_points_scale', torch.tensor(num_points_scale, dtype=torch.float32))
        
        self.total_points = num_heads * sum(num_points_list)
        
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim
        
        self.sampling_offsets = nn.Linear(embed_dim, self.total_points * 2)
        self.attention_weights = nn.Linear(embed_dim, self.total_points)
        self.value_proj = nn.Linear(embed_dim, embed_dim)
        self.output_proj = nn.Linear(embed_dim, embed_dim)
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        # Sampling offsets initialization
        init.constant_(self.sampling_offsets.weight, 0)
        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = grid_init / grid_init.abs().max(-1, keepdim=True).values
        grid_init = grid_init.reshape(self.num_heads, 1, 2).tile([1, sum(self.num_points_list), 1])
        scaling = torch.concat([torch.arange(1, n + 1) for n in self.num_points_list]).reshape(1, -1, 1)
        grid_init *= scaling
        self.sampling_offsets.bias.data[...] = grid_init.flatten()
        
        # Attention weights
        init.constant_(self.attention_weights.weight, 0)
        init.constant_(self.attention_weights.bias, 0)
        
        # Projections
        init.xavier_uniform_(self.value_proj.weight)
        init.constant_(self.value_proj.bias, 0)
        init.xavier_uniform_(self.output_proj.weight)
        init.constant_(self.output_proj.bias, 0)
    
    def forward(
        self,
        query: torch.Tensor,
        reference_points: torch.Tensor,
        value: torch.Tensor,
        value_spatial_shapes: List[Tuple[int, int]],
        value_mask: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            query: (bs, query_length, C)
            reference_points: (bs, query_length, n_levels, 2/4)
            value: (bs, value_length, C)
            value_spatial_shapes: [(H_0, W_0), (H_1, W_1), ...]
            value_mask: (bs, value_length)
        
        Returns:
            output: (bs, query_length, C)
        """
        bs, Len_q = query.shape[:2]
        Len_v = value.shape[1]
        
        value = self.value_proj(value)
        if value_mask is not None:
            value = value * value_mask.to(value.dtype).unsqueeze(-1)
        
        value = value.reshape(bs, Len_v, self.num_heads, self.head_dim)
        
        sampling_offsets = self.sampling_offsets(query)
        sampling_offsets = sampling_offsets.reshape(bs, Len_q, self.num_heads, sum(self.num_points_list), 2)
        
        attention_weights = self.attention_weights(query)
        attention_weights = attention_weights.reshape(bs, Len_q, self.num_heads, sum(self.num_points_list))
        attention_weights = F.softmax(attention_weights, dim=-1)
        
        # Compute sampling locations
        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.tensor(value_spatial_shapes, device=query.device)
            offset_normalizer = offset_normalizer.flip([1]).reshape(1, 1, 1, self.num_levels, 1, 2)
            sampling_locations = reference_points.reshape(bs, Len_q, 1, self.num_levels, 1, 2) + \
                                 sampling_offsets / offset_normalizer
        elif reference_points.shape[-1] == 4:
            num_points_scale = self.num_points_scale.to(dtype=query.dtype).unsqueeze(-1)
            offset = sampling_offsets * num_points_scale * reference_points[:, :, None, :, 2:] * self.offset_scale
            sampling_locations = reference_points[:, :, None, :, :2] + offset
        else:
            raise ValueError(f"Last dim of reference_points must be 2 or 4, got {reference_points.shape[-1]}")
        
        # Deformable attention core
        output = self._deformable_attention_core(
            value, value_spatial_shapes, sampling_locations, attention_weights
        )
        
        output = self.output_proj(output)
        return output
    
    def _deformable_attention_core(
        self,
        value: torch.Tensor,
        value_spatial_shapes: List[Tuple[int, int]],
        sampling_locations: torch.Tensor,
        attention_weights: torch.Tensor,
    ):
        """Core deformable attention computation."""
        bs, _, n_head, c = value.shape
        _, Len_q, _, _, _ = sampling_locations.shape
        
        split_shape = [h * w for h, w in value_spatial_shapes]
        value_list = value.permute(0, 2, 3, 1).flatten(0, 1).split(split_shape, dim=-1)
        
        sampling_grids = 2 * sampling_locations - 1
        sampling_grids = sampling_grids.permute(0, 2, 1, 3, 4).flatten(0, 1)
        sampling_locations_list = sampling_grids.split(self.num_points_list, dim=-2)
        
        sampling_value_list = []
        for level, (h, w) in enumerate(value_spatial_shapes):
            value_l = value_list[level].reshape(bs * n_head, c, h, w)
            sampling_grid_l = sampling_locations_list[level]
            
            sampling_value_l = F.grid_sample(
                value_l,
                sampling_grid_l,
                mode='bilinear',
                padding_mode='zeros',
                align_corners=False
            )
            sampling_value_list.append(sampling_value_l)
        
        attn_weights = attention_weights.permute(0, 2, 1, 3).reshape(bs * n_head, 1, Len_q, sum(self.num_points_list))
        weighted_sample_locs = torch.concat(sampling_value_list, dim=-1) * attn_weights
        output = weighted_sample_locs.sum(-1).reshape(bs, n_head * c, Len_q)
        
        return output.permute(0, 2, 1)


# =============================================================================
# RT-DETR Style Decoder Layer
# =============================================================================
class RTDETRDecoderLayer(nn.Module):
    """Single decoder layer with RT-DETR style attention."""
    
    def __init__(
        self,
        d_model=256,
        n_head=8,
        dim_feedforward=1024,
        dropout=0.0,
        activation='relu',
        n_levels=4,
        n_points=4,
    ):
        super().__init__()
        
        # Self attention
        self.self_attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        
        # Cross attention (deformable)
        self.cross_attn = RTDETRMSDeformableAttention(d_model, n_head, n_levels, n_points)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        
        # FFN
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = get_activation(activation)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        init.xavier_uniform_(self.linear1.weight)
        init.xavier_uniform_(self.linear2.weight)
    
    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos
    
    def forward_ffn(self, tgt):
        return self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
    
    def forward(
        self,
        target,
        reference_points,
        memory,
        memory_spatial_shapes,
        attn_mask=None,
        memory_mask=None,
        query_pos_embed=None,
    ):
        # Self attention
        q = k = self.with_pos_embed(target, query_pos_embed)
        target2, _ = self.self_attn(q, k, value=target, attn_mask=attn_mask)
        target = target + self.dropout1(target2)
        target = self.norm1(target)
        
        # Cross attention
        target2 = self.cross_attn(
            self.with_pos_embed(target, query_pos_embed),
            reference_points,
            memory,
            memory_spatial_shapes,
            memory_mask
        )
        target = target + self.dropout2(target2)
        target = self.norm2(target)
        
        # FFN
        target2 = self.forward_ffn(target)
        target = target + self.dropout4(target2)
        target = self.norm3(target)
        
        return target


# =============================================================================
# RT-DETR Style Transformer Decoder
# =============================================================================
class RTDETRTransformerDecoder(nn.Module):
    """Transformer decoder with iterative refinement.
    
    🔥🔥【关键修复】对齐 DraftFormerDecoder 的设计：
    1. 返回格式与 TransformerDecoder (deformable_decoder.py) 一致
    2. bbox refinement 只对检测 queries 进行
    3. 返回 intermediate hidden states 和 reference points 列表
    """
    
    def __init__(self, hidden_dim, decoder_layer, num_layers, eval_idx=-1, num_detection_queries=None):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx
        self.num_detection_queries = num_detection_queries
        # 🔥 bbox_embed 将由外部设置，用于迭代 bbox refinement
        self.bbox_embed = None
    
    def forward(
        self,
        target,
        ref_points_unact,
        memory,
        memory_spatial_shapes,
        query_pos_head,
        attn_mask=None,
        memory_mask=None,
        dn_num_queries=0,  # 🔥 新增：denoising queries 数量
    ):
        """
        🔥🔥【关键修复】返回格式与 DraftFormerDecoder 使用的 TransformerDecoder 一致
        
        Args:
            target: Query embeddings (bs, nq, d_model)
            ref_points_unact: Reference points before sigmoid (bs, nq, 4)
            memory: Encoder output (bs, hw, d_model)
            memory_spatial_shapes: List of (h, w) tuples
            query_pos_head: MLP for query position embedding
            attn_mask: Attention mask for denoising
            memory_mask: Memory mask
            dn_num_queries: Number of denoising queries (prepended to target)
        
        Returns:
            intermediate: List of hidden states from each layer, shape [(bs, nq, d_model), ...]
            ref_points: List of reference points from each layer, shape [(bs, nq, 4), ...]
        """
        output = target  # (bs, nq, d_model)
        bs, total_queries, _ = target.shape
        device = target.device
        
        # 初始化 reference points
        reference_points = F.sigmoid(ref_points_unact)  # (bs, nq, 4)
        
        intermediate = []
        ref_points_list = [reference_points]  # 包含初始 reference points
        
        # 🔥🔥【关键修复】计算检测 query 边界，考虑 denoising queries
        # 结构: [dn_queries (dn_num_queries)] + [det_queries (num_detection_queries)] + [seg_queries]
        # bbox refinement 应用于: dn_queries + det_queries
        if self.num_detection_queries is None:
            # 如果没有指定，对所有 queries 进行 refinement
            detection_end = total_queries
        else:
            # denoising queries + detection queries
            detection_end = dn_num_queries + self.num_detection_queries
            detection_end = min(detection_end, total_queries)
        
        for layer_id, layer in enumerate(self.layers):
            # 生成 query position embedding
            query_pos_embed = query_pos_head(reference_points)  # (bs, nq, d_model)
            
            # 准备 reference points input for cross attention
            # 扩展到 (bs, nq, num_levels, 4) 格式
            ref_points_input = reference_points.unsqueeze(2)  # (bs, nq, 1, 4)
            
            # 执行 decoder layer
            output = layer(
                output,
                ref_points_input,
                memory,
                memory_spatial_shapes,
                attn_mask,
                memory_mask,
                query_pos_embed
            )
            
            # 🔥🔥【关键】迭代 bbox refinement - 对 denoising + 检测 queries 进行
            if self.bbox_embed is not None:
                reference_before_sigmoid = inverse_sigmoid(reference_points)
                
                if detection_end > 0:
                    # 对 denoising + 检测 queries 应用 bbox head
                    delta_unsig_det = self.bbox_embed[layer_id](output[:, :detection_end, :])
                    outputs_unsig_det = delta_unsig_det + reference_before_sigmoid[:, :detection_end, :]
                    new_ref_points_det = F.sigmoid(outputs_unsig_det)
                    
                    if detection_end < total_queries:
                        # 拼接：优化后的 (dn + det) refs + 未变的分割 refs
                        new_reference_points = torch.cat(
                            [new_ref_points_det, reference_points[:, detection_end:, :]], dim=1
                        )
                    else:
                        new_reference_points = new_ref_points_det
                else:
                    new_reference_points = reference_points
                
                reference_points = new_reference_points.detach()
                ref_points_list.append(new_reference_points)
            
            intermediate.append(output)
        
        # 🔥🔥【关键修复】返回格式与 TransformerDecoder 一致
        # intermediate: list of (bs, nq, d_model)
        # ref_points_list: list of (bs, nq, 4)
        return intermediate, ref_points_list



# =============================================================================
# Main RT-DETR Style Decoder for DraftFormer
# =============================================================================
@TRANSFORMER_DECODER_REGISTRY.register()
class DraftFormerDecoder_v2(nn.Module):
    """
    DraftFormer Decoder v2 - 基于 RT-DETR 技术的改进解码器
    
    🔥🔥【关键修复】与 DraftFormerDecoder 对齐的设计：
    1. 输出格式完全一致：pred_logits, pred_masks, pred_boxes, aux_outputs
    2. forward_prediction_heads 逻辑与 DraftFormerDecoder 一致
    3. 匈牙利匹配和 loss 计算兼容
    
    RT-DETR 特有技术（保留）：
    1. IoU-aware Query Selection: 基于分类分数选择 top-k queries
    2. Contrastive Denoising Training: 正负样本对比训练
    3. 自定义 Multi-Scale Deformable Attention
    4. Iterative Bounding Box Refinement
    """
    
    @configurable
    def __init__(
        self,
        in_channels,
        mask_classification=True,
        *,
        num_classes: int,
        num_classes_seg: int = 1,
        hidden_dim: int,
        num_queries: int,
        num_detection_queries: int,
        nheads: int,
        dim_feedforward: int,
        dec_layers: int,
        mask_dim: int,
        enforce_input_project: bool,
        two_stage: bool,
        initialize_box_type: bool,
        initial_pred: bool,
        learn_tgt: bool,
        total_num_feature_levels: int = 4,
        dropout: float = 0.0,
        activation: str = 'relu',
        dec_n_points: int = 4,
        return_intermediate_dec: bool = True,
        query_dim: int = 4,
        dec_layer_share: bool = False,
        semantic_ce_loss: bool = False,
        # RT-DETR specific parameters
        num_denoising: int = 100,
        label_noise_ratio: float = 0.5,
        box_noise_scale: float = 1.0,
        learn_query_content: bool = False,
        query_select_method: str = 'default',
        eval_idx: int = -1,
    ):
        """
        Args:
            in_channels: Input feature channels
            mask_classification: Whether to perform mask classification
            num_classes: Number of detection classes
            num_classes_seg: Number of segmentation classes
            hidden_dim: Transformer hidden dimension
            num_queries: Total number of queries
            num_detection_queries: Number of queries for detection task
            nheads: Number of attention heads
            dim_feedforward: FFN dimension
            dec_layers: Number of decoder layers
            mask_dim: Mask feature dimension
            enforce_input_project: Force input projection
            two_stage: Use two-stage detection
            initialize_box_type: Box initialization type
            initial_pred: Make initial prediction
            learn_tgt: Learn target embeddings
            total_num_feature_levels: Number of feature levels
            dropout: Dropout rate
            activation: Activation function
            dec_n_points: Number of sampling points in deformable attention
            return_intermediate_dec: Return intermediate decoder outputs
            query_dim: Query dimension (2 or 4)
            dec_layer_share: Share decoder layers
            semantic_ce_loss: Use CE loss for semantic segmentation
            num_denoising: Number of denoising queries
            label_noise_ratio: Label noise ratio for denoising
            box_noise_scale: Box noise scale for denoising
            learn_query_content: Learn query content embeddings
            query_select_method: Query selection method ('default', 'one2many', 'agnostic')
            eval_idx: Evaluation layer index
        """
        super().__init__()
        
        assert mask_classification, "Only support mask classification model"
        self.mask_classification = mask_classification
        self.num_feature_levels = total_num_feature_levels
        self.initial_pred = initial_pred
        
        # Core parameters
        self.hidden_dim = hidden_dim
        self.num_heads = nheads
        self.num_layers = dec_layers
        self.two_stage = two_stage
        self.initialize_box_type = initialize_box_type
        self.total_num_feature_levels = total_num_feature_levels
        self.num_queries = num_queries
        self.num_detection_queries = num_detection_queries
        self.semantic_ce_loss = semantic_ce_loss
        self.num_classes = num_classes
        self.num_classes_seg = num_classes_seg
        self.learn_tgt = learn_tgt
        self.query_dim = query_dim
        
        # RT-DETR specific parameters
        self.num_denoising = num_denoising
        self.label_noise_ratio = label_noise_ratio
        self.box_noise_scale = box_noise_scale
        self.learn_query_content = learn_query_content
        self.query_select_method = query_select_method
        self.eval_idx = eval_idx
        
        # Input projection
        self.input_proj = nn.ModuleList()
        for _ in range(self.num_feature_levels):
            if in_channels != hidden_dim or enforce_input_project:
                self.input_proj.append(Conv2d(in_channels, hidden_dim, kernel_size=1))
                weight_init.c2_xavier_fill(self.input_proj[-1])
            else:
                self.input_proj.append(nn.Sequential())
        
        # Denoising class embedding
        if num_denoising > 0:
            self.denoising_class_embed = nn.Embedding(num_classes + 1, hidden_dim, padding_idx=num_classes)
            init.normal_(self.denoising_class_embed.weight[:-1])
        
        # Query embeddings
        if not two_stage or learn_tgt:
            self.query_feat = nn.Embedding(num_queries, hidden_dim)
        if not two_stage and initialize_box_type == 'no':
            self.query_embed = nn.Embedding(num_queries, 4)
        
        # Two-stage encoder output
        if two_stage:
            self.enc_output = nn.Sequential(OrderedDict([
                ('proj', nn.Linear(hidden_dim, hidden_dim)),
                ('norm', nn.LayerNorm(hidden_dim)),
            ]))
            
            # Encoder score head for query selection
            if query_select_method == 'agnostic':
                self.enc_score_head = nn.Linear(hidden_dim, 1)
            else:
                self.enc_score_head = nn.Linear(hidden_dim, num_classes)
            
            self.enc_bbox_head = MLP(hidden_dim, hidden_dim, 4, 3)
        
        # Query position head
        self.query_pos_head = MLP(4, 2 * hidden_dim, hidden_dim, 2)
        
        # Build decoder
        decoder_layer = RTDETRDecoderLayer(
            hidden_dim, nheads, dim_feedforward, dropout,
            activation, total_num_feature_levels, dec_n_points
        )
        # 🔥🔥【关键修复】传递 num_detection_queries 限制 bbox refinement 范围
        self.decoder = RTDETRTransformerDecoder(
            hidden_dim, decoder_layer, dec_layers, eval_idx,
            num_detection_queries=num_detection_queries
        )
        
        # Decoder norm
        self.decoder_norm = nn.LayerNorm(hidden_dim)
        
        # Classification and bbox heads
        self._build_prediction_heads(hidden_dim, num_classes, num_classes_seg, mask_dim, dec_layers)
        
        # 🔥🔥【关键修复】设置 decoder 的 bbox_embed，用于迭代 refinement
        if False:
            self.decoder.bbox_embed = self.bbox_embed_unified
        else:
            self.decoder.bbox_embed = self.bbox_embed_det
        
        self._reset_parameters()

    def _build_prediction_heads(self, hidden_dim, num_classes, num_classes_seg, mask_dim, num_layers):
        """
        🔥🔥【关键修复】与 DraftFormerDecoder 对齐的预测头设计
        
        - 分类头：class_embed_det / class_embed_seg (或 unified)
        - Mask 头：mask_embed_seg (或 unified)
        - BBox 头：bbox_embed_det (或 unified)，用于迭代 refinement
        """
        
        if False:
            # 统一模式：单一分类头
            total_classes = num_classes + num_classes_seg
            if self.semantic_ce_loss:
                self.class_embed_unified = nn.Linear(hidden_dim, total_classes + 1)
            else:
                self.class_embed_unified = nn.Linear(hidden_dim, total_classes)
            self.mask_embed_unified = MLP(hidden_dim, hidden_dim, mask_dim, 3)
            
            # 统一 bbox heads for all layers
            self.bbox_embed_unified = nn.ModuleList([
                MLP(hidden_dim, hidden_dim, 4, 3) for _ in range(num_layers)
            ])
            for module in self.bbox_embed_unified:
                nn.init.constant_(module.layers[-1].weight.data, 0)
                nn.init.constant_(module.layers[-1].bias.data, 0)
        else:
            # Full 模式：分离的检测和分割头（与 DraftFormerDecoder 一致）
            if self.semantic_ce_loss:
                self.class_embed_det = nn.Linear(hidden_dim, num_classes + 1)
                self.class_embed_seg = nn.Linear(hidden_dim, num_classes_seg + 1)
            else:
                self.class_embed_det = nn.Linear(hidden_dim, num_classes)
                self.class_embed_seg = nn.Linear(hidden_dim, num_classes_seg)
            
            # 🔥 只为分割任务创建 mask 预测头（与 DraftFormerDecoder 一致）
            self.mask_embed_seg = MLP(hidden_dim, hidden_dim, mask_dim, 3)
            
            # 检测 bbox heads（用于迭代 refinement）
            self.bbox_embed_det = nn.ModuleList([
                MLP(hidden_dim, hidden_dim, 4, 3) for _ in range(num_layers)
            ])
            for module in self.bbox_embed_det:
                nn.init.constant_(module.layers[-1].weight.data, 0)
                nn.init.constant_(module.layers[-1].bias.data, 0)
    
    def _reset_parameters(self):
        """Initialize parameters."""
        bias = bias_init_with_prob(0.01)
        
        if self.two_stage:
            init.constant_(self.enc_score_head.bias, bias)
            init.constant_(self.enc_bbox_head.layers[-1].weight, 0)
            init.constant_(self.enc_bbox_head.layers[-1].bias, 0)
        
        if self.learn_query_content and hasattr(self, 'query_feat'):
            init.xavier_uniform_(self.query_feat.weight)
        
        init.xavier_uniform_(self.query_pos_head.layers[0].weight)
        init.xavier_uniform_(self.query_pos_head.layers[1].weight)
        
        for proj in self.input_proj:
            if isinstance(proj, Conv2d):
                init.xavier_uniform_(proj.weight)
    
    @classmethod
    def from_config(cls, cfg, in_channels, mask_classification):
        ret = {}
        ret["in_channels"] = in_channels
        ret["mask_classification"] = mask_classification
        
        ret["num_classes"] = cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES
        ret["num_classes_seg"] = cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES_SEG
        ret["hidden_dim"] = cfg.MODEL.DraftFormer.HIDDEN_DIM
        ret["num_queries"] = cfg.MODEL.DraftFormer.NUM_OBJECT_QUERIES
        ret["num_detection_queries"] = cfg.MODEL.DraftFormer.NUM_DETECTION_QUERIES
        
        # Transformer parameters
        ret["nheads"] = cfg.MODEL.DraftFormer.NHEADS
        ret["dim_feedforward"] = cfg.MODEL.DraftFormer.DIM_FEEDFORWARD
        ret["dec_layers"] = cfg.MODEL.DraftFormer.DEC_LAYERS
        ret["enforce_input_project"] = cfg.MODEL.DraftFormer.ENFORCE_INPUT_PROJ
        ret["mask_dim"] = cfg.MODEL.SEM_SEG_HEAD.MASK_DIM
        ret["two_stage"] = cfg.MODEL.DraftFormer.TWO_STAGE
        ret["initialize_box_type"] = cfg.MODEL.DraftFormer.INITIALIZE_BOX_TYPE
        ret["initial_pred"] = cfg.MODEL.DraftFormer.INITIAL_PRED
        ret["learn_tgt"] = cfg.MODEL.DraftFormer.LEARN_TGT
        ret["total_num_feature_levels"] = cfg.MODEL.SEM_SEG_HEAD.TOTAL_NUM_FEATURE_LEVELS
        ret["semantic_ce_loss"] = (
            cfg.MODEL.DraftFormer.TEST.SEMANTIC_ON and 
            cfg.MODEL.DraftFormer.SEMANTIC_CE_LOSS
        )
        
        # RT-DETR specific parameters (with defaults)
        ret["num_denoising"] = getattr(cfg.MODEL.DraftFormer, 'NUM_DENOISING', 100)
        ret["label_noise_ratio"] = getattr(cfg.MODEL.DraftFormer, 'LABEL_NOISE_RATIO', 0.5)
        ret["box_noise_scale"] = getattr(cfg.MODEL.DraftFormer, 'BOX_NOISE_SCALE', 1.0)
        ret["learn_query_content"] = getattr(cfg.MODEL.DraftFormer, 'LEARN_QUERY_CONTENT', False)
        ret["query_select_method"] = getattr(cfg.MODEL.DraftFormer, 'QUERY_SELECT_METHOD', 'default')
        ret["eval_idx"] = getattr(cfg.MODEL.DraftFormer, 'EVAL_IDX', -1)
        
        # 🔥🔥【新增】Multi-Scale Deformable Attention 采样点配置
        # 支持每层特征使用不同数量的采样点
        dec_n_points_list = getattr(cfg.MODEL.DraftFormer, 'DEC_N_POINTS_LIST', [])
        dec_n_points = getattr(cfg.MODEL.DraftFormer, 'DEC_N_POINTS', 4)
        
        if dec_n_points_list and len(dec_n_points_list) > 0:
            # 使用每层不同的采样点数
            total_levels = cfg.MODEL.SEM_SEG_HEAD.TOTAL_NUM_FEATURE_LEVELS
            if len(dec_n_points_list) != total_levels:
                import logging
                logger = logging.getLogger(__name__)
                logger.warning(
                    f"DEC_N_POINTS_LIST length ({len(dec_n_points_list)}) != "
                    f"TOTAL_NUM_FEATURE_LEVELS ({total_levels}). "
                    f"Falling back to uniform DEC_N_POINTS={dec_n_points}"
                )
                ret["dec_n_points"] = dec_n_points
            else:
                ret["dec_n_points"] = dec_n_points_list
                import logging
                logger = logging.getLogger(__name__)
                logger.info(f"✅ Using variable sampling points per level: {dec_n_points_list}")
        else:
            # 使用统一的采样点数
            ret["dec_n_points"] = dec_n_points
        
        return ret

    def get_valid_ratio(self, mask):
        """Compute valid ratio for each feature level."""
        _, H, W = mask.shape
        valid_H = torch.sum(~mask[:, :, 0], 1)
        valid_W = torch.sum(~mask[:, 0, :], 1)
        valid_ratio_h = valid_H.float() / H
        valid_ratio_w = valid_W.float() / W
        valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
        return valid_ratio
    
    def _generate_anchors(self, spatial_shapes, grid_size=0.05, device='cpu'):
        """Generate anchor points for two-stage detection."""
        anchors = []
        for lvl, (h, w) in enumerate(spatial_shapes):
            grid_y, grid_x = torch.meshgrid(
                torch.arange(h, device=device),
                torch.arange(w, device=device),
                indexing='ij'
            )
            grid_xy = torch.stack([grid_x, grid_y], dim=-1).float()
            grid_xy = (grid_xy + 0.5) / torch.tensor([w, h], dtype=torch.float32, device=device)
            wh = torch.ones_like(grid_xy) * grid_size * (2.0 ** lvl)
            lvl_anchors = torch.cat([grid_xy, wh], dim=-1).reshape(-1, 4)
            anchors.append(lvl_anchors)
        
        anchors = torch.cat(anchors, dim=0).unsqueeze(0)  # (1, total_hw, 4)
        eps = 1e-2
        valid_mask = ((anchors > eps) * (anchors < 1 - eps)).all(-1, keepdim=True)
        anchors = torch.log(anchors / (1 - anchors))
        anchors = torch.where(valid_mask, anchors, torch.tensor(float('inf'), device=device))
        
        return anchors, valid_mask
    
    def _select_topk(self, memory, outputs_logits, outputs_coords_unact, topk):
        """Select top-k queries based on classification scores (IoU-aware selection)."""
        if self.query_select_method == 'default':
            _, topk_ind = torch.topk(outputs_logits.max(-1).values, topk, dim=-1)
        elif self.query_select_method == 'one2many':
            _, topk_ind = torch.topk(outputs_logits.flatten(1), topk, dim=-1)
            topk_ind = topk_ind // self.num_classes
        elif self.query_select_method == 'agnostic':
            _, topk_ind = torch.topk(outputs_logits.squeeze(-1), topk, dim=-1)
        else:
            raise ValueError(f"Unknown query_select_method: {self.query_select_method}")
        
        topk_coords = outputs_coords_unact.gather(
            dim=1,
            index=topk_ind.unsqueeze(-1).repeat(1, 1, outputs_coords_unact.shape[-1])
        )
        topk_logits = outputs_logits.gather(
            dim=1,
            index=topk_ind.unsqueeze(-1).repeat(1, 1, outputs_logits.shape[-1])
        )
        topk_memory = memory.gather(
            dim=1,
            index=topk_ind.unsqueeze(-1).repeat(1, 1, memory.shape[-1])
        )
        
        return topk_memory, topk_logits, topk_coords
    
    def _get_decoder_input(self, memory, spatial_shapes, denoising_logits=None, denoising_bbox_unact=None):
        """Prepare decoder input with IoU-aware query selection."""
        device = memory.device
        
        # Generate anchors
        anchors, valid_mask = self._generate_anchors(spatial_shapes, device=device)
        
        # Apply valid mask
        memory = valid_mask.to(memory.dtype) * memory
        
        # Encoder output processing
        output_memory = self.enc_output(memory)
        enc_outputs_logits = self.enc_score_head(output_memory)
        enc_outputs_coord_unact = self.enc_bbox_head(output_memory) + anchors
        
        # Select top-k queries
        enc_topk_bboxes_list, enc_topk_logits_list = [], []
        enc_topk_memory, enc_topk_logits, enc_topk_bbox_unact = self._select_topk(
            output_memory, enc_outputs_logits, enc_outputs_coord_unact, self.num_queries
        )
        
        if self.training:
            enc_topk_bboxes = F.sigmoid(enc_topk_bbox_unact)
            enc_topk_bboxes_list.append(enc_topk_bboxes)
            enc_topk_logits_list.append(enc_topk_logits)
        
        # Prepare content queries
        if self.learn_query_content:
            content = self.query_feat.weight.unsqueeze(0).tile([memory.shape[0], 1, 1])
        else:
            content = enc_topk_memory.detach()
        
        enc_topk_bbox_unact = enc_topk_bbox_unact.detach()
        
        # Concatenate denoising queries if available
        if denoising_bbox_unact is not None:
            enc_topk_bbox_unact = torch.cat([denoising_bbox_unact, enc_topk_bbox_unact], dim=1)
            content = torch.cat([denoising_logits, content], dim=1)
        
        return content, enc_topk_bbox_unact, enc_topk_bboxes_list, enc_topk_logits_list

    def forward(self, x, mask_features, masks, targets=None):
        """
        🔥🔥【关键修复】与 DraftFormerDecoder.forward 完全对齐的实现
        
        Args:
            x: List of multi-scale features
            mask_features: Per-pixel embeddings for mask prediction
            masks: Feature masks
            targets: Ground truth targets (for denoising training)
        
        Returns:
            out: Dictionary with predictions (与 DraftFormerDecoder 格式一致)
            dn_meta: Denoising metadata (if training), 否则为 None
        """
        assert len(x) == self.num_feature_levels
        device = x[0].device
        bs = x[0].shape[0]
        
        # Prepare masks
        enable_mask = 0
        if masks is not None:
            for src in x:
                if src.size(2) % 32 or src.size(3) % 32:
                    enable_mask = 1
        if enable_mask == 0:
            masks = [torch.zeros((src.size(0), src.size(2), src.size(3)), 
                                  device=device, dtype=torch.bool) for src in x]
        
        # 🔥🔥【与 DraftFormerDecoder 对齐】准备多尺度特征
        size_list = []
        src_flatten = []
        mask_flatten = []
        spatial_shapes = []
        for i in range(self.num_feature_levels):
            idx = self.num_feature_levels - 1 - i
            bs, c, h, w = x[idx].shape
            size_list.append(x[i].shape[-2:])
            spatial_shapes.append((h, w))
            src_flatten.append(self.input_proj[idx](x[idx]).flatten(2).transpose(1, 2))
            mask_flatten.append(masks[i].flatten(1))
        src_flatten = torch.cat(src_flatten, 1)  # (bs, sum(hw), c)
        mask_flatten = torch.cat(mask_flatten, 1)  # (bs, sum(hw))
        spatial_shapes_tensor = torch.tensor(spatial_shapes, dtype=torch.long, device=device)
        level_start_index = torch.cat((spatial_shapes_tensor.new_zeros((1,)), spatial_shapes_tensor.prod(1).cumsum(0)[:-1]))
        valid_ratios = torch.stack([self.get_valid_ratio(m) for m in masks], 1)
        
        predictions_class = []
        predictions_mask = []
        
        # 🔥🔥【关键修复】与 DraftFormerDecoder 完全对齐的 two_stage 处理
        if self.two_stage:
            # 使用 gen_encoder_output_proposals（与 DraftFormerDecoder 一致）
            output_memory, output_proposals = gen_encoder_output_proposals(src_flatten, mask_flatten, spatial_shapes_tensor)
            output_memory = self.enc_output(output_memory)  # 包含 proj + norm
            
            # 使用正确的预测头
            if False:
                enc_outputs_class_unselected = self.class_embed_unified(output_memory)
                enc_outputs_coord_unselected = self.bbox_embed_unified[0](output_memory) + output_proposals
            else:
                enc_outputs_class_unselected = self.class_embed_det(output_memory)
                enc_outputs_coord_unselected = self.bbox_embed_det[0](output_memory) + output_proposals
            
            # 选择 top-k queries
            topk = self.num_queries
            topk_proposals = torch.topk(enc_outputs_class_unselected.max(-1)[0], topk, dim=1)[1]
            
            refpoint_embed_undetach = torch.gather(
                enc_outputs_coord_unselected, 1,
                topk_proposals.unsqueeze(-1).repeat(1, 1, 4)
            )  # unsigmoid
            refpoint_embed = refpoint_embed_undetach.detach()
            
            tgt_undetach = torch.gather(
                output_memory, 1,
                topk_proposals.unsqueeze(-1).repeat(1, 1, self.hidden_dim)
            )
            
            # 🔥🔥【关键】构建 interm_outputs（与 DraftFormerDecoder 完全一致）
            decoder_input = tgt_undetach.transpose(0, 1)
            decoder_output = self.decoder_norm(decoder_input).transpose(0, 1)
            
            if False:
                interm_outputs_class = self.class_embed_unified(decoder_output)
            else:
                interm_outputs_class = self.class_embed_det(decoder_output)
            
            h, w = mask_features.shape[-2:]
            interm_outputs_mask = torch.zeros(
                bs, topk, h, w,
                device=mask_features.device,
                dtype=mask_features.dtype
            )
            
            interm_outputs = {
                'pred_logits': interm_outputs_class,
                'pred_boxes': refpoint_embed_undetach.sigmoid(),
                'pred_masks': interm_outputs_mask
            }
            
            # 准备 decoder 输入
            tgt = tgt_undetach.detach()
            if self.learn_tgt:
                tgt = self.query_feat.weight[None].repeat(bs, 1, 1)
            
            # 🔥🔥【RT-DETR 特有】Denoising Training
            dn_meta = None
            attn_mask = None
            if self.training and self.num_denoising > 0 and targets is not None:
                # 🔥🔥【关键修复】CDN 只针对检测任务，需要过滤掉分割 GT
                # 分割类别 ID >= num_classes，检测类别 ID < num_classes
                targets_det = []
                for t in targets:
                    det_mask = t['labels'] < self.num_classes
                    targets_det.append({
                        'labels': t['labels'][det_mask],
                        'boxes': t['boxes'][det_mask],
                    })
                
                denoising_logits, denoising_bbox_unact, attn_mask, dn_meta = \
                    get_contrastive_denoising_training_group(
                        targets_det,  # 🔥 使用过滤后的检测 targets
                        self.num_classes,
                        self.num_queries,
                        self.denoising_class_embed,
                        num_denoising=self.num_denoising,
                        label_noise_ratio=self.label_noise_ratio,
                        box_noise_scale=self.box_noise_scale,
                    )
                
                if dn_meta is not None:
                    # 拼接 denoising queries
                    tgt = torch.cat([denoising_logits, tgt], dim=1)
                    refpoint_embed = torch.cat([denoising_bbox_unact, refpoint_embed], dim=1)
            
            # 运行 decoder
            dn_num = dn_meta['dn_num_split'][0] if (self.training and dn_meta is not None) else 0
            hs, references = self.decoder(
                tgt,
                refpoint_embed,
                src_flatten,
                spatial_shapes,
                self.query_pos_head,
                attn_mask=attn_mask,
                memory_mask=~mask_flatten if mask_flatten is not None else None,
                dn_num_queries=dn_num,
            )
            
            # 分离 denoising outputs
            if self.training and dn_meta is not None:
                dn_num = dn_meta['dn_num_split'][0]
                dn_hs = [h[:, :dn_num, :] for h in hs]
                hs = [h[:, dn_num:, :] for h in hs]
                dn_references = [r[:, :dn_num, :] for r in references]
                references = [r[:, dn_num:, :] for r in references]
            
            # 🔥🔥【与 DraftFormerDecoder 对齐】initial_pred
            if self.initial_pred:
                # 使用分离后的 tgt（不含 denoising queries）
                tgt_for_initial = tgt[:, dn_meta['dn_num_split'][0]:, :] if (self.training and dn_meta is not None) else tgt
                outputs_class, outputs_mask = self.forward_prediction_heads(
                    tgt_for_initial, mask_features, self.training
                )
                predictions_class.append(outputs_class)
                predictions_mask.append(outputs_mask)
            
            # 处理每层输出
            for i, output in enumerate(hs):
                outputs_class, outputs_mask = self.forward_prediction_heads(
                    output, mask_features, self.training or (i == len(hs) - 1)
                )
                predictions_class.append(outputs_class)
                predictions_mask.append(outputs_mask)
            
            # 构建 reference tensor
            reference_tensor = torch.stack(references, dim=0)
            if self.initial_pred:
                out_boxes = reference_tensor
            else:
                out_boxes = reference_tensor[1:]
        
        else:
            # Single-stage: use learned queries
            tgt = self.query_feat.weight[None].repeat(bs, 1, 1)
            refpoint_embed = self.query_embed.weight[None].repeat(bs, 1, 1)
            
            # Denoising Training
            dn_meta = None
            attn_mask = None
            if self.training and self.num_denoising > 0 and targets is not None:
                # 🔥🔥【关键修复】CDN 只针对检测任务，需要过滤掉分割 GT
                targets_det = []
                for t in targets:
                    det_mask = t['labels'] < self.num_classes
                    targets_det.append({
                        'labels': t['labels'][det_mask],
                        'boxes': t['boxes'][det_mask],
                    })
                
                denoising_logits, denoising_bbox_unact, attn_mask, dn_meta = \
                    get_contrastive_denoising_training_group(
                        targets_det,  # 🔥 使用过滤后的检测 targets
                        self.num_classes,
                        self.num_queries,
                        self.denoising_class_embed,
                        num_denoising=self.num_denoising,
                        label_noise_ratio=self.label_noise_ratio,
                        box_noise_scale=self.box_noise_scale,
                    )
                
                if dn_meta is not None:
                    tgt = torch.cat([denoising_logits, tgt], dim=1)
                    refpoint_embed = torch.cat([denoising_bbox_unact, refpoint_embed], dim=1)
            
            # 运行 decoder
            dn_num = dn_meta['dn_num_split'][0] if (self.training and dn_meta is not None) else 0
            hs, references = self.decoder(
                tgt,
                inverse_sigmoid(refpoint_embed),
                src_flatten,
                spatial_shapes,
                self.query_pos_head,
                attn_mask=attn_mask,
                memory_mask=~mask_flatten if mask_flatten is not None else None,
                dn_num_queries=dn_num,
            )
            
            # 分离 denoising outputs
            if self.training and dn_meta is not None:
                dn_num = dn_meta['dn_num_split'][0]
                dn_hs = [h[:, :dn_num, :] for h in hs]
                hs = [h[:, dn_num:, :] for h in hs]
                dn_references = [r[:, :dn_num, :] for r in references]
                references = [r[:, dn_num:, :] for r in references]
            
            # initial_pred
            if self.initial_pred:
                # 使用分离后的 tgt（不含 denoising queries）
                tgt_for_initial = tgt[:, dn_meta['dn_num_split'][0]:, :] if (self.training and dn_meta is not None) else tgt
                outputs_class, outputs_mask = self.forward_prediction_heads(
                    tgt_for_initial, mask_features, self.training
                )
                predictions_class.append(outputs_class)
                predictions_mask.append(outputs_mask)
            
            # 处理每层输出
            for i, output in enumerate(hs):
                outputs_class, outputs_mask = self.forward_prediction_heads(
                    output, mask_features, self.training or (i == len(hs) - 1)
                )
                predictions_class.append(outputs_class)
                predictions_mask.append(outputs_mask)
            
            # 构建 reference tensor
            reference_tensor = torch.stack(references, dim=0)
            if self.initial_pred:
                out_boxes = reference_tensor
            else:
                out_boxes = reference_tensor[1:]
            
            interm_outputs = None
        
        # 🔥🔥【与 DraftFormerDecoder 完全对齐】构建输出字典
        out = {
            'pred_logits': predictions_class[-1],
            'pred_masks': predictions_mask[-1],
            'pred_boxes': out_boxes[-1],
            'decoder_hidden_states': hs[-1],
            'aux_outputs': self._set_aux_loss(
                predictions_class if self.mask_classification else None,
                predictions_mask,
                out_boxes
            )
        }
        
        if self.two_stage:
            out['interm_outputs'] = interm_outputs
        
        # 🔥🔥【RT-DETR 特有】添加 denoising 输出
        if self.training and dn_meta is not None:
            dn_predictions_class = []
            dn_predictions_mask = []
            for dn_output in dn_hs:
                dn_cls, dn_mask = self.forward_prediction_heads(
                    dn_output, mask_features, True, is_denoising=True  # 🔥 denoising queries 全部是检测
                )
                dn_predictions_class.append(dn_cls)
                dn_predictions_mask.append(dn_mask)
            
            dn_reference_tensor = torch.stack(dn_references, dim=0)
            
            out['dn_aux_outputs'] = self._set_aux_loss(
                dn_predictions_class,
                dn_predictions_mask,
                dn_reference_tensor[1:] if not self.initial_pred else dn_reference_tensor
            )
            out['dn_meta'] = dn_meta
        
        return out, dn_meta if self.training else None

    def forward_prediction_heads(self, output, mask_features, pred_mask=True, is_denoising=False):
        """
        🔥🔥【关键修复】与 DraftFormerDecoder.forward_prediction_heads 完全对齐
        
        Predict class logits and masks.
        In unified mode: all queries use the same prediction heads.
        In full mode: detection and segmentation queries use separate heads.
        
        Args:
            output: Decoder hidden states (bs, num_queries, hidden_dim)
            mask_features: Per-pixel embeddings (bs, c, h, w)
            pred_mask: Whether to predict masks
            is_denoising: 🔥🔥【新增】Whether this is denoising output (all queries are detection)
        
        Returns:
            outputs_class: Classification predictions
            outputs_mask: Mask predictions (or None)
        """
        decoder_output = self.decoder_norm(output)  # (bs, total_queries, hidden_dim)

        if False:
            # ========== 统一模式：所有query使用相同的预测头 ==========
            outputs_class = self.class_embed_unified(decoder_output)
            
            outputs_mask = None
            if pred_mask:
                mask_embed = self.mask_embed_unified(decoder_output)
                outputs_mask = torch.einsum("bqc,bchw->bqhw", mask_embed, mask_features)
            
            return outputs_class, outputs_mask
        else:
            # ========== full模式：检测和分割query使用分离的预测头 ==========
            # 🔥🔥【与 DraftFormerDecoder 完全一致的逻辑】
            total_queries = decoder_output.shape[1]
            
            # 🔥🔥【关键修复】denoising queries 全部是检测 queries
            if is_denoising:
                det_total = total_queries
            elif self.num_detection_queries is None:
                det_total = total_queries
            else:
                det_total = min(self.num_detection_queries, total_queries)

            decoder_output_det = decoder_output[:, :det_total, :]
            decoder_output_seg = decoder_output[:, det_total:, :]

            # 检测分类
            outputs_class_det = self.class_embed_det(decoder_output_det)
            
            # 分割分类
            if decoder_output_seg.shape[1] > 0:
                outputs_class_seg = self.class_embed_seg(decoder_output_seg)
                
                # Pad to same dimension
                num_cls_det = outputs_class_det.shape[-1]
                num_cls_seg = outputs_class_seg.shape[-1]
                if num_cls_det > num_cls_seg:
                    outputs_class_seg = F.pad(outputs_class_seg, (0, num_cls_det - num_cls_seg), value=-10.0)
                elif num_cls_seg > num_cls_det:
                    outputs_class_det = F.pad(outputs_class_det, (0, num_cls_seg - num_cls_det), value=-10.0)
                
                outputs_class = torch.cat([outputs_class_det, outputs_class_seg], dim=1)
            else:
                outputs_class = outputs_class_det

            # Mask 预测
            outputs_mask = None
            if pred_mask:
                bs = decoder_output_det.shape[0]
                h, w = mask_features.shape[-2:]
                
                # 🔥🔥【与 DraftFormerDecoder 一致】检测 queries 不预测 masks
                det_masks = torch.zeros(
                    bs, det_total, h, w,
                    device=mask_features.device,
                    dtype=mask_features.dtype
                )
                
                # 分割 queries 预测 masks
                if decoder_output_seg.shape[1] > 0:
                    mask_embed_seg = self.mask_embed_seg(decoder_output_seg)
                    seg_masks = torch.einsum("bqc,bchw->bqhw", mask_embed_seg, mask_features)
                    outputs_mask = torch.cat([det_masks, seg_masks], dim=1)
                else:
                    outputs_mask = det_masks

            return outputs_class, outputs_mask
    
    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_seg_masks, out_boxes=None):
        """
        🔥🔥【与 DraftFormerDecoder 完全一致】Set auxiliary loss outputs.
        
        This is a workaround to make torchscript happy, as torchscript
        doesn't support dictionary with non-homogeneous values.
        """
        if outputs_class is None:
            return []
        
        if out_boxes is None:
            return [
                {"pred_logits": a, "pred_masks": b}
                for a, b in zip(outputs_class[:-1], outputs_seg_masks[:-1])
            ]
        else:
            return [
                {"pred_logits": a, "pred_masks": b, "pred_boxes": c}
                for a, b, c in zip(outputs_class[:-1], outputs_seg_masks[:-1], out_boxes[:-1])
            ]
