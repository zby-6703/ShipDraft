# ------------------------------------------------------------------------
# DraftFormer Transformer Decoder v3 - Dual Decoder Architecture
# 双解码器设计：检测任务和分割任务各有独立的解码器
# 
# 与 v1 (DraftFormerDecoder) 的对比：
#   - v1: 双Query共享解码器设计，检测和分割Query共用一个Decoder
#   - v3: 双解码器设计，检测有独立的Decoder，分割有独立的Decoder
#
# 输入/输出接口与 v1 保持一致，可以直接替换使用
#
# Copyright (c) 2024-2025. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
# ------------------------------------------------------------------------
import logging
import copy
import math
from typing import Optional, List, Tuple

import torch
from torch import nn
from torch.nn import functional as F
import torch.nn.init as init
import fvcore.nn.weight_init as weight_init

from detectron2.config import configurable
from detectron2.layers import Conv2d

from .draftformer_decoder import TRANSFORMER_DECODER_REGISTRY
from .deformable_decoder import TransformerDecoder, DeformableTransformerDecoderLayer
from ...utils.utils import MLP, gen_encoder_output_proposals, inverse_sigmoid


__all__ = ['DraftFormerDecoder_v3']


def bias_init_with_prob(prior_prob=0.01):
    """Initialize conv/fc bias value according to a given probability value."""
    return float(-math.log((1 - prior_prob) / prior_prob))


@TRANSFORMER_DECODER_REGISTRY.register()
class DraftFormerDecoder_v3(nn.Module):
    """
    DraftFormer Transformer Decoder v3 - Dual Decoder Architecture
    
    🔥🔥 核心设计思想：
    与 v1 的共享解码器设计不同，v3 为检测和分割任务各自配备独立的 Transformer Decoder：
    
    1. Detection Decoder: 
       - 专门处理检测 queries (num_detection_queries 个)
       - 输出用于目标检测 (分类 + bbox)
       - 包含迭代 bbox refinement
    
    2. Segmentation Decoder:
       - 专门处理分割 queries (num_queries - num_detection_queries 个)
       - 输出用于语义分割 (分类 + mask)
       - 专注于 mask 特征学习
    
    🔥🔥 与 v1 的关键区别：
    - v1: 所有 queries 共享一个 Decoder，通过 query 索引区分任务
    - v3: 两个独立 Decoder，各自专注于自己的任务，特征不共享
    
    🔥🔥 接口兼容性：
    - 输入接口与 v1 完全一致 (multi_scale_features, mask_features, masks)
    - 输出接口与 v1 完全一致 (pred_logits, pred_masks, pred_boxes, aux_outputs)
    - 可以直接替换 DraftFormerDecoder 使用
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
            nhead: int = 8,
            dec_n_points: int = 4,
            return_intermediate_dec: bool = True,
            query_dim: int = 4,
            dec_layer_share: bool = False,
            semantic_ce_loss: bool = False,
            # 🔥 v3 特有参数：是否共享 encoder 特征投影
            share_input_proj: bool = True,
            # 🔥 v3 特有参数：分割解码器层数（默认与检测相同）
            dec_layers_seg: int = None,
    ):
        """
        DraftFormer Decoder v3 - 双解码器架构
        
        Args:
            in_channels: 输入特征通道数
            mask_classification: 是否进行 mask 分类
            num_classes: 检测任务类别数
            num_classes_seg: 分割任务类别数
            hidden_dim: Transformer 隐藏维度
            num_queries: 总 query 数量
            num_detection_queries: 检测 query 数量 (分割 query 数 = num_queries - num_detection_queries)
            nheads: 注意力头数
            dim_feedforward: FFN 维度
            dec_layers: 检测解码器层数
            mask_dim: Mask 特征维度
            enforce_input_project: 是否强制进行输入投影
            two_stage: 是否使用两阶段检测
            initialize_box_type: bbox 初始化类型
            initial_pred: 是否进行初始预测
            learn_tgt: 是否学习目标嵌入
            total_num_feature_levels: 特征层级数
            dropout: Dropout 率
            activation: 激活函数
            nhead: 注意力头数 (与 nheads 相同，保持兼容性)
            dec_n_points: 可变形注意力采样点数
            return_intermediate_dec: 是否返回中间层输出
            query_dim: Query 维度 (2 或 4)
            dec_layer_share: 是否共享解码器层
            semantic_ce_loss: 是否使用 CE loss 进行语义分割
            share_input_proj: 是否共享输入投影层
            dec_layers_seg: 分割解码器层数（默认与检测相同）
        """
        super().__init__()
        
        assert mask_classification, "Only support mask classification model"
        self.mask_classification = mask_classification
        self.num_feature_levels = total_num_feature_levels
        self.initial_pred = initial_pred
        
        # 核心参数
        self.hidden_dim = hidden_dim
        self.num_heads = nheads
        self.num_layers = dec_layers
        self.num_layers_seg = dec_layers_seg if dec_layers_seg is not None else dec_layers
        self.two_stage = two_stage
        self.initialize_box_type = initialize_box_type
        self.total_num_feature_levels = total_num_feature_levels
        self.num_queries = num_queries
        self.num_detection_queries = num_detection_queries
        self.num_segmentation_queries = num_queries - num_detection_queries
        self.semantic_ce_loss = semantic_ce_loss
        self.num_classes = num_classes
        self.num_classes_seg = num_classes_seg
        self.learn_tgt = learn_tgt
        self.query_dim = query_dim
        self.share_input_proj = share_input_proj
        
        # ========== 输入投影层 ==========
        self.input_proj = nn.ModuleList()
        for _ in range(self.num_feature_levels):
            if in_channels != hidden_dim or enforce_input_project:
                self.input_proj.append(Conv2d(in_channels, hidden_dim, kernel_size=1))
                weight_init.c2_xavier_fill(self.input_proj[-1])
            else:
                self.input_proj.append(nn.Sequential())
        
        # 🔥 如果不共享输入投影，为分割任务创建独立的投影层
        if not share_input_proj:
            self.input_proj_seg = nn.ModuleList()
            for _ in range(self.num_feature_levels):
                if in_channels != hidden_dim or enforce_input_project:
                    self.input_proj_seg.append(Conv2d(in_channels, hidden_dim, kernel_size=1))
                    weight_init.c2_xavier_fill(self.input_proj_seg[-1])
                else:
                    self.input_proj_seg.append(nn.Sequential())
        
        # ========== Query 嵌入 ==========
        # 检测 Query
        if not two_stage or learn_tgt:
            self.query_feat_det = nn.Embedding(num_detection_queries, hidden_dim)
        if not two_stage and initialize_box_type == 'no':
            self.query_embed_det = nn.Embedding(num_detection_queries, 4)
        
        # 分割 Query
        if self.num_segmentation_queries > 0:
            if not two_stage or learn_tgt:
                self.query_feat_seg = nn.Embedding(self.num_segmentation_queries, hidden_dim)
            if not two_stage and initialize_box_type == 'no':
                self.query_embed_seg = nn.Embedding(self.num_segmentation_queries, 4)
        
        # Two-stage encoder output
        if two_stage:
            self.enc_output = nn.Linear(hidden_dim, hidden_dim)
            self.enc_output_norm = nn.LayerNorm(hidden_dim)
        
        # ========== 🔥🔥 双解码器核心：两个独立的 Transformer Decoder ==========
        
        # 解码器规范化层
        self.decoder_norm_det = nn.LayerNorm(hidden_dim)
        self.decoder_norm_seg = nn.LayerNorm(hidden_dim)
        
        # Detection Decoder
        decoder_layer_det = DeformableTransformerDecoderLayer(
            hidden_dim, dim_feedforward, dropout, activation,
            self.num_feature_levels, nhead, dec_n_points
        )
        self.decoder_det = TransformerDecoder(
            decoder_layer_det, self.num_layers, self.decoder_norm_det,
            return_intermediate=return_intermediate_dec,
            d_model=hidden_dim, query_dim=query_dim,
            num_feature_levels=self.num_feature_levels,
            dec_layer_share=dec_layer_share,
            num_detection_queries=num_detection_queries,  # 所有 query 都是检测
        )
        
        # Segmentation Decoder
        # 🔥 注意：分割解码器的 num_detection_queries 设为分割 query 数量
        # 这样在 TransformerDecoder 中，所有分割 queries 的 reference points 都会保持不变（不做 bbox refinement）
        decoder_layer_seg = DeformableTransformerDecoderLayer(
            hidden_dim, dim_feedforward, dropout, activation,
            self.num_feature_levels, nhead, dec_n_points
        )
        self.decoder_seg = TransformerDecoder(
            decoder_layer_seg, self.num_layers_seg, self.decoder_norm_seg,
            return_intermediate=return_intermediate_dec,
            d_model=hidden_dim, query_dim=query_dim,
            num_feature_levels=self.num_feature_levels,
            dec_layer_share=dec_layer_share,
            num_detection_queries=0,  # 🔥 设为 0，表示不对任何 query 进行 bbox refinement
        )
        
        # ========== 预测头 ==========
        self._build_prediction_heads(hidden_dim, num_classes, num_classes_seg, mask_dim)
        
        # 设置 decoder 的 bbox_embed（只有检测解码器需要）
        self.decoder_det.bbox_embed = self.bbox_embed_det
        
        self._reset_parameters()
    
    def _build_prediction_heads(self, hidden_dim, num_classes, num_classes_seg, mask_dim):
        """构建检测和分割的预测头"""
        
        if False:
            # 统一模式（用于消融对比）
            total_classes = num_classes + num_classes_seg
            if self.semantic_ce_loss:
                self.class_embed_unified = nn.Linear(hidden_dim, total_classes + 1)
            else:
                self.class_embed_unified = nn.Linear(hidden_dim, total_classes)
            self.mask_embed_unified = MLP(hidden_dim, hidden_dim, mask_dim, 3)
            
            # BBox heads
            self.bbox_embed_det = nn.ModuleList([
                MLP(hidden_dim, hidden_dim, 4, 3) for _ in range(self.num_layers)
            ])
            for module in self.bbox_embed_det:
                nn.init.constant_(module.layers[-1].weight.data, 0)
                nn.init.constant_(module.layers[-1].bias.data, 0)
        else:
            # Full 模式：分离的检测和分割头
            # 检测分类头
            if self.semantic_ce_loss:
                self.class_embed_det = nn.Linear(hidden_dim, num_classes + 1)
            else:
                self.class_embed_det = nn.Linear(hidden_dim, num_classes)
            
            # 分割分类头
            if self.semantic_ce_loss:
                self.class_embed_seg = nn.Linear(hidden_dim, num_classes_seg + 1)
            else:
                self.class_embed_seg = nn.Linear(hidden_dim, num_classes_seg)
            
            # 分割 Mask 头
            self.mask_embed_seg = MLP(hidden_dim, hidden_dim, mask_dim, 3)
            
            # 检测 BBox heads（用于迭代 refinement）
            self.bbox_embed_det = nn.ModuleList([
                MLP(hidden_dim, hidden_dim, 4, 3) for _ in range(self.num_layers)
            ])
            for module in self.bbox_embed_det:
                nn.init.constant_(module.layers[-1].weight.data, 0)
                nn.init.constant_(module.layers[-1].bias.data, 0)
    
    def _reset_parameters(self):
        """初始化参数"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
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
        
        # Transformer 参数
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
        
        # 采样点配置
        ret["dec_n_points"] = getattr(cfg.MODEL.DraftFormer, 'DEC_N_POINTS', 4)
        
        # 🔥 v3 特有参数
        ret["share_input_proj"] = getattr(cfg.MODEL.DraftFormer, 'V3_SHARE_INPUT_PROJ', True)
        ret["dec_layers_seg"] = getattr(cfg.MODEL.DraftFormer, 'V3_DEC_LAYERS_SEG', None)
        
        return ret
    
    def get_valid_ratio(self, mask):
        """计算有效区域比例"""
        _, H, W = mask.shape
        valid_H = torch.sum(~mask[:, :, 0], 1)
        valid_W = torch.sum(~mask[:, 0, :], 1)
        valid_ratio_h = valid_H.float() / H
        valid_ratio_w = valid_W.float() / W
        valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
        return valid_ratio
    
    def forward(self, x, mask_features, masks, targets=None):
        """
        前向传播
        
        🔥🔥 与 DraftFormerDecoder (v1) 完全兼容的接口
        
        Args:
            x: 多尺度特征列表，来自 pixel decoder
            mask_features: Per-pixel 嵌入，用于 mask 预测
            masks: 特征 masks
            targets: Ground truth targets (未使用，保持 API 兼容性)
        
        Returns:
            out: 预测字典，包含:
                - pred_logits: 分类预测 (bs, num_queries, num_classes)
                - pred_masks: Mask 预测 (bs, num_queries, h, w)
                - pred_boxes: BBox 预测 (bs, num_queries, 4)
                - decoder_hidden_states: 解码器隐藏状态
                - aux_outputs: 辅助输出列表
                - interm_outputs: (可选) two-stage 中间输出
            None: 与 v1 保持兼容
        """
        assert len(x) == self.num_feature_levels
        device = x[0].device
        bs = x[0].shape[0]
        
        # ========== 准备 masks ==========
        enable_mask = 0
        if masks is not None:
            for src in x:
                if src.size(2) % 32 or src.size(3) % 32:
                    enable_mask = 1
        if enable_mask == 0:
            masks = [torch.zeros((src.size(0), src.size(2), src.size(3)), 
                                  device=device, dtype=torch.bool) for src in x]
        
        # ========== 准备多尺度特征（检测用）==========
        size_list = []
        src_flatten_det = []
        mask_flatten = []
        spatial_shapes = []
        for i in range(self.num_feature_levels):
            idx = self.num_feature_levels - 1 - i
            bs_i, c, h, w = x[idx].shape
            size_list.append(x[i].shape[-2:])
            spatial_shapes.append(x[idx].shape[-2:])
            src_flatten_det.append(self.input_proj[idx](x[idx]).flatten(2).transpose(1, 2))
            mask_flatten.append(masks[i].flatten(1))
        
        src_flatten_det = torch.cat(src_flatten_det, 1)  # (bs, sum(hw), c)
        mask_flatten = torch.cat(mask_flatten, 1)  # (bs, sum(hw))
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
        valid_ratios = torch.stack([self.get_valid_ratio(m) for m in masks], 1)
        
        # ========== 准备多尺度特征（分割用）==========
        if self.share_input_proj:
            src_flatten_seg = src_flatten_det  # 共享特征
        else:
            src_flatten_seg = []
            for i in range(self.num_feature_levels):
                idx = self.num_feature_levels - 1 - i
                src_flatten_seg.append(self.input_proj_seg[idx](x[idx]).flatten(2).transpose(1, 2))
            src_flatten_seg = torch.cat(src_flatten_seg, 1)
        
        # ========== 初始化预测列表 ==========
        predictions_class_det = []
        predictions_class_seg = []
        predictions_mask_seg = []  # 分割 mask 预测（与检测分开存储）
        predictions_boxes = []
        
        # ========== Two-stage 或 Single-stage 初始化 ==========
        if self.two_stage:
            # Two-stage: 使用 encoder output 初始化 queries
            output_memory, output_proposals = gen_encoder_output_proposals(
                src_flatten_det, mask_flatten, spatial_shapes
            )
            output_memory = self.enc_output_norm(self.enc_output(output_memory))
            
            # 选择 top-k proposals
            if False:
                # unified 模式：使用统一分类头，只取检测类别部分做 proposal selection
                enc_outputs_class_full = self.class_embed_unified(output_memory)
                enc_outputs_class = enc_outputs_class_full[:, :, :self.num_classes]  # 只取检测类别
            else:
                enc_outputs_class = self.class_embed_det(output_memory)
            enc_outputs_coord_unact = self.bbox_embed_det[0](output_memory) + output_proposals
            
            # 检测 queries：选择 top num_detection_queries
            topk_det = self.num_detection_queries
            topk_det_proposals = torch.topk(enc_outputs_class.max(-1)[0], topk_det, dim=1)[1]
            
            # 🔥 修复：与v1保持一致，先gather未detach版本，再detach
            refpoint_embed_det_undetach = torch.gather(
                enc_outputs_coord_unact, 1,
                topk_det_proposals.unsqueeze(-1).repeat(1, 1, 4)
            )
            refpoint_embed_det = refpoint_embed_det_undetach.detach()
            
            tgt_det_undetach = torch.gather(
                output_memory, 1,
                topk_det_proposals.unsqueeze(-1).repeat(1, 1, self.hidden_dim)
            )
            
            # 分割 queries：选择后续的 proposals 或使用可学习 queries
            if self.num_segmentation_queries > 0:
                if self.learn_tgt:
                    tgt_seg = self.query_feat_seg.weight[None].repeat(bs, 1, 1)
                    refpoint_embed_seg = self.query_embed_seg.weight[None].repeat(bs, 1, 1)
                else:
                    # 从剩余的 proposals 中选择
                    topk_seg = self.num_segmentation_queries
                    # 获取所有 proposals 的排名
                    all_scores = enc_outputs_class.max(-1)[0]
                    # 排除已选择的检测 queries
                    mask_selected = torch.zeros_like(all_scores, dtype=torch.bool)
                    mask_selected.scatter_(1, topk_det_proposals, True)
                    all_scores_masked = all_scores.masked_fill(mask_selected, float('-inf'))
                    topk_seg_proposals = torch.topk(all_scores_masked, topk_seg, dim=1)[1]
                    
                    refpoint_embed_seg = torch.gather(
                        enc_outputs_coord_unact, 1,
                        topk_seg_proposals.unsqueeze(-1).repeat(1, 1, 4)
                    ).detach()
                    
                    tgt_seg = torch.gather(
                        output_memory, 1,
                        topk_seg_proposals.unsqueeze(-1).repeat(1, 1, self.hidden_dim)
                    ).detach()
            
            # 🔥 修复：构建 interm_outputs（与v1保持一致）
            # 使用 tgt_det_undetach 而不是 detached 版本
            decoder_input_det = tgt_det_undetach.transpose(0, 1)
            decoder_output_det_init = self.decoder_norm_det(decoder_input_det).transpose(0, 1)
            if False:
                interm_outputs_class = self.class_embed_unified(decoder_output_det_init)
            else:
                interm_outputs_class = self.class_embed_det(decoder_output_det_init)
            
            h, w = mask_features.shape[-2:]
            # 🔥 修复：interm_outputs 的 mask 形状应该与 pred_logits 一致
            interm_outputs_mask = torch.zeros(
                bs, self.num_detection_queries, h, w,
                device=mask_features.device,
                dtype=mask_features.dtype
            )
            
            interm_outputs = {
                'pred_logits': interm_outputs_class,
                'pred_boxes': refpoint_embed_det_undetach.sigmoid(),  # 🔥 使用未detach版本
                'pred_masks': interm_outputs_mask
            }
            
            # 🔥 修复：detach tgt 用于decoder输入（与v1的 tgt = tgt_undetach.detach() 一致）
            tgt_det = tgt_det_undetach.detach()
            
            # 如果 learn_tgt，使用可学习的 query
            if self.learn_tgt:
                tgt_det = self.query_feat_det.weight[None].repeat(bs, 1, 1)
                if self.num_segmentation_queries > 0:
                    tgt_seg = self.query_feat_seg.weight[None].repeat(bs, 1, 1)
                
        else:
            # Single-stage: 使用可学习 queries
            tgt_det = self.query_feat_det.weight[None].repeat(bs, 1, 1)
            refpoint_embed_det = self.query_embed_det.weight[None].repeat(bs, 1, 1)
            
            if self.num_segmentation_queries > 0:
                tgt_seg = self.query_feat_seg.weight[None].repeat(bs, 1, 1)
                refpoint_embed_seg = self.query_embed_seg.weight[None].repeat(bs, 1, 1)
            
            interm_outputs = None
        
        # ========== 🔥🔥 核心：双解码器独立处理各自任务 ==========
        
        # 🔥 Detection Decoder - 独立处理检测任务
        hs_det, references_det = self.decoder_det(
            tgt=tgt_det.transpose(0, 1),
            memory=src_flatten_det.transpose(0, 1),
            memory_key_padding_mask=mask_flatten,
            pos=None,
            refpoints_unsigmoid=refpoint_embed_det.transpose(0, 1),
            level_start_index=level_start_index,
            spatial_shapes=spatial_shapes,
            valid_ratios=valid_ratios,
            tgt_mask=None
        )
        
        # 🔥 Segmentation Decoder - 独立处理分割任务
        if self.num_segmentation_queries > 0:
            hs_seg, references_seg = self.decoder_seg(
                tgt=tgt_seg.transpose(0, 1),
                memory=src_flatten_seg.transpose(0, 1),
                memory_key_padding_mask=mask_flatten,
                pos=None,
                refpoints_unsigmoid=refpoint_embed_seg.transpose(0, 1),
                level_start_index=level_start_index,
                spatial_shapes=spatial_shapes,
                valid_ratios=valid_ratios,
                tgt_mask=None
            )
        else:
            hs_seg = None
            references_seg = None
        
        # ========== 处理检测解码器的每层输出 ==========
        # Initial prediction (检测)
        if self.initial_pred:
            # 🔥 initial tgt 还未经过 decoder，需要 LayerNorm
            if False:
                outputs_class_det_init = self.class_embed_unified(self.decoder_norm_det(tgt_det))
            else:
                outputs_class_det_init = self.class_embed_det(self.decoder_norm_det(tgt_det))
            predictions_class_det.append(outputs_class_det_init)
        
        for i, output_det in enumerate(hs_det):
            # 🔥 修复：hs_det 已经经过 decoder_norm_det 归一化（在 TransformerDecoder.forward 中）
            # 不需要再次 LayerNorm！
            if False:
                outputs_class_det = self.class_embed_unified(output_det)
            else:
                outputs_class_det = self.class_embed_det(output_det)
            predictions_class_det.append(outputs_class_det)
        
        # ========== 处理分割解码器的每层输出 ==========
        if self.num_segmentation_queries > 0:
            # Initial prediction (分割)
            if self.initial_pred:
                # 🔥 initial tgt 还未经过 decoder，需要 LayerNorm
                decoder_output_seg_init = self.decoder_norm_seg(tgt_seg)
                if False:
                    outputs_class_seg_init = self.class_embed_unified(decoder_output_seg_init)
                    mask_embed_seg_init = self.mask_embed_unified(decoder_output_seg_init)
                else:
                    outputs_class_seg_init = self.class_embed_seg(decoder_output_seg_init)
                    mask_embed_seg_init = self.mask_embed_seg(decoder_output_seg_init)
                seg_masks_init = torch.einsum("bqc,bchw->bqhw", mask_embed_seg_init, mask_features)
                predictions_class_seg.append(outputs_class_seg_init)
                predictions_mask_seg.append(seg_masks_init)
            
            for i, output_seg in enumerate(hs_seg):
                # 🔥 修复：hs_seg 已经经过 decoder_norm_seg 归一化（在 TransformerDecoder.forward 中）
                # 不需要再次 LayerNorm！
                if False:
                    outputs_class_seg = self.class_embed_unified(output_seg)
                else:
                    outputs_class_seg = self.class_embed_seg(output_seg)
                predictions_class_seg.append(outputs_class_seg)
                
                # 只在训练时或最后一层预测 mask
                if self.training or (i == len(hs_seg) - 1):
                    if False:
                        mask_embed_seg = self.mask_embed_unified(output_seg)
                    else:
                        mask_embed_seg = self.mask_embed_seg(output_seg)  # 🔥 移除重复的 LayerNorm
                    seg_masks = torch.einsum("bqc,bchw->bqhw", mask_embed_seg, mask_features)
                    predictions_mask_seg.append(seg_masks)
        
        # ========== 合并输出（用于与 v1 兼容的输出格式）==========
        # 检测 reference points
        reference_det_tensor = torch.stack(references_det, dim=0)  # (num_layers+1, bs, nq_det, 4)
        
        # 分割 reference points（如果有）
        if self.num_segmentation_queries > 0 and references_seg is not None:
            reference_seg_tensor = torch.stack(references_seg, dim=0)  # (num_layers_seg+1, bs, nq_seg, 4)
        
        # 构建最终输出
        # 使用检测解码器的层数作为主要参考（确保与主任务一致）
        num_output_layers = len(predictions_class_det)
        
        # 合并每层的预测
        predictions_class = []
        predictions_mask = []
        out_boxes_list = []
        
        h, w = mask_features.shape[-2:]
        det_masks_zeros = torch.zeros(bs, self.num_detection_queries, h, w, 
                                       device=mask_features.device, dtype=mask_features.dtype)
        
        # 🔥 获取最后一个分割 mask（用于推理时填充）
        last_seg_mask = predictions_mask_seg[-1] if predictions_mask_seg else None
        
        for i in range(num_output_layers):
            cls_det = predictions_class_det[i]
            
            # 合并分类预测
            if self.num_segmentation_queries > 0 and i < len(predictions_class_seg):
                cls_seg = predictions_class_seg[i]
                # Pad 到相同类别维度
                num_cls_det = cls_det.shape[-1]
                num_cls_seg = cls_seg.shape[-1]
                if num_cls_det > num_cls_seg:
                    cls_seg = F.pad(cls_seg, (0, num_cls_det - num_cls_seg), value=-10.0)
                elif num_cls_seg > num_cls_det:
                    cls_det = F.pad(cls_det, (0, num_cls_seg - num_cls_det), value=-10.0)
                merged_class = torch.cat([cls_det, cls_seg], dim=1)
            else:
                merged_class = cls_det
            predictions_class.append(merged_class)
            
            # 合并 mask 预测
            # 🔥 在训练模式下，每层都有 mask；在推理模式下，使用最后一层的 mask
            if self.num_segmentation_queries > 0:
                if self.training and i < len(predictions_mask_seg):
                    # 训练模式：使用对应层的 mask
                    seg_mask_i = predictions_mask_seg[i]
                elif last_seg_mask is not None:
                    # 推理模式：使用最后一层的 mask
                    seg_mask_i = last_seg_mask
                else:
                    seg_mask_i = None
                
                if seg_mask_i is not None:
                    merged_mask = torch.cat([det_masks_zeros, seg_mask_i], dim=1)
                else:
                    merged_mask = det_masks_zeros
            else:
                merged_mask = det_masks_zeros
            predictions_mask.append(merged_mask)
            
            # 合并 boxes (reference points)
            ref_det = reference_det_tensor[i]  # (bs, nq_det, 4)
            if self.num_segmentation_queries > 0 and references_seg is not None:
                # 对于分割，如果层数不够，使用最后一层
                ref_seg_idx = min(i, len(references_seg) - 1)
                ref_seg = reference_seg_tensor[ref_seg_idx]  # (bs, nq_seg, 4)
                merged_boxes = torch.cat([ref_det, ref_seg], dim=1)
            else:
                merged_boxes = ref_det
            out_boxes_list.append(merged_boxes)
        
        # Stack out_boxes
        out_boxes = torch.stack(out_boxes_list, dim=0)  # (num_output_layers, bs, nq_total, 4)
        
        if not self.initial_pred:
            out_boxes = out_boxes[1:]
            predictions_class = predictions_class[1:]
            predictions_mask = predictions_mask[1:]
        
        # 合并最后一层的 hidden states
        # 🔥 注意：hs_det[-1] 和 hs_seg[-1] 已经经过 LayerNorm，是 (bs, nq, d) 格式
        # 这与 v1 中的 hs[-1] 格式一致（TransformerDecoder 返回时已 transpose）
        decoder_hidden_det = hs_det[-1]  # (bs, nq_det, d)
        if self.num_segmentation_queries > 0 and hs_seg is not None:
            decoder_hidden_seg = hs_seg[-1]  # (bs, nq_seg, d)
            decoder_hidden_states = torch.cat([decoder_hidden_det, decoder_hidden_seg], dim=1)
        else:
            decoder_hidden_states = decoder_hidden_det
        
        out = {
            'pred_logits': predictions_class[-1],
            'pred_masks': predictions_mask[-1],
            'pred_boxes': out_boxes[-1],
            'decoder_hidden_states': decoder_hidden_states,
            'aux_outputs': self._set_aux_loss(
                predictions_class if self.mask_classification else None,
                predictions_mask,
                out_boxes
            )
        }
        
        if self.two_stage:
            out['interm_outputs'] = interm_outputs
        
        return out, None
    
    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_seg_masks, out_boxes=None):
        """
        设置辅助损失输出
        
        与 DraftFormerDecoder (v1) 完全一致的实现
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
