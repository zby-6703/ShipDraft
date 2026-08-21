# ------------------------------------------------------------------------
# DraftFormer Transformer Decoder
# DETR-style decoder with task-specific queries for detection and segmentation
# Copyright (c) 2024-2025. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
# ------------------------------------------------------------------------
import logging
import fvcore.nn.weight_init as weight_init
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.layers import Conv2d
from detectron2.utils.registry import Registry
from detectron2.structures import BitMasks

from .deformable_decoder import TransformerDecoder, DeformableTransformerDecoderLayer
from ...utils.utils import MLP, gen_encoder_output_proposals, inverse_sigmoid
from ...utils import box_ops


TRANSFORMER_DECODER_REGISTRY = Registry("TRANSFORMER_MODULE")
TRANSFORMER_DECODER_REGISTRY.__doc__ = """
Registry for transformer module in DraftFormer.
"""


def build_transformer_decoder(cfg, in_channels, mask_classification=True):
    """
    Build transformer decoder from config.
    """
    name = cfg.MODEL.DraftFormer.TRANSFORMER_DECODER_NAME
    return TRANSFORMER_DECODER_REGISTRY.get(name)(cfg, in_channels, mask_classification)


@TRANSFORMER_DECODER_REGISTRY.register()
class DraftFormerDecoder(nn.Module):
    """
    DraftFormer Transformer Decoder with task-specific query allocation.
    Supports separate queries for detection and segmentation tasks.
    """
    
    @configurable
    def __init__(
            self,
            in_channels,
            mask_classification=True,
            *,
            num_classes: int,
            num_classes_seg: int = 1,  # 🔥 新增：分割任务类别数
            hidden_dim: int,
            num_queries: int,
            # 🔥【新增】检测任务查询数
            num_detection_queries: int,
            nheads: int,
            dim_feedforward: int,
            dec_layers: int,
            mask_dim: int,
            enforce_input_project: bool,
            two_stage: bool,
            initialize_box_type:bool,
            initial_pred:bool,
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
    ):
        """
        NOTE: this interface is experimental.
        Args:
            in_channels: channels of the input features
            mask_classification: whether to add mask classifier or not
            num_classes: number of classes
            hidden_dim: Transformer feature dimension
            num_queries: number of queries
            nheads: number of heads
            dim_feedforward: feature dimension in feedforward network
            enc_layers: number of Transformer encoder layers
            dec_layers: number of Transformer decoder layers
            pre_norm: whether to use pre-LayerNorm or not
            mask_dim: mask feature dimension
            enforce_input_project: add input project 1x1 conv even if input
                channels and hidden dim is identical
            d_model: transformer dimension
            dropout: dropout rate
            activation: activation function
            nhead: num heads in multi-head attention
            dec_n_points: number of sampling points in decoder
            return_intermediate_dec: return the intermediate results of decoder
            query_dim: 4 -> (x, y, w, h)
            dec_layer_share: whether to share each decoder layer
            semantic_ce_loss: use ce loss for semantic segmentation
        """
        super().__init__()

        assert mask_classification, "Only support mask classification model"
        self.mask_classification = mask_classification
        self.num_feature_levels = total_num_feature_levels
        self.initial_pred = initial_pred

        # define Transformer decoder here
        self.learn_tgt = learn_tgt
        self.num_heads = nheads
        self.num_layers = dec_layers
        self.two_stage=two_stage
        self.initialize_box_type = initialize_box_type
        self.total_num_feature_levels = total_num_feature_levels

        self.num_queries = num_queries
        self.num_detection_queries = num_detection_queries  # 🔥【新增】存储检测查询数
        self.semantic_ce_loss = semantic_ce_loss
        # learnable query features
        if not two_stage or self.learn_tgt:
            self.query_feat = nn.Embedding(num_queries, hidden_dim)
        if not two_stage and initialize_box_type == 'no':
            self.query_embed = nn.Embedding(num_queries, 4)
        if two_stage:
            self.enc_output = nn.Linear(hidden_dim, hidden_dim)
            self.enc_output_norm = nn.LayerNorm(hidden_dim)

        self.input_proj = nn.ModuleList()
        for _ in range(self.num_feature_levels):
            if in_channels != hidden_dim or enforce_input_project:
                self.input_proj.append(Conv2d(in_channels, hidden_dim, kernel_size=1))
                weight_init.c2_xavier_fill(self.input_proj[-1])
            else:
                self.input_proj.append(nn.Sequential())
        self.num_classes=num_classes
        self.num_classes_seg=num_classes_seg  # 🔥 新增：分割任务类别数
        # output FFNs
        assert self.mask_classification, "why not class embedding?"
        if self.mask_classification:
            if False:
                # 统一模式：单一分类头，输出维度为 num_classes + num_classes_seg
                total_classes = num_classes + num_classes_seg
                if self.semantic_ce_loss:
                    self.class_embed_unified = nn.Linear(hidden_dim, total_classes + 1)
                else:
                    self.class_embed_unified = nn.Linear(hidden_dim, total_classes)
                # 统一模式：所有query共享的mask预测头
                self.mask_embed_unified = MLP(hidden_dim, hidden_dim, mask_dim, 3)
            else:
                # full模式：双分类头（保持现有设计）
                if self.semantic_ce_loss:
                    self.class_embed_det = nn.Linear(hidden_dim, num_classes+1)
                    self.class_embed_seg = nn.Linear(hidden_dim, num_classes_seg+1)
                else:
                    self.class_embed_det = nn.Linear(hidden_dim, num_classes)
                    self.class_embed_seg = nn.Linear(hidden_dim, num_classes_seg)
                # full模式：只为分割任务创建mask预测头
                self.mask_embed_seg = MLP(hidden_dim, hidden_dim, mask_dim, 3)

        # init decoder
        self.decoder_norm = decoder_norm = nn.LayerNorm(hidden_dim)
        decoder_layer = DeformableTransformerDecoderLayer(hidden_dim, dim_feedforward,
                                                          dropout, activation,
                                                          self.num_feature_levels, nhead, dec_n_points)
        self.decoder = TransformerDecoder(decoder_layer, self.num_layers, decoder_norm,
                                          return_intermediate=return_intermediate_dec,
                                          d_model=hidden_dim, query_dim=query_dim,
                                          num_feature_levels=self.num_feature_levels,
                                          dec_layer_share=dec_layer_share,
                                          num_detection_queries=self.num_detection_queries,
                                          )

        self.hidden_dim = hidden_dim
        
        if False:
            # 统一模式：所有query共享的bbox预测头
            box_embed_layerlist = [MLP(hidden_dim, hidden_dim, 4, 3) for i in range(self.num_layers)]
            for _module in box_embed_layerlist:
                nn.init.constant_(_module.layers[-1].weight.data, 0)
                nn.init.constant_(_module.layers[-1].bias.data, 0)
            self.bbox_embed_unified = nn.ModuleList(box_embed_layerlist)
            # decoder使用统一的bbox_embed
            self.decoder.bbox_embed = self.bbox_embed_unified
        else:
            # full模式：只为检测任务创建bbox预测头（保持现有设计）
            _bbox_embed_det = MLP(hidden_dim, hidden_dim, 4, 3)
            nn.init.constant_(_bbox_embed_det.layers[-1].weight.data, 0)
            nn.init.constant_(_bbox_embed_det.layers[-1].bias.data, 0)
            box_embed_layerlist_det = [MLP(hidden_dim, hidden_dim, 4, 3) for i in range(self.num_layers)]
            for _module in box_embed_layerlist_det:
                nn.init.constant_(_module.layers[-1].weight.data, 0)
                nn.init.constant_(_module.layers[-1].bias.data, 0)
            self.bbox_embed_det = nn.ModuleList(box_embed_layerlist_det)
            # decoder使用检测任务的bbox_embed进行迭代优化
            self.decoder.bbox_embed = self.bbox_embed_det


    @classmethod
    def from_config(cls, cfg, in_channels, mask_classification):
        ret = {}
        ret["in_channels"] = in_channels
        ret["mask_classification"] = mask_classification

        ret["num_classes"] = cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES
        ret["num_classes_seg"] = cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES_SEG  # 🔥 从配置读取
        ret["hidden_dim"] = cfg.MODEL.DraftFormer.HIDDEN_DIM
        ret["num_queries"] = cfg.MODEL.DraftFormer.NUM_OBJECT_QUERIES
        ret["num_detection_queries"] = cfg.MODEL.DraftFormer.NUM_DETECTION_QUERIES  # 🔥【新增】
        # Transformer parameters:
        ret["nheads"] = cfg.MODEL.DraftFormer.NHEADS
        ret["dim_feedforward"] = cfg.MODEL.DraftFormer.DIM_FEEDFORWARD
        ret["dec_layers"] = cfg.MODEL.DraftFormer.DEC_LAYERS
        ret["enforce_input_project"] = cfg.MODEL.DraftFormer.ENFORCE_INPUT_PROJ
        ret["mask_dim"] = cfg.MODEL.SEM_SEG_HEAD.MASK_DIM
        ret["two_stage"] =cfg.MODEL.DraftFormer.TWO_STAGE
        ret["initialize_box_type"] = cfg.MODEL.DraftFormer.INITIALIZE_BOX_TYPE  # ['no', 'bitmask', 'mask2box']
        ret["initial_pred"] =cfg.MODEL.DraftFormer.INITIAL_PRED
        ret["learn_tgt"] = cfg.MODEL.DraftFormer.LEARN_TGT
        ret["total_num_feature_levels"] = cfg.MODEL.SEM_SEG_HEAD.TOTAL_NUM_FEATURE_LEVELS
        ret["semantic_ce_loss"] = cfg.MODEL.DraftFormer.TEST.SEMANTIC_ON and cfg.MODEL.DraftFormer.SEMANTIC_CE_LOSS
        
        # 🔥🔥【新增】Multi-Scale Deformable Attention 采样点配置
        # 注意：DraftFormerDecoder 使用 CUDA MSDeformAttn，不支持每层不同采样点
        # 如果需要每层不同采样点，请使用 DraftFormerDecoder_v2
        dec_n_points_list = getattr(cfg.MODEL.DraftFormer, 'DEC_N_POINTS_LIST', [])
        dec_n_points = getattr(cfg.MODEL.DraftFormer, 'DEC_N_POINTS', 4)
        
        if dec_n_points_list and len(dec_n_points_list) > 0:
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(
                f"⚠️ DraftFormerDecoder (v1) uses CUDA MSDeformAttn which does NOT support "
                f"variable sampling points per level. DEC_N_POINTS_LIST={dec_n_points_list} "
                f"will be IGNORED. Using uniform DEC_N_POINTS={dec_n_points} instead. "
                f"To use variable sampling points, switch to DraftFormerDecoder_v2."
            )
        
        ret["dec_n_points"] = dec_n_points

        return ret

    def get_valid_ratio(self, mask):
        _, H, W = mask.shape
        valid_H = torch.sum(~mask[:, :, 0], 1)
        valid_W = torch.sum(~mask[:, 0, :], 1)
        valid_ratio_h = valid_H.float() / H
        valid_ratio_w = valid_W.float() / W
        valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
        return valid_ratio

    def forward(self, x, mask_features, masks, targets=None):
        """
        :param x: input, a list of multi-scale feature
        :param mask_features: is the per-pixel embeddings with resolution 1/4 of the original image,
        obtained by fusing backbone encoder encoded features. This is used to produce binary masks.
        :param masks: mask in the original image
        :param targets: ground truth targets (unused, kept for API compatibility)
        """
        assert len(x) == self.num_feature_levels
        device = x[0].device
        size_list = []
        # disable mask, it does not affect performance
        enable_mask = 0
        if masks is not None:
            for src in x:
                if src.size(2) % 32 or src.size(3) % 32:
                    enable_mask = 1
        if enable_mask == 0:
            masks = [torch.zeros((src.size(0), src.size(2), src.size(3)), device=src.device, dtype=torch.bool) for src in x]
        src_flatten = []
        mask_flatten = []
        spatial_shapes = []
        for i in range(self.num_feature_levels):
            idx = self.num_feature_levels - 1 - i
            bs, c, h, w = x[idx].shape
            size_list.append(x[i].shape[-2:])
            spatial_shapes.append(x[idx].shape[-2:])
            src_flatten.append(self.input_proj[idx](x[idx]).flatten(2).transpose(1, 2))
            mask_flatten.append(masks[i].flatten(1))
        src_flatten = torch.cat(src_flatten, 1)  # bs, \sum{hxw}, c
        mask_flatten = torch.cat(mask_flatten, 1)  # bs, \sum{hxw}
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=src_flatten.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
        valid_ratios = torch.stack([self.get_valid_ratio(m) for m in masks], 1)

        predictions_class = []
        predictions_mask = []
        if self.two_stage:
            output_memory, output_proposals = gen_encoder_output_proposals(src_flatten, mask_flatten, spatial_shapes)
            output_memory = self.enc_output_norm(self.enc_output(output_memory))
            
            if False:
                enc_outputs_class_unselected = self.class_embed_unified(output_memory)
                enc_outputs_coord_unselected = self.bbox_embed_unified[0](output_memory) + output_proposals
            else:
                enc_outputs_class_unselected = self.class_embed_det(output_memory)
                enc_outputs_coord_unselected = self.bbox_embed_det[0](output_memory) + output_proposals  # (bs, \sum{hw}, 4) unsigmoid
            
            topk = self.num_queries
            topk_proposals = torch.topk(enc_outputs_class_unselected.max(-1)[0], topk, dim=1)[1]
            refpoint_embed_undetach = torch.gather(
                enc_outputs_coord_unselected,
                1,
                topk_proposals.unsqueeze(-1).repeat(1, 1, 4)
            )  # unsigmoid
            refpoint_embed = refpoint_embed_undetach.detach()

            tgt_undetach = torch.gather(
                output_memory,
                1,
                topk_proposals.unsqueeze(-1).repeat(1, 1, self.hidden_dim)
            )

            decoder_input = tgt_undetach.transpose(0, 1)
            decoder_output = self.decoder_norm(decoder_input).transpose(0, 1)
            
            if False:
                interm_outputs_class = self.class_embed_unified(decoder_output)
            else:
                interm_outputs_class = self.class_embed_det(decoder_output)
            
            bs, nq, _ = decoder_output.shape
            h, w = mask_features.shape[-2:]
            interm_outputs_mask = torch.zeros(
                bs, nq, h, w,
                device=mask_features.device,
                dtype=mask_features.dtype
            )

            tgt = tgt_undetach.detach()
            if self.learn_tgt:
                tgt = self.query_feat.weight[None].repeat(bs, 1, 1)

            interm_outputs = dict()
            interm_outputs['pred_logits'] = interm_outputs_class
            interm_outputs['pred_boxes'] = refpoint_embed_undetach.sigmoid()
            interm_outputs['pred_masks'] = interm_outputs_mask

            if self.initialize_box_type != 'no':
                # 保持 two-stage proposals 的检测先验，不再基于掩码做额外转换
                refpoint_embed = refpoint_embed.detach()
        elif not self.two_stage:
            tgt = self.query_feat.weight[None].repeat(bs, 1, 1)
            refpoint_embed = self.query_embed.weight[None].repeat(bs, 1, 1)

        tgt_mask = None

        # direct prediction from the matching part in the beginning
        if self.initial_pred:
            outputs_class, outputs_mask = self.forward_prediction_heads(
                tgt.transpose(0, 1), mask_features, self.training
            )
            predictions_class.append(outputs_class)
            predictions_mask.append(outputs_mask)

        hs, references = self.decoder(
            tgt=tgt.transpose(0, 1),
            memory=src_flatten.transpose(0, 1),
            memory_key_padding_mask=mask_flatten,
            pos=None,
            refpoints_unsigmoid=refpoint_embed.transpose(0, 1),
            level_start_index=level_start_index,
            spatial_shapes=spatial_shapes,
            valid_ratios=valid_ratios,
            tgt_mask=tgt_mask
        )
        for i, output in enumerate(hs):
            outputs_class, outputs_mask = self.forward_prediction_heads(
                output.transpose(0, 1),
                mask_features,
                self.training or (i == len(hs) - 1)
            )
            predictions_class.append(outputs_class)
            predictions_mask.append(outputs_mask)

        reference_tensor = torch.stack(references, dim=0)
        if self.initial_pred:
            out_boxes = reference_tensor
            assert len(predictions_class) == self.num_layers + 1
        else:
            out_boxes = reference_tensor[1:]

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
        return out, None

    def forward_prediction_heads(self, output, mask_features, pred_mask=True):
        """Predict class logits and masks."""
        decoder_output = self.decoder_norm(output).transpose(0, 1)  # (bs, total_queries, hidden_dim)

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
            total_queries = decoder_output.shape[1]
            if self.num_detection_queries is None:
                det_total = total_queries
            else:
                det_total = min(self.num_detection_queries, total_queries)

            decoder_output_det = decoder_output[:, :det_total, :]
            decoder_output_seg = decoder_output[:, det_total:, :]

            outputs_class_det = self.class_embed_det(decoder_output_det)
            if decoder_output_seg.shape[1] > 0:
                outputs_class_seg = self.class_embed_seg(decoder_output_seg)
                num_cls_det = outputs_class_det.shape[-1]
                num_cls_seg = outputs_class_seg.shape[-1]
                if num_cls_det > num_cls_seg:
                    outputs_class_seg = F.pad(outputs_class_seg, (0, num_cls_det - num_cls_seg), value=-10.0)
                elif num_cls_seg > num_cls_det:
                    outputs_class_det = F.pad(outputs_class_det, (0, num_cls_seg - num_cls_det), value=-10.0)
                outputs_class = torch.cat([outputs_class_det, outputs_class_seg], dim=1)
            else:
                outputs_class = outputs_class_det

            outputs_mask = None
            if pred_mask:
                bs = decoder_output_det.shape[0]
                h, w = mask_features.shape[-2:]
                det_masks = torch.zeros(
                    bs, det_total, h, w,
                    device=mask_features.device,
                    dtype=mask_features.dtype
                )
                if decoder_output_seg.shape[1] > 0:
                    mask_embed_seg = self.mask_embed_seg(decoder_output_seg)
                    seg_masks = torch.einsum("bqc,bchw->bqhw", mask_embed_seg, mask_features)
                    outputs_mask = torch.cat([det_masks, seg_masks], dim=1)
                else:
                    outputs_mask = det_masks

            return outputs_class, outputs_mask

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_seg_masks, out_boxes=None):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        # 🔥【修改】outputs_class现在是张量列表
        if out_boxes is None:
            return [
                {
                    "pred_logits": a,
                    "pred_masks": b
                }
                for a, b in zip(outputs_class[:-1], outputs_seg_masks[:-1])
            ]
        else:
            return [
                {
                    "pred_logits": a,
                    "pred_masks": b, 
                    "pred_boxes": c
                }
                for a, b, c in zip(outputs_class[:-1], outputs_seg_masks[:-1], out_boxes[:-1])
            ]