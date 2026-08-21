# ------------------------------------------------------------------------
# DraftFormer Head Module
# Combines pixel decoder and transformer decoder for multi-task prediction
# Copyright (c) 2024-2025. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
# ------------------------------------------------------------------------
import logging
from typing import Callable, Dict, List, Optional, Tuple, Union

from torch import nn

from detectron2.config import configurable
from detectron2.layers import Conv2d, ShapeSpec, get_norm
from detectron2.modeling import SEM_SEG_HEADS_REGISTRY

from ..transformer_decoder.draftformer_decoder import build_transformer_decoder
from ..pixel_decoder.draftformer_encoder import build_pixel_decoder


@SEM_SEG_HEADS_REGISTRY.register()
class DraftFormerHead(nn.Module):
    """
    DraftFormer head that combines pixel decoder and transformer decoder.
    Outputs multi-scale features for detection and segmentation tasks.
    """
    
    @configurable
    def __init__(
        self,
        input_shape: Dict[str, ShapeSpec],
        *,
        num_classes: int,
        num_classes_seg: int = 1,  # 🔥【新增】分割任务类别数
        pixel_decoder: nn.Module,
        loss_weight: float = 1.0,
        ignore_value: int = -1,
        transformer_predictor: nn.Module,
    ):
        """
        Args:
            input_shape: shapes (channels and stride) of the input features
            num_classes: number of classes to predict (detection task)
            num_classes_seg: number of classes for segmentation task
            pixel_decoder: the pixel decoder module
            loss_weight: loss weight
            ignore_value: category id to be ignored during training.
            transformer_predictor: the transformer decoder that makes prediction
            transformer_in_feature: input feature name to the transformer_predictor
        """
        super().__init__()
        input_shape = sorted(input_shape.items(), key=lambda x: x[1].stride)
        self.in_features = [k for k, v in input_shape]
        self.ignore_value = ignore_value
        self.common_stride = 4
        self.loss_weight = loss_weight

        self.pixel_decoder = pixel_decoder
        self.predictor = transformer_predictor

        self.num_classes = num_classes
        self.num_classes_seg = num_classes_seg  # 🔥【新增】

    @classmethod
    def from_config(cls, cfg, input_shape: Dict[str, ShapeSpec]):
        transformer_predictor_in_channels = cfg.MODEL.SEM_SEG_HEAD.CONVS_DIM

        return {
            "input_shape": {
                k: v for k, v in input_shape.items() if k in cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES
            },
            "ignore_value": cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE,
            "num_classes": cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES,
            "num_classes_seg": cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES_SEG,  # 🔥【新增】
            "pixel_decoder": build_pixel_decoder(cfg, input_shape),
            "loss_weight": cfg.MODEL.SEM_SEG_HEAD.LOSS_WEIGHT,
            "transformer_predictor": build_transformer_decoder(
                cfg,
                transformer_predictor_in_channels,
                mask_classification=True,
            ),
        }

    def forward(self, features, mask=None,targets=None):
        return self.layers(features, mask,targets=targets)

    def layers(self, features, mask=None,targets=None):
        mask_features, transformer_encoder_features, multi_scale_features = self.pixel_decoder.forward_features(features, mask)

        predictions = self.predictor(multi_scale_features, mask_features, mask, targets=targets)
        
        # 将 multi_scale_features 添加到输出，供后续组件使用
        # predictor返回的是tuple (outputs_dict, mask_dict)
        if isinstance(predictions, tuple):
            outputs_dict, mask_dict = predictions
            outputs_dict["multi_scale_features"] = multi_scale_features
            return outputs_dict, mask_dict
        else:
            # 如果是dict，直接添加
            predictions["multi_scale_features"] = multi_scale_features
            return predictions
