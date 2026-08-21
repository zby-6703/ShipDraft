# DraftFormer/modeling/backbone/__init__.py
#swintransformer
from .swin import D2SwinTransformer
# 官方的Mambavision
from .mambavision import (
    build_mambavision_tiny_backbone,
    build_mambavision_small_backbone,
    build_mambavision_base_backbone,
    build_mambavision_large_backbone,
)
# 基于 ResNet-50，将 res4 替换为 VSSBlock 
from .hybrid_backbone import build_hybrid_backbone_v1
# Hybrid Backbone v2（添加模式 + TransformerBlock + MambaBlock）
from .hybrid_backbonev2 import build_hybrid_backbone_v2