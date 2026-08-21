# ------------------------------------------------------------------------
# Classic PANet Pixel Decoder for DraftFormer
# Pure PANet (Path Aggregation Network) implementation as baseline
# ------------------------------------------------------------------------
# Reference: Path Aggregation Network for Instance Segmentation (CVPR 2018)
# https://arxiv.org/abs/1803.01534
#
# Key Features:
# 1. FPN Top-Down pathway: Build feature pyramid from backbone
# 2. PANet Bottom-Up pathway: Enhance low-level features with high-level semantics
# 3. Simple Conv layers for feature fusion (no CSP, no RepVGG)
# 4. Standard lateral connections with 1x1 conv
# ------------------------------------------------------------------------

import math
import logging
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast

import fvcore.nn.weight_init as weight_init
from detectron2.config import configurable
from detectron2.layers import Conv2d, ShapeSpec, get_norm
from detectron2.modeling import SEM_SEG_HEADS_REGISTRY


__all__ = ['PANetPixelDecoder']


logger = logging.getLogger(__name__)


# ==============================================================================
#  Basic Building Blocks
# ==============================================================================

class ConvBNReLU(nn.Module):
    """Standard Conv + BatchNorm + ReLU block."""
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        kernel_size: int = 3, 
        stride: int = 1, 
        padding: int = 1,
        groups: int = 1,
        bias: bool = False,
        norm: str = "BN",
        activation: str = "ReLU"
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, groups=groups, bias=bias
        )
        
        # Normalization
        if norm == "BN":
            self.norm = nn.BatchNorm2d(out_channels)
        elif norm == "GN":
            self.norm = nn.GroupNorm(32, out_channels)
        elif norm == "LN":
            self.norm = nn.LayerNorm(out_channels)
        else:
            self.norm = nn.Identity()
        
        # Activation
        if activation == "ReLU":
            self.act = nn.ReLU(inplace=True)
        elif activation == "SiLU":
            self.act = nn.SiLU(inplace=True)
        elif activation == "GELU":
            self.act = nn.GELU()
        else:
            self.act = nn.Identity()
    
    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class LateralConnection(nn.Module):
    """
    Lateral connection for FPN: 1x1 conv to reduce channels.
    """
    
    def __init__(self, in_channels: int, out_channels: int, norm: str = "BN"):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        
        if norm == "BN":
            self.norm = nn.BatchNorm2d(out_channels)
        elif norm == "GN":
            self.norm = nn.GroupNorm(32, out_channels)
        else:
            self.norm = nn.Identity()
    
    def forward(self, x):
        return self.norm(self.conv(x))


class FPNFusionBlock(nn.Module):
    """
    FPN fusion block: 3x3 conv after element-wise addition.
    Reduces aliasing effect from upsampling.
    """
    
    def __init__(self, channels: int, norm: str = "BN"):
        super().__init__()
        self.conv = ConvBNReLU(channels, channels, 3, 1, 1, norm=norm)
    
    def forward(self, x):
        return self.conv(x)


class PANetFusionBlock(nn.Module):
    """
    PANet Bottom-Up fusion block.
    After downsampling and addition, apply 3x3 conv.
    """
    
    def __init__(self, channels: int, norm: str = "BN"):
        super().__init__()
        # Downsample conv (stride=2)
        self.downsample = ConvBNReLU(channels, channels, 3, 2, 1, norm=norm)
        # Fusion conv after addition
        self.fusion = ConvBNReLU(channels, channels, 3, 1, 1, norm=norm)
    
    def forward(self, low_feat, high_feat):
        """
        Args:
            low_feat: Lower level feature (higher resolution)
            high_feat: Higher level feature (lower resolution)
        Returns:
            Fused feature at lower resolution
        """
        # Downsample low-level feature
        low_down = self.downsample(low_feat)
        # Element-wise addition
        fused = low_down + high_feat
        # Apply fusion conv
        return self.fusion(fused)


# ==============================================================================
#  Classic PANet Encoder
# ==============================================================================

class ClassicPANetEncoder(nn.Module):
    """
    Classic PANet (Path Aggregation Network) Encoder.
    
    Architecture:
    1. Lateral connections: Reduce backbone channels to hidden_dim
    2. FPN Top-Down: Build feature pyramid with upsampling + addition
    3. PANet Bottom-Up: Enhance features with downsampling + addition
    4. Stride-4 branch: Generate high-resolution mask features
    
    Input: [C3, C4, C5] from backbone (stride=8, 16, 32)
    Output: 
        - Multi-scale features [P3, P4, P5] for decoder
        - Mask features at stride=4 for mask prediction
    """
    
    def __init__(
        self,
        in_channels: List[int] = [512, 1024, 2048],
        feat_strides: List[int] = [8, 16, 32],
        hidden_dim: int = 256,
        norm: str = "BN",
        stride4_channels: int = 256,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.num_levels = len(in_channels)
        
        # ==================================================================
        # 1. Lateral connections: Reduce channels to hidden_dim
        # ==================================================================
        self.lateral_convs = nn.ModuleList()
        for in_ch in in_channels:
            self.lateral_convs.append(
                LateralConnection(in_ch, hidden_dim, norm=norm)
            )
        
        # ==================================================================
        # 2. FPN Top-Down pathway: Upsample + Add + Conv
        # ==================================================================
        # After lateral connection, apply 3x3 conv to reduce aliasing
        self.fpn_convs = nn.ModuleList()
        for _ in range(self.num_levels):
            self.fpn_convs.append(
                FPNFusionBlock(hidden_dim, norm=norm)
            )
        
        # ==================================================================
        # 3. PANet Bottom-Up pathway: Downsample + Add + Conv
        # ==================================================================
        self.panet_blocks = nn.ModuleList()
        for _ in range(self.num_levels - 1):
            self.panet_blocks.append(
                PANetFusionBlock(hidden_dim, norm=norm)
            )
        
        # ==================================================================
        # 4. Stride-4 branch for mask features
        # ==================================================================
        # Project stride-4 backbone feature
        self.stride4_lateral = LateralConnection(stride4_channels, hidden_dim, norm=norm)
        
        # Fusion after upsampling P3 and adding with stride-4 feature
        self.stride4_fusion = nn.Sequential(
            ConvBNReLU(hidden_dim, hidden_dim, 3, 1, 1, norm=norm),
            ConvBNReLU(hidden_dim, hidden_dim, 3, 1, 1, norm=norm),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(
        self, 
        feats: List[torch.Tensor], 
        stride4_feat: Optional[torch.Tensor] = None
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Forward pass.
        
        Args:
            feats: List of backbone features [C3, C4, C5] (stride=8, 16, 32)
            stride4_feat: Backbone feature at stride=4 (e.g., res2)
        
        Returns:
            multi_scale_features: [P3, P4, P5] for decoder (stride=8, 16, 32)
            mask_features: High-resolution features at stride=4
        """
        assert len(feats) == self.num_levels
        
        # ==================================================================
        # Step 1: Apply lateral connections
        # ==================================================================
        laterals = [self.lateral_convs[i](feats[i]) for i in range(self.num_levels)]
        # laterals = [L3, L4, L5] at stride=[8, 16, 32]
        
        # ==================================================================
        # Step 2: FPN Top-Down pathway
        # Build feature pyramid: P5 -> P4 -> P3
        # ==================================================================
        # Start from the highest level (lowest resolution)
        fpn_features = [None] * self.num_levels
        fpn_features[-1] = self.fpn_convs[-1](laterals[-1])  # P5
        
        for i in range(self.num_levels - 2, -1, -1):
            # Upsample higher level feature
            upsampled = F.interpolate(
                fpn_features[i + 1], 
                scale_factor=2.0, 
                mode='nearest'
            )
            # Element-wise addition with lateral feature
            fpn_features[i] = self.fpn_convs[i](laterals[i] + upsampled)
        
        # fpn_features = [P3, P4, P5] at stride=[8, 16, 32]
        
        # ==================================================================
        # Step 3: Stride-4 branch (before bottom-up to use P3)
        # ==================================================================
        p3 = fpn_features[0]  # P3 at stride=8
        
        if stride4_feat is not None:
            # Project stride-4 feature
            stride4_lateral = self.stride4_lateral(stride4_feat)
            # Upsample P3 from stride=8 to stride=4
            p3_upsampled = F.interpolate(p3, scale_factor=2.0, mode='nearest')
            # Element-wise addition
            mask_features = stride4_lateral + p3_upsampled
            # Apply fusion convs
            mask_features = self.stride4_fusion(mask_features)
        else:
            # If no stride-4 feature, just upsample P3
            mask_features = F.interpolate(p3, scale_factor=2.0, mode='nearest')
            mask_features = self.stride4_fusion(mask_features)
        
        # ==================================================================
        # Step 4: PANet Bottom-Up pathway
        # Enhance features: N3 -> N4 -> N5
        # ==================================================================
        panet_features = [fpn_features[0]]  # Start with P3 as N3
        
        for i in range(self.num_levels - 1):
            # Fuse current level with next FPN level
            n_feat = self.panet_blocks[i](panet_features[-1], fpn_features[i + 1])
            panet_features.append(n_feat)
        
        # panet_features = [N3, N4, N5] at stride=[8, 16, 32]
        
        return panet_features, mask_features


# ==============================================================================
#  DraftFormer Pixel Decoder Wrapper
# ==============================================================================

@SEM_SEG_HEADS_REGISTRY.register()
class PANetPixelDecoder(nn.Module):
    """
    Classic PANet Pixel Decoder for DraftFormer.
    
    This is a pure PANet implementation as baseline for comparison.
    Uses standard FPN + PANet architecture without:
    - CSPRepLayer (RT-DETR style)
    - AIFI Transformer
    - Complex fusion blocks
    
    Architecture:
    1. Lateral connections (1x1 conv) to reduce backbone channels
    2. FPN Top-Down: Upsample + Add + 3x3 Conv
    3. PANet Bottom-Up: Downsample + Add + 3x3 Conv
    4. Stride-4 branch for high-resolution mask features
    
    Input features: res2, res3, res4, res5 (stride=4, 8, 16, 32)
    Output: 
        - mask_features: stride=4 high-resolution features for mask prediction
        - multi_scale_features: [P3, P4, P5] for transformer decoder
    """
    
    @configurable
    def __init__(
        self,
        input_shape: Dict[str, ShapeSpec],
        *,
        hidden_dim: int,
        mask_dim: int,
        norm: str,
        transformer_in_features: List[str],
        common_stride: int,
        num_feature_levels: int,
        total_num_feature_levels: int,
        feature_order: str,
    ):
        super().__init__()
        
        # Store configuration
        self.hidden_dim = hidden_dim
        self.mask_dim = mask_dim
        self.common_stride = common_stride
        self.num_feature_levels = num_feature_levels
        self.total_num_feature_levels = total_num_feature_levels
        self.feature_order = feature_order
        
        # Input features configuration
        input_shape_sorted = sorted(input_shape.items(), key=lambda x: x[1].stride)
        self.in_features = [k for k, v in input_shape_sorted]
        self.feature_strides = [v.stride for k, v in input_shape_sorted]
        self.feature_channels = [v.channels for k, v in input_shape_sorted]
        
        # Transformer input features (typically res3, res4, res5)
        self.transformer_in_features = transformer_in_features
        transformer_in_channels = [input_shape[f].channels for f in transformer_in_features]
        self.transformer_feature_strides = [input_shape[f].stride for f in transformer_in_features]
        
        # Get stride-4 feature info (res2)
        stride4_feature = [k for k, v in input_shape_sorted if v.stride == 4]
        if stride4_feature:
            self.stride4_feature_name = stride4_feature[0]
            stride4_channels = input_shape[self.stride4_feature_name].channels
        else:
            self.stride4_feature_name = None
            stride4_channels = hidden_dim
        
        # Convert norm string for internal use
        internal_norm = "BN" if norm == "BN" else "GN" if norm == "GN" else "BN"
        
        # Build Classic PANet Encoder
        self.panet_encoder = ClassicPANetEncoder(
            in_channels=transformer_in_channels,
            feat_strides=self.transformer_feature_strides,
            hidden_dim=hidden_dim,
            norm=internal_norm,
            stride4_channels=stride4_channels,
        )
        
        # Mask feature projection (hidden_dim -> mask_dim)
        self.mask_features_proj = Conv2d(
            hidden_dim,
            mask_dim,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        weight_init.c2_xavier_fill(self.mask_features_proj)
        
        # For additional downsampled features (if total > transformer levels)
        self.transformer_num_feature_levels = len(transformer_in_features)
        if self.total_num_feature_levels > self.transformer_num_feature_levels:
            extra_proj_list = []
            in_channels = hidden_dim
            for _ in range(self.total_num_feature_levels - self.transformer_num_feature_levels):
                extra_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
                in_channels = hidden_dim
            self.extra_proj = nn.ModuleList(extra_proj_list)
        else:
            self.extra_proj = None
        
        self._reset_parameters()
        
        logger.info(f"PANetPixelDecoder initialized:")
        logger.info(f"  - Input features: {self.transformer_in_features}")
        logger.info(f"  - Hidden dim: {hidden_dim}")
        logger.info(f"  - Mask dim: {mask_dim}")
        logger.info(f"  - Feature order: {feature_order}")

    def _reset_parameters(self):
        """Initialize extra projection weights."""
        if self.extra_proj is not None:
            for proj in self.extra_proj:
                nn.init.xavier_uniform_(proj[0].weight, gain=1)
                nn.init.constant_(proj[0].bias, 0)

    @classmethod
    def from_config(cls, cfg, input_shape: Dict[str, ShapeSpec]):
        ret = {}
        ret["input_shape"] = {
            k: v for k, v in input_shape.items() if k in cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES
        }
        
        # Basic dimensions
        ret["hidden_dim"] = cfg.MODEL.SEM_SEG_HEAD.CONVS_DIM
        ret["mask_dim"] = cfg.MODEL.SEM_SEG_HEAD.MASK_DIM
        ret["norm"] = cfg.MODEL.SEM_SEG_HEAD.NORM
        
        # Feature config
        ret["transformer_in_features"] = cfg.MODEL.SEM_SEG_HEAD.DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES
        ret["common_stride"] = cfg.MODEL.SEM_SEG_HEAD.COMMON_STRIDE
        ret["total_num_feature_levels"] = cfg.MODEL.SEM_SEG_HEAD.TOTAL_NUM_FEATURE_LEVELS
        ret["num_feature_levels"] = cfg.MODEL.SEM_SEG_HEAD.NUM_FEATURE_LEVELS
        ret["feature_order"] = cfg.MODEL.SEM_SEG_HEAD.FEATURE_ORDER
        
        return ret

    @autocast(device_type='cuda', enabled=False)
    def forward_features(self, features, masks=None):
        """
        Forward pass.
        
        Args:
            features: Dict of backbone features {name: tensor}
            masks: Optional masks (not used in this implementation)
        
        Returns:
            mask_features: High-resolution features at stride=4 [B, mask_dim, H/4, W/4]
            transformer_encoder_features: Placeholder for compatibility (same as first multi-scale feature)
            multi_scale_features: [P3, P4, P5] features for decoder
        """
        # Extract transformer input features [C3, C4, C5]
        transformer_feats = [features[f].float() for f in self.transformer_in_features]
        
        # Get stride-4 feature if available
        if self.stride4_feature_name and self.stride4_feature_name in features:
            stride4_feat = features[self.stride4_feature_name].float()
        else:
            stride4_feat = None
        
        # Run PANet encoder
        multi_scale_features, mask_features_raw = self.panet_encoder(
            transformer_feats, stride4_feat
        )
        
        # Project mask features to mask_dim
        mask_features = self.mask_features_proj(mask_features_raw)
        
        # Handle additional downsampled features if needed
        if self.extra_proj is not None:
            src = multi_scale_features[-1]  # P5 (stride=32)
            for proj in self.extra_proj:
                src = proj(src)
                multi_scale_features.append(src)
        
        # Reorder features based on feature_order configuration
        if self.feature_order == 'low2high':
            # low resolution first: [P5, P4, P3] -> [stride32, stride16, stride8]
            multi_scale_features = multi_scale_features[::-1]
        # else 'high2low': already [P3, P4, P5] -> [stride8, stride16, stride32]
        
        # Return format compatible with DraftFormer decoder
        return mask_features, multi_scale_features[0], multi_scale_features

    def forward(self, features, targets=None):
        """Wrapper for forward_features."""
        return self.forward_features(features)
