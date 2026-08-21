# ------------------------------------------------------------------------
# Hybrid Encoder for DraftFormer
# Based on RT-DETRv2 HybridEncoder architecture
# Modified to adapt DraftFormer's pixel decoder interface
# ------------------------------------------------------------------------
# Key Features:
# 1. AIFI (Attention-based Intra-scale Feature Interaction) on highest resolution
# 2. CCFF (Cross-scale Feature Fusion) with Top-Down then Bottom-Up paths
# 3. Additional branch for stride=4 feature fusion (for DraftFormer mask features)
# ------------------------------------------------------------------------

import copy
import math
import logging
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import xavier_uniform_, constant_, uniform_, normal_
from torch.amp import autocast

import fvcore.nn.weight_init as weight_init
from detectron2.config import configurable
from detectron2.layers import Conv2d, ShapeSpec, get_norm
from detectron2.modeling import SEM_SEG_HEADS_REGISTRY


__all__ = ['HybridEncoderPixelDecoder']


# ==============================================================================
#  Utility Functions
# ==============================================================================

def get_activation(act: str, inplace: bool = True):
    """Get activation function by name."""
    if act is None:
        return nn.Identity()
    elif act == 'silu':
        return nn.SiLU(inplace=inplace)
    elif act == 'relu':
        return nn.ReLU(inplace=inplace)
    elif act == 'leaky_relu':
        return nn.LeakyReLU(0.1, inplace=inplace)
    elif act == 'gelu':
        return nn.GELU()
    else:
        raise RuntimeError(f"Unknown activation: {act}")


def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
    """
    Build 2D sine-cosine position embedding.
    
    Args:
        w: width
        h: height  
        embed_dim: embedding dimension (must be divisible by 4)
        temperature: temperature for the position encoding
    
    Returns:
        pos_embed: [1, H*W, embed_dim]
    """
    grid_w = torch.arange(int(w), dtype=torch.float32)
    grid_h = torch.arange(int(h), dtype=torch.float32)
    grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
    
    assert embed_dim % 4 == 0, \
        'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
    pos_dim = embed_dim // 4
    omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
    omega = 1. / (temperature ** omega)

    out_w = grid_w.flatten()[..., None] @ omega[None]
    out_h = grid_h.flatten()[..., None] @ omega[None]

    return torch.cat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]


# ==============================================================================
#  Basic Building Blocks
# ==============================================================================

class ConvNormLayer(nn.Module):
    """Convolution + Normalization + Activation layer."""
    
    def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
        super().__init__()
        self.conv = nn.Conv2d(
            ch_in, 
            ch_out, 
            kernel_size, 
            stride, 
            padding=(kernel_size - 1) // 2 if padding is None else padding, 
            bias=bias
        )
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class RepVggBlock(nn.Module):
    """
    RepVGG Block with multi-branch training and single-branch inference.
    
    Training: 3x3 conv + 1x1 conv (+ identity if ch_in == ch_out)
    Inference: Single fused 3x3 conv for faster speed
    
    Reference: RepVGG: Making VGG-style ConvNets Great Again (CVPR 2021)
    """
    
    def __init__(self, ch_in, ch_out, act='relu'):
        super().__init__()
        self.ch_in = ch_in
        self.ch_out = ch_out
        self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
        self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        if hasattr(self, 'conv'):
            y = self.conv(x)
        else:
            y = self.conv1(x) + self.conv2(x)
        return self.act(y)

    def convert_to_deploy(self):
        """Fuse multi-branch to single conv for deployment."""
        if not hasattr(self, 'conv'):
            self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv.weight.data = kernel
        self.conv.bias.data = bias

    def get_equivalent_kernel_bias(self):
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

    def _pad_1x1_to_3x3_tensor(self, kernel1x1):
        if kernel1x1 is None:
            return 0
        else:
            return F.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch: ConvNormLayer):
        if branch is None:
            return 0, 0
        kernel = branch.conv.weight
        running_mean = branch.norm.running_mean
        running_var = branch.norm.running_var
        gamma = branch.norm.weight
        beta = branch.norm.bias
        eps = branch.norm.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std


class CSPRepLayer(nn.Module):
    """
    CSP (Cross Stage Partial) Layer with RepVGG blocks.
    
    Structure:
        Input -> Conv1 -> Bottlenecks -> |
                                         | -> Add -> Conv3 -> Output
              -> Conv2 ----------------> |
    
    Note: Uses Add (not Concat) following RT-DETRv2's implementation
    """
    
    def __init__(self, in_channels, out_channels, num_blocks=3, expansion=1.0, bias=None, act="silu"):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
        self.conv2 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
        self.bottlenecks = nn.Sequential(*[
            RepVggBlock(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
        ])
        if hidden_channels != out_channels:
            self.conv3 = ConvNormLayer(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
        else:
            self.conv3 = nn.Identity()

    def forward(self, x):
        x_1 = self.conv1(x)
        x_1 = self.bottlenecks(x_1)
        x_2 = self.conv2(x)
        return self.conv3(x_1 + x_2)


# ==============================================================================
#  Transformer Components for AIFI
# ==============================================================================

class TransformerEncoderLayer(nn.Module):
    """
    Standard Transformer Encoder Layer with Post-Norm.
    Used for AIFI (Attention-based Intra-scale Feature Interaction).
    """
    
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, 
                 activation="relu", normalize_before=False):
        super().__init__()
        self.normalize_before = normalize_before

        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = get_activation(activation)

    @staticmethod
    def with_pos_embed(tensor, pos_embed):
        return tensor if pos_embed is None else tensor + pos_embed

    def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
        residual = src
        if self.normalize_before:
            src = self.norm1(src)
        q = k = self.with_pos_embed(src, pos_embed)
        src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

        src = residual + self.dropout1(src)
        if not self.normalize_before:
            src = self.norm1(src)

        residual = src
        if self.normalize_before:
            src = self.norm2(src)
        src = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = residual + self.dropout2(src)
        if not self.normalize_before:
            src = self.norm2(src)
        return src


class TransformerEncoder(nn.Module):
    """Stack of Transformer Encoder Layers."""
    
    def __init__(self, encoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
        output = src
        for layer in self.layers:
            output = layer(output, src_mask=src_mask, pos_embed=pos_embed)

        if self.norm is not None:
            output = self.norm(output)
        return output


# ==============================================================================
#  RT-DETRv2 Style Hybrid Encoder
# ==============================================================================

class HybridEncoder(nn.Module):
    """
    RT-DETRv2 Style Hybrid Encoder with AIFI + CCFF.
    
    Architecture:
    1. Input projection: Convert backbone features to unified hidden_dim
    2. AIFI: Transformer encoder on specified scale (usually highest level)
    3. CCFF Top-Down: F5 -> (fuse with S4) -> (fuse with S3)
       - After fusing with S3, split into two branches:
         a) Branch for stride=4: Upsample and add with backbone stride=4 feature
         b) Continue with CCFF Bottom-Up
    4. CCFF Bottom-Up: -> (fuse, downsample) -> -> (fuse, downsample) ->
    
    Input: [S3, S4, S5] from backbone (stride=8, 16, 32)
    Output: Multi-scale features for DraftFormer decoder + mask_features for mask prediction
    """
    
    def __init__(
        self,
        in_channels=[512, 1024, 2048],
        feat_strides=[8, 16, 32],
        hidden_dim=256,
        nhead=8,
        dim_feedforward=1024,
        dropout=0.0,
        enc_act='gelu',
        use_encoder_idx=[2],
        num_encoder_layers=1,
        pe_temperature=10000,
        expansion=1.0,
        depth_mult=1.0,
        act='silu',
        eval_spatial_size=None,
        # Additional params for stride=4 feature
        stride4_channels=256,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = use_encoder_idx
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size
        self.out_channels = [hidden_dim for _ in range(len(in_channels))]
        self.out_strides = feat_strides
        
        # Channel projection for backbone features [S3, S4, S5]
        self.input_proj = nn.ModuleList()
        for in_channel in in_channels:
            proj = nn.Sequential(OrderedDict([
                ('conv', nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False)),
                ('norm', nn.BatchNorm2d(hidden_dim))
            ]))
            self.input_proj.append(proj)

        # AIFI: Transformer encoder on specified scale
        encoder_layer = TransformerEncoderLayer(
            hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=enc_act
        )
        self.encoder = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) 
            for _ in range(len(use_encoder_idx))
        ])

        # ==================================================================
        # CCFF Top-Down Path: F5 -> lateral_conv -> upsample + S4 -> fpn_block
        # ==================================================================
        self.lateral_convs = nn.ModuleList()
        self.fpn_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1, 0, -1):
            self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act))
            self.fpn_blocks.append(
                CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
            )

        # ==================================================================
        # CCFF Bottom-Up Path: N3 -> downsample + inner_out -> pan_block
        # ==================================================================
        self.downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            self.downsample_convs.append(
                ConvNormLayer(hidden_dim, hidden_dim, 3, 2, act=act)
            )
            self.pan_blocks.append(
                CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
            )

        # ==================================================================
        # Stride-4 Feature Branch: For DraftFormer mask_features
        # After top-down fusion with S3, upsample and add with stride=4 feature
        # ==================================================================
        self.stride4_proj = nn.Sequential(OrderedDict([
            ('conv', nn.Conv2d(stride4_channels, hidden_dim, kernel_size=1, bias=False)),
            ('norm', nn.BatchNorm2d(hidden_dim))
        ]))
        
        # Fusion layer for stride=4 feature
        self.stride4_fusion = nn.Sequential(
            ConvNormLayer(hidden_dim, hidden_dim, 3, 1, act=act),
            ConvNormLayer(hidden_dim, hidden_dim, 3, 1, act=act)
        )

        self._reset_parameters()

    def _reset_parameters(self):
        if self.eval_spatial_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                pos_embed = build_2d_sincos_position_embedding(
                    self.eval_spatial_size[1] // stride, 
                    self.eval_spatial_size[0] // stride,
                    self.hidden_dim, 
                    self.pe_temperature
                )
                setattr(self, f'pos_embed{idx}', pos_embed)

    def forward(self, feats, stride4_feat=None):
        """
        Forward pass of Hybrid Encoder.
        
        Args:
            feats: List of backbone features [S3, S4, S5] (stride=8, 16, 32)
            stride4_feat: Backbone feature at stride=4 (e.g., res2)
        
        Returns:
            multi_scale_features: [P3, P4, P5] for DraftFormer decoder (stride=8, 16, 32)
            mask_features: High-resolution features at stride=4 for mask prediction
        """
        assert len(feats) == len(self.in_channels), \
            f"Expected {len(self.in_channels)} features, got {len(feats)}"
        
        # 1. Input projection
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        
        # 2. AIFI: Transformer encoder on specified scale
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                # Flatten [B, C, H, W] to [B, HxW, C]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                
                if self.training or self.eval_spatial_size is None:
                    pos_embed = build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature
                    ).to(src_flatten.device)
                else:
                    pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)

                memory: torch.Tensor = self.encoder[i](src_flatten, pos_embed=pos_embed)
                proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(
                    -1, self.hidden_dim, h, w
                ).contiguous()

        # ==================================================================
        # 3. CCFF Top-Down: F5 -> N4 -> N3
        # ==================================================================
        # inner_outs stores top-down intermediate results
        inner_outs = [proj_feats[-1]]  # Start with F5 (stride=32)
        
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_high = inner_outs[0]  # Higher level feature (lower resolution)
            feat_low = proj_feats[idx - 1]  # Lower level feature (higher resolution)
            
            # Lateral conv on high-level feature
            feat_high = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_high)
            inner_outs[0] = feat_high
            
            # Upsample and concatenate
            upsample_feat = F.interpolate(feat_high, scale_factor=2., mode='nearest')
            inner_out = self.fpn_blocks[len(self.in_channels) - 1 - idx](
                torch.cat([upsample_feat, feat_low], dim=1)
            )
            inner_outs.insert(0, inner_out)
        
        # After top-down, inner_outs = [N3, N4, N5] (stride=8, 16, 32)
        # N3 is the result after fusing with S3
        
        # ==================================================================
        # 4. Stride-4 Branch: N3 -> upsample -> add with stride4_feat
        # ==================================================================
        n3_for_mask = inner_outs[0]  # N3 at stride=8
        
        if stride4_feat is not None:
            # Project stride4 feature to hidden_dim
            stride4_proj = self.stride4_proj(stride4_feat)
            
            # Upsample N3 from stride=8 to stride=4
            n3_upsampled = F.interpolate(n3_for_mask, scale_factor=2., mode='nearest')
            
            # Add (element-wise sum) with stride4 feature
            mask_features = stride4_proj + n3_upsampled
            
            # Apply fusion layers
            mask_features = self.stride4_fusion(mask_features)
        else:
            # If no stride4_feat, just upsample N3
            mask_features = F.interpolate(n3_for_mask, scale_factor=2., mode='nearest')
            mask_features = self.stride4_fusion(mask_features)

        # ==================================================================
        # 5. CCFF Bottom-Up: N3 -> P4 -> P5
        # ==================================================================
        outs = [inner_outs[0]]  # Start with N3 (stride=8)
        
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]  # Lower level feature (higher resolution)
            feat_high = inner_outs[idx + 1]  # Higher level feature from top-down
            
            # Downsample and concatenate
            downsample_feat = self.downsample_convs[idx](feat_low)
            out = self.pan_blocks[idx](
                torch.cat([downsample_feat, feat_high], dim=1)
            )
            outs.append(out)
        
        # After bottom-up, outs = [P3, P4, P5] (stride=8, 16, 32)
        return outs, mask_features


# ==============================================================================
#  DraftFormer Pixel Decoder Wrapper
# ==============================================================================

@SEM_SEG_HEADS_REGISTRY.register()
class HybridEncoderPixelDecoder(nn.Module):
    """
    RT-DETRv2 Style Hybrid Encoder adapted for DraftFormer's Pixel Decoder.
    
    This replaces the original MSDeformAttn-based encoder with RT-DETRv2's
    AIFI + CCFF architecture.
    
    Key differences from original encoder:
    1. Uses standard multi-head attention instead of deformable attention
    2. CCFF structure: Top-Down then Bottom-Up feature fusion
    3. Additional stride-4 branch for high-resolution mask features
    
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
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        num_encoder_layers: int,
        use_encoder_idx: List[int],
        pe_temperature: float,
        expansion: float,
        depth_mult: float,
        act: str,
        enc_act: str,
        mask_dim: int,
        norm: Optional[str],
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
        self.in_features = [k for k, v in input_shape_sorted]  # ["res2", "res3", "res4", "res5"]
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
        
        # Build Hybrid Encoder
        self.hybrid_encoder = HybridEncoder(
            in_channels=transformer_in_channels,
            feat_strides=self.transformer_feature_strides,
            hidden_dim=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            enc_act=enc_act,
            use_encoder_idx=use_encoder_idx,
            num_encoder_layers=num_encoder_layers,
            pe_temperature=pe_temperature,
            expansion=expansion,
            depth_mult=depth_mult,
            act=act,
            stride4_channels=stride4_channels,
        )
        
        # Mask feature projection
        self.mask_features = Conv2d(
            hidden_dim,
            mask_dim,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        weight_init.c2_xavier_fill(self.mask_features)
        
        # For additional downsampled features (if total > transformer levels)
        self.transformer_num_feature_levels = len(transformer_in_features)
        if self.total_num_feature_levels > self.transformer_num_feature_levels:
            extra_proj_list = []
            in_channels = hidden_dim  # Output of hybrid encoder is hidden_dim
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

    def _reset_parameters(self):
        """Initialize weights."""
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
        
        # Transformer config
        ret["dropout"] = cfg.MODEL.DraftFormer.DROPOUT
        ret["nhead"] = cfg.MODEL.DraftFormer.NHEADS
        ret["dim_feedforward"] = cfg.MODEL.SEM_SEG_HEAD.DIM_FEEDFORWARD
        ret["num_encoder_layers"] = cfg.MODEL.SEM_SEG_HEAD.TRANSFORMER_ENC_LAYERS
        
        # Feature config
        ret["transformer_in_features"] = cfg.MODEL.SEM_SEG_HEAD.DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES
        ret["common_stride"] = cfg.MODEL.SEM_SEG_HEAD.COMMON_STRIDE
        ret["total_num_feature_levels"] = cfg.MODEL.SEM_SEG_HEAD.TOTAL_NUM_FEATURE_LEVELS
        ret["num_feature_levels"] = cfg.MODEL.SEM_SEG_HEAD.NUM_FEATURE_LEVELS
        ret["feature_order"] = cfg.MODEL.SEM_SEG_HEAD.FEATURE_ORDER
        
        # Hybrid encoder specific config
        ret["use_encoder_idx"] = cfg.MODEL.SEM_SEG_HEAD.HYBRID_ENCODER.USE_ENCODER_IDX
        ret["pe_temperature"] = cfg.MODEL.SEM_SEG_HEAD.HYBRID_ENCODER.PE_TEMPERATURE
        ret["expansion"] = cfg.MODEL.SEM_SEG_HEAD.HYBRID_ENCODER.EXPANSION
        ret["depth_mult"] = cfg.MODEL.SEM_SEG_HEAD.HYBRID_ENCODER.DEPTH_MULT
        ret["act"] = cfg.MODEL.SEM_SEG_HEAD.HYBRID_ENCODER.ACT
        ret["enc_act"] = cfg.MODEL.SEM_SEG_HEAD.HYBRID_ENCODER.ENC_ACT
        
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
            transformer_encoder_features: Placeholder for compatibility
            multi_scale_features: [P3, P4, P5] features for decoder
        """
        # Extract transformer input features [S3, S4, S5]
        transformer_feats = [features[f].float() for f in self.transformer_in_features]
        
        # Get stride-4 feature if available
        if self.stride4_feature_name and self.stride4_feature_name in features:
            stride4_feat = features[self.stride4_feature_name].float()
        else:
            stride4_feat = None
        
        # Run hybrid encoder
        multi_scale_features, mask_features_raw = self.hybrid_encoder(
            transformer_feats, stride4_feat
        )
        
        # Project mask features to mask_dim
        mask_features = self.mask_features(mask_features_raw)
        
        # Handle additional downsampled features if needed
        if self.extra_proj is not None:
            # Add extra downsampled levels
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
        # mask_features: [B, mask_dim, H/4, W/4]
        # transformer_encoder_features: Same as first output for compatibility
        # multi_scale_features: List of [B, hidden_dim, H/s, W/s]
        return mask_features, multi_scale_features[0], multi_scale_features

    def forward(self, features, targets=None):
        """Wrapper for forward_features."""
        return self.forward_features(features)
