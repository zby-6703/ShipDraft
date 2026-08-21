# -*- coding: utf-8 -*-
"""
Hybrid Backbone v2 (DraftFormer) - 添加模式 + MambaVision风格

🔥 核心特性：
1. TransformerBlock：与 hybrid_encoder 中的 AIFI 完全对齐，移除多余的投影层
2. 添加模式：MambaBlock 和 TransformerBlock 添加到 Bottleneck 之后，而非替换
3. MambaBlock：采用 MambaVision 的并列双分支结构（Linear→Conv1D→SiLU→SS2D || Linear→Conv1D→SiLU）

🔥 设计理念：
1. 灵活配置：每个 Stage 可独立配置在哪些 Bottleneck 之后添加增强模块
2. 最大化复用预训练权重：所有 Bottleneck 保持完整，增强模块为附加层
3. MambaVision 风格：并列双分支结构增强全局上下文建模能力
"""

import sys
import os
import math
import copy
from typing import List, Optional, Any, Dict, Union
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from timm.models.layers import DropPath, trunc_normal_

from detectron2.layers import CNNBlockBase, Conv2d, ShapeSpec, get_norm
from detectron2.modeling import BACKBONE_REGISTRY
from detectron2.modeling.backbone import Backbone
from detectron2.modeling.backbone.resnet import (
    BasicStem,
    BottleneckBlock,
    ResNet,
)

# ==============================================================================
# 动态添加 vmamba_src 路径并导入 SS2D
# ==============================================================================

_VMAMBA_SRC_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "vmamba_src"
)

if _VMAMBA_SRC_PATH not in sys.path:
    sys.path.insert(0, _VMAMBA_SRC_PATH)
from vmamba import SS2D


# ==============================================================================
# 基础工具函数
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
    与 hybrid_encoder 中的实现完全一致。
    Returns: [1, H*W, embed_dim]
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
# Transformer 组件
# ==============================================================================

class TransformerEncoderLayer(nn.Module):
    """标准 Transformer Encoder 层（Post-Norm）"""
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.0, 
                 activation="gelu", normalize_before=False):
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
    """堆叠多个 TransformerEncoderLayer。"""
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
# TransformerBlock: 与 hybrid_encoder 中的 AIFI 完全对齐
# ==============================================================================

class TransformerBlock(CNNBlockBase):
    """
    与 hybrid_encoder 中 AIFI 完全对齐的自注意力模块
    
    🔥 关键设计：
    1. 无 input_proj 卷积层 - 直接使用输入特征
    2. 无 output_proj 卷积层 - 直接输出 Transformer 结果
    3. 无额外残差连接 - Transformer 内部已有残差
    4. hidden_dim 固定等于输入通道数
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        enc_act: str = "gelu",
        pe_temperature: float = 10000.0,
        num_encoder_layers: int = 1,
    ):
        super().__init__(in_channels=in_channels, out_channels=out_channels, stride=1)
        
        self.hidden_dim = in_channels
        self.pe_temperature = pe_temperature
        
        # 仅当输入输出通道不一致时才需要投影
        if in_channels != out_channels:
            self.channel_proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            nn.init.xavier_uniform_(self.channel_proj.weight)
        else:
            self.channel_proj = None

        # TransformerEncoder
        encoder_layer = TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=enc_act,
            normalize_before=False,
        )
        self.encoder = TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        
        # [B, C, H, W] -> [B, H*W, C]
        src = x.flatten(2).permute(0, 2, 1)
        
        # 位置编码
        pos_embed = build_2d_sincos_position_embedding(
            w, h, self.hidden_dim, self.pe_temperature
        ).to(x.device)
        
        # Transformer Encoder
        memory = self.encoder(src, pos_embed=pos_embed)
        
        # [B, H*W, C] -> [B, C, H, W]
        out = memory.permute(0, 2, 1).reshape(b, self.hidden_dim, h, w).contiguous()
        
        if self.channel_proj is not None:
            out = self.channel_proj(out)
        
        return out


# ==============================================================================
# EfficientTransformerBlock: 借鉴 RT-DETR 的高效设计
# ==============================================================================

class EfficientTransformerBlock(CNNBlockBase):
    """
    借鉴 RT-DETR 的高效 Transformer 模块
    
    🔥 核心优化：
    1. 先降维再做 Transformer - 避免在高维空间（如2048）做自注意力
    2. hidden_dim 固定为较小值（如256），与 RT-DETR 保持一致
    3. 通过 input_proj 和 output_proj 实现通道适配
    
    🔥 参数量对比（以 res5 的 2048 通道为例）：
    - 原始 TransformerBlock (hidden_dim=2048):
      * MultiheadAttention: 4 × (2048 × 2048) ≈ 16.7M
      * FFN: 2048 → 1024 → 2048 ≈ 4.2M
      * 总计: ~21M 参数
    
    - EfficientTransformerBlock (hidden_dim=256):
      * input_proj: 2048 × 256 ≈ 0.52M
      * MultiheadAttention: 4 × (256 × 256) ≈ 0.26M
      * FFN: 256 → 1024 → 256 ≈ 0.52M
      * output_proj: 256 × 2048 ≈ 0.52M
      * 总计: ~1.8M 参数
    
    参数量减少约 **12倍**！
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_dim: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        enc_act: str = "gelu",
        pe_temperature: float = 10000.0,
        num_encoder_layers: int = 1,
    ):
        super().__init__(in_channels=in_channels, out_channels=out_channels, stride=1)
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_dim = hidden_dim
        self.pe_temperature = pe_temperature
        
        # 🔥 关键：借鉴 RT-DETR，先降维到 hidden_dim
        # Input projection: in_channels -> hidden_dim
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
        )
        
        # TransformerEncoder (在低维空间操作，参数量大幅减少)
        encoder_layer = TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=enc_act,
            normalize_before=False,
        )
        self.encoder = TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        
        # Output projection: hidden_dim -> out_channels
        self.output_proj = nn.Sequential(
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        
        # 残差连接（当输入输出通道一致时使用）
        if in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        # 初始化投影层
        for module in [self.input_proj, self.output_proj]:
            for m in module.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.xavier_uniform_(m.weight)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
        
        # shortcut 初始化
        if not isinstance(self.shortcut, nn.Identity):
            for m in self.shortcut.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.xavier_uniform_(m.weight)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        shortcut = self.shortcut(x)
        
        # 降维: [B, C, H, W] -> [B, hidden_dim, H, W]
        x = self.input_proj(x)
        
        # [B, hidden_dim, H, W] -> [B, H*W, hidden_dim]
        src = x.flatten(2).permute(0, 2, 1)
        
        # 位置编码
        pos_embed = build_2d_sincos_position_embedding(
            w, h, self.hidden_dim, self.pe_temperature
        ).to(x.device)
        
        # Transformer Encoder (在低维空间高效计算)
        memory = self.encoder(src, pos_embed=pos_embed)
        
        # [B, H*W, hidden_dim] -> [B, hidden_dim, H, W]
        out = memory.permute(0, 2, 1).reshape(b, self.hidden_dim, h, w).contiguous()
        
        # 升维: [B, hidden_dim, H, W] -> [B, out_channels, H, W]
        out = self.output_proj(out)
        
        # 残差连接
        out = out + shortcut
        
        return out


# ==============================================================================
# MambaBlock: MambaVision 风格的并列双分支结构
# ==============================================================================

class MambaBlock(CNNBlockBase):
    """
    MambaVision 风格的并列双分支 Mamba 模块
    
    🔥 结构设计:
    
    Input (B, C, H, W)
        ↓
    LayerNorm (Pre-Norm)
        ↓
    ┌───────────────────┬───────────────────┐
    │   Left Branch     │   Right Branch    │
    │   Linear          │   Linear          │
    │   Conv1D          │   Conv1D          │
    │   SiLU (σ)        │   SiLU (σ)        │
    │   SS2D            │                   │
    └───────────────────┴───────────────────┘
        ↓ Concatenate
    Linear (2*hidden → out)
        ↓
    + Residual (DropPath)
        ↓
    Output (B, C, H, W)
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_dim: int = None,
        d_state: int = 16,
        ssm_ratio: float = 1.0,
        ss2d_forward_type: str = "v2",
        drop_path: float = 0.0,
        use_checkpoint: bool = False,
    ):
        super().__init__(in_channels=in_channels, out_channels=out_channels, stride=1)
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_dim = hidden_dim if hidden_dim is not None else in_channels
        self.use_checkpoint = use_checkpoint
        
        # Pre-Norm
        self.norm = nn.LayerNorm(in_channels)
        
        # Left Branch: Linear → Conv1D → SiLU → SS2D
        self.left_linear = nn.Linear(in_channels, self.hidden_dim)
        self.left_conv = nn.Conv1d(
            self.hidden_dim, self.hidden_dim, 
            kernel_size=3, padding=1, groups=self.hidden_dim
        )
        self.left_act = nn.SiLU()
        self.ss2d = SS2D(
            d_model=self.hidden_dim,
            d_state=d_state,
            ssm_ratio=ssm_ratio,
            dt_rank="auto",
            forward_type=ss2d_forward_type,
            channel_first=False,
        )
        
        # Right Branch: Linear → Conv1D → SiLU
        self.right_linear = nn.Linear(in_channels, self.hidden_dim)
        self.right_conv = nn.Conv1d(
            self.hidden_dim, self.hidden_dim,
            kernel_size=3, padding=1, groups=self.hidden_dim
        )
        self.right_act = nn.SiLU()
        
        # Output Projection
        self.out_proj = nn.Linear(self.hidden_dim * 2, out_channels)
        
        # DropPath
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        
        # 残差投影
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            nn.init.xavier_uniform_(self.shortcut.weight)
        else:
            self.shortcut = nn.Identity()
        
        self._init_weights()
    
    def _init_weights(self):
        for m in [self.left_linear, self.right_linear, self.out_proj]:
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        
        for conv in [self.left_conv, self.right_conv]:
            nn.init.kaiming_normal_(conv.weight, mode='fan_out', nonlinearity='relu')
            if conv.bias is not None:
                nn.init.constant_(conv.bias, 0)
    
    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        shortcut = self.shortcut(x)
        
        # (B, C, H, W) → (B, H, W, C)
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.norm(x)
        
        # Left Branch
        left = self.left_linear(x)
        left = left.permute(0, 3, 1, 2).flatten(2)
        left = self.left_conv(left)
        left = left.reshape(b, self.hidden_dim, h, w).permute(0, 2, 3, 1)
        left = self.left_act(left)
        left = self.ss2d(left)
        
        # Right Branch
        right = self.right_linear(x)
        right = right.permute(0, 3, 1, 2).flatten(2)
        right = self.right_conv(right)
        right = right.reshape(b, self.hidden_dim, h, w).permute(0, 2, 3, 1)
        right = self.right_act(right)
        
        # Concatenate and Project
        out = torch.cat([left, right], dim=-1)
        out = self.out_proj(out)
        
        # (B, H, W, C) → (B, C, H, W)
        out = out.permute(0, 3, 1, 2).contiguous()
        
        # Residual
        out = shortcut + self.drop_path(out)
        
        return out
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training:
            return checkpoint.checkpoint(self._forward_impl, x)
        else:
            return self._forward_impl(x)


# ==============================================================================
# make_hybrid_stage: 添加模式的混合 Stage 构建
# ==============================================================================

def make_hybrid_stage(
    num_blocks: int,
    in_channels: int,
    out_channels: int,
    bottleneck_channels: int,
    stride: int,
    norm: str = "FrozenBN",
    num_groups: int = 1,
    stride_in_1x1: bool = False,
    # 添加模式配置
    mamba_after_indices: List[int] = None,
    transformer_after_indices: List[int] = None,
    # MambaBlock 配置
    mamba_hidden_dim: int = None,
    mamba_d_state: int = 16,
    mamba_ssm_ratio: float = 1.0,
    mamba_ss2d_forward_type: str = "v2",
    mamba_drop_path: float = 0.0,
    # TransformerBlock 配置
    transformer_nhead: int = 8,
    transformer_dim_feedforward: int = 1024,
    transformer_dropout: float = 0.0,
    transformer_act: str = "gelu",
    transformer_pe_temperature: float = 10000.0,
    transformer_num_layers: int = 1,
    # 🔥 新增：是否使用高效 TransformerBlock（借鉴 RT-DETR）
    use_efficient_transformer: bool = False,
    transformer_hidden_dim: int = 256,
) -> nn.Sequential:
    """
    构建添加模式的混合 Stage
    
    🔥 核心特性：
    1. 添加模式：MambaBlock/TransformerBlock 添加到 Bottleneck 之后，而非替换
    2. 所有 Bottleneck 保持完整，增强模块为附加层
    """
    if mamba_after_indices is None:
        mamba_after_indices = []
    if transformer_after_indices is None:
        transformer_after_indices = []
    
    # 验证索引范围
    assert all(0 <= idx < num_blocks for idx in mamba_after_indices), \
        f"mamba_after_indices must be in range [0, {num_blocks}), got {mamba_after_indices}"
    assert all(0 <= idx < num_blocks for idx in transformer_after_indices), \
        f"transformer_after_indices must be in range [0, {num_blocks}), got {transformer_after_indices}"
    
    # 禁止同一位置同时添加两种模块
    overlap = set(mamba_after_indices) & set(transformer_after_indices)
    if overlap:
        raise ValueError(f"Cannot add both MambaBlock and TransformerBlock at same position: {overlap}")
    
    blocks = []
    
    for i in range(num_blocks):
        block_stride = stride if i == 0 else 1
        block_in_channels = in_channels if i == 0 else out_channels
        
        # 始终添加 Bottleneck
        bottleneck = BottleneckBlock(
            in_channels=block_in_channels,
            out_channels=out_channels,
            bottleneck_channels=bottleneck_channels,
            stride=block_stride,
            num_groups=num_groups,
            norm=norm,
            stride_in_1x1=stride_in_1x1,
        )
        blocks.append(bottleneck)
        
        # 在指定位置添加增强模块
        if i in mamba_after_indices:
            mamba_block = MambaBlock(
                in_channels=out_channels,
                out_channels=out_channels,
                hidden_dim=mamba_hidden_dim,
                d_state=mamba_d_state,
                ssm_ratio=mamba_ssm_ratio,
                ss2d_forward_type=mamba_ss2d_forward_type,
                drop_path=mamba_drop_path,
            )
            blocks.append(mamba_block)
        
        elif i in transformer_after_indices:
            # 🔥 根据配置选择使用标准或高效 TransformerBlock
            if use_efficient_transformer:
                transformer_block = EfficientTransformerBlock(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    hidden_dim=transformer_hidden_dim,
                    nhead=transformer_nhead,
                    dim_feedforward=transformer_dim_feedforward,
                    dropout=transformer_dropout,
                    enc_act=transformer_act,
                    pe_temperature=transformer_pe_temperature,
                    num_encoder_layers=transformer_num_layers,
                )
            else:
                transformer_block = TransformerBlock(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    nhead=transformer_nhead,
                    dim_feedforward=transformer_dim_feedforward,
                    dropout=transformer_dropout,
                    enc_act=transformer_act,
                    pe_temperature=transformer_pe_temperature,
                    num_encoder_layers=transformer_num_layers,
                )
            blocks.append(transformer_block)
    
    return nn.Sequential(*blocks)



# ==============================================================================
# build_hybrid_backbone_v2: 构建混合骨干网络
# ==============================================================================

@BACKBONE_REGISTRY.register()
def build_hybrid_backbone_v2(cfg, input_shape: ShapeSpec) -> Backbone:
    """
    构建混合骨干网络
    
    🔥 特性：
    1. TransformerBlock 与 hybrid_encoder 中的 AIFI 完全对齐
    2. 添加模式：增强模块添加到 Bottleneck 之后，而非替换
    3. MambaBlock 采用 MambaVision 的并列双分支结构
    """
    # 从配置读取 ResNet 参数
    norm = cfg.MODEL.RESNETS.NORM
    stem_out_channels = cfg.MODEL.RESNETS.STEM_OUT_CHANNELS
    num_groups = cfg.MODEL.RESNETS.NUM_GROUPS
    width_per_group = cfg.MODEL.RESNETS.WIDTH_PER_GROUP
    stride_in_1x1 = cfg.MODEL.RESNETS.STRIDE_IN_1X1
    res2_out_channels = cfg.MODEL.RESNETS.RES2_OUT_CHANNELS
    out_features = cfg.MODEL.RESNETS.OUT_FEATURES
    freeze_at = cfg.MODEL.BACKBONE.FREEZE_AT
    
    # ==================================================================
    # 读取配置
    # ==================================================================
    hybrid_cfg = cfg.MODEL.get("HYBRIDBACKBONE", None)
    
    if hybrid_cfg is not None:
        # MambaBlock 添加位置
        mamba_after_res2 = list(hybrid_cfg.get("MAMBABLOCK_RES2", []))
        mamba_after_res3 = list(hybrid_cfg.get("MAMBABLOCK_RES3", []))
        mamba_after_res4 = list(hybrid_cfg.get("MAMBABLOCK_RES4", []))
        mamba_after_res5 = list(hybrid_cfg.get("MAMBABLOCK_RES5", []))
        
        # TransformerBlock 添加位置
        transformer_after_res2 = list(hybrid_cfg.get("TRANSFORMERBLOCK_RES2", []))
        transformer_after_res3 = list(hybrid_cfg.get("TRANSFORMERBLOCK_RES3", []))
        transformer_after_res4 = list(hybrid_cfg.get("TRANSFORMERBLOCK_RES4", []))
        transformer_after_res5 = list(hybrid_cfg.get("TRANSFORMERBLOCK_RES5", []))
        
        # MambaBlock 配置
        mamba_hidden_dim = hybrid_cfg.get("MAMBA_HIDDEN_DIM", 256)
        mamba_d_state = hybrid_cfg.get("MAMBA_D_STATE", 16)
        mamba_ssm_ratio = hybrid_cfg.get("MAMBA_SSM_RATIO", 1.0)
        mamba_ss2d_forward_type = hybrid_cfg.get("MAMBA_SS2D_FORWARD_TYPE", "v2")
        mamba_drop_path = hybrid_cfg.get("MAMBA_DROP_PATH", 0.1)
        
        # TransformerBlock 配置
        transformer_nhead = hybrid_cfg.get("TRANSFORMER_NHEAD", 8)
        transformer_dim_feedforward = hybrid_cfg.get("TRANSFORMER_DIM_FEEDFORWARD", 1024)
        transformer_dropout = hybrid_cfg.get("TRANSFORMER_DROPOUT", 0.0)
        transformer_act = hybrid_cfg.get("TRANSFORMER_ACT", "gelu")
        transformer_pe_temperature = hybrid_cfg.get("TRANSFORMER_PE_TEMPERATURE", 10000.0)
        transformer_num_layers = hybrid_cfg.get("TRANSFORMER_NUM_LAYERS", 1)
        
        # 🔥 新增：高效 TransformerBlock 配置（借鉴 RT-DETR）
        use_efficient_transformer = hybrid_cfg.get("USE_EFFICIENT_TRANSFORMER", False)
        transformer_hidden_dim = hybrid_cfg.get("TRANSFORMER_HIDDEN_DIM", 256)
    else:
        # 默认配置
        mamba_after_res2 = []
        mamba_after_res3 = [3]
        mamba_after_res4 = [5]
        mamba_after_res5 = []
        
        transformer_after_res2 = []
        transformer_after_res3 = []
        transformer_after_res4 = []
        transformer_after_res5 = []
        
        mamba_hidden_dim = 256
        mamba_d_state = 16
        mamba_ssm_ratio = 1.0
        mamba_ss2d_forward_type = "v2"
        mamba_drop_path = 0.1
        
        transformer_nhead = 8
        transformer_dim_feedforward = 1024
        transformer_dropout = 0.0
        transformer_act = "gelu"
        transformer_pe_temperature = 10000.0
        transformer_num_layers = 1
        
        # 🔥 新增：高效 TransformerBlock 配置
        use_efficient_transformer = False
        transformer_hidden_dim = 256
    
    # ResNet-50 的 block 数量
    num_blocks_per_stage = [3, 4, 6, 3]
    
    # 计算 bottleneck 通道数
    bottleneck_channels = num_groups * width_per_group
    
    # ==================================================================
    # 构建 Stem
    # ==================================================================
    stem = BasicStem(
        in_channels=input_shape.channels,
        out_channels=stem_out_channels,
        norm=norm,
    )
    
    # ==================================================================
    # 构建各 Stage
    # ==================================================================
    
    # res2
    res2 = make_hybrid_stage(
        num_blocks=num_blocks_per_stage[0],
        in_channels=stem_out_channels,
        out_channels=res2_out_channels,
        bottleneck_channels=bottleneck_channels,
        stride=1,
        norm=norm,
        num_groups=num_groups,
        stride_in_1x1=stride_in_1x1,
        mamba_after_indices=mamba_after_res2,
        transformer_after_indices=transformer_after_res2,
        mamba_hidden_dim=mamba_hidden_dim,
        mamba_d_state=mamba_d_state,
        mamba_ssm_ratio=mamba_ssm_ratio,
        mamba_ss2d_forward_type=mamba_ss2d_forward_type,
        mamba_drop_path=mamba_drop_path * 0.5,
        transformer_nhead=transformer_nhead,
        transformer_dim_feedforward=transformer_dim_feedforward,
        transformer_dropout=transformer_dropout,
        transformer_act=transformer_act,
        transformer_pe_temperature=transformer_pe_temperature,
        transformer_num_layers=transformer_num_layers,
        use_efficient_transformer=use_efficient_transformer,
        transformer_hidden_dim=transformer_hidden_dim,
    )
    
    # res3
    res3 = make_hybrid_stage(
        num_blocks=num_blocks_per_stage[1],
        in_channels=res2_out_channels,
        out_channels=res2_out_channels * 2,
        bottleneck_channels=bottleneck_channels * 2,
        stride=2,
        norm=norm,
        num_groups=num_groups,
        stride_in_1x1=stride_in_1x1,
        mamba_after_indices=mamba_after_res3,
        transformer_after_indices=transformer_after_res3,
        mamba_hidden_dim=mamba_hidden_dim,
        mamba_d_state=mamba_d_state,
        mamba_ssm_ratio=mamba_ssm_ratio,
        mamba_ss2d_forward_type=mamba_ss2d_forward_type,
        mamba_drop_path=mamba_drop_path * 0.75,
        transformer_nhead=transformer_nhead,
        transformer_dim_feedforward=transformer_dim_feedforward,
        transformer_dropout=transformer_dropout,
        transformer_act=transformer_act,
        transformer_pe_temperature=transformer_pe_temperature,
        transformer_num_layers=transformer_num_layers,
        use_efficient_transformer=use_efficient_transformer,
        transformer_hidden_dim=transformer_hidden_dim,
    )
    
    # res4
    res4 = make_hybrid_stage(
        num_blocks=num_blocks_per_stage[2],
        in_channels=res2_out_channels * 2,
        out_channels=res2_out_channels * 4,
        bottleneck_channels=bottleneck_channels * 4,
        stride=2,
        norm=norm,
        num_groups=num_groups,
        stride_in_1x1=stride_in_1x1,
        mamba_after_indices=mamba_after_res4,
        transformer_after_indices=transformer_after_res4,
        mamba_hidden_dim=mamba_hidden_dim,
        mamba_d_state=mamba_d_state,
        mamba_ssm_ratio=mamba_ssm_ratio,
        mamba_ss2d_forward_type=mamba_ss2d_forward_type,
        mamba_drop_path=mamba_drop_path,
        transformer_nhead=transformer_nhead,
        transformer_dim_feedforward=transformer_dim_feedforward,
        transformer_dropout=transformer_dropout,
        transformer_act=transformer_act,
        transformer_pe_temperature=transformer_pe_temperature,
        transformer_num_layers=transformer_num_layers,
        use_efficient_transformer=use_efficient_transformer,
        transformer_hidden_dim=transformer_hidden_dim,
    )
    
    # res5
    res5 = make_hybrid_stage(
        num_blocks=num_blocks_per_stage[3],
        in_channels=res2_out_channels * 4,
        out_channels=res2_out_channels * 8,
        bottleneck_channels=bottleneck_channels * 8,
        stride=2,
        norm=norm,
        num_groups=num_groups,
        stride_in_1x1=stride_in_1x1,
        mamba_after_indices=mamba_after_res5,
        transformer_after_indices=transformer_after_res5,
        mamba_hidden_dim=mamba_hidden_dim,
        mamba_d_state=mamba_d_state,
        mamba_ssm_ratio=mamba_ssm_ratio,
        mamba_ss2d_forward_type=mamba_ss2d_forward_type,
        mamba_drop_path=mamba_drop_path,
        transformer_nhead=transformer_nhead,
        transformer_dim_feedforward=transformer_dim_feedforward,
        transformer_dropout=transformer_dropout,
        transformer_act=transformer_act,
        transformer_pe_temperature=transformer_pe_temperature,
        transformer_num_layers=transformer_num_layers,
        use_efficient_transformer=use_efficient_transformer,
        transformer_hidden_dim=transformer_hidden_dim,
    )
    
    # ==================================================================
    # 构建 ResNet
    # ==================================================================
    return ResNet(
        stem=stem,
        stages=[res2, res3, res4, res5],
        num_classes=None,
        out_features=out_features,
        freeze_at=freeze_at,
    )
