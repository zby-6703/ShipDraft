# -*- coding: utf-8 -*-
"""
Hybrid Backbone (DraftFormer) - 灵活的串联式 VSSBlock 版本

受 RT-DETR 和 MambaVision 启发的串联式混合骨干网络设计。
支持在 ResNet-50 的任意 Stage 的任意位置（除第一个下采样 block 外）插入 VSSBlock。

🔥 设计理念：
1. 灵活配置：每个 Stage 可独立配置是否添加 VSSBlock 及其位置
2. 最大化复用预训练权重：所有 Bottleneck 保持不变
3. 通道适配：VSSBlock 前后自动处理通道数不匹配问题
4. 参考 RT-DETR：使用 Conv1x1 + BN + Proj 进行特征预处理

结构设计示例：
- Stem: 7x7 Conv, stride=2
- Stage1 (res2): 3×Bottleneck (可选 VSSBlock)
- Stage2 (res3): 4×Bottleneck (可选 VSSBlock，替换指定位置)
- Stage3 (res4): 6×Bottleneck (可选 VSSBlock，替换指定位置)
- Stage4 (res5): 3×Bottleneck (可选 VSSBlock)

参考:
- RT-DETR: https://github.com/lyuwenyu/RT-DETR
- MambaVision: https://github.com/NVlabs/MambaVision
- VMamba: https://github.com/MzeroMiko/VMamba
"""

import sys
import os
import math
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

try:
    from vmamba import SS2D
except ImportError as e:
    raise ImportError(
        f"Failed to import SS2D from vmamba_src. "
        f"Please ensure vmamba_src directory exists at {_VMAMBA_SRC_PATH} "
        f"and contains vmamba.py with SS2D class. "
        f"Original error: {e}"
    )


# ==============================================================================
# 基础模块
# ==============================================================================

class LayerNorm2d(nn.Module):
    """LayerNorm for channel-first tensors (B, C, H, W)."""
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps
        self.num_channels = num_channels
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (self.num_channels,), self.weight, self.bias, self.eps)
        x = x.permute(0, 3, 1, 2)
        return x


class ConvNormLayer(nn.Module):
    """
    Conv + Norm + Act 层 (参考 RT-DETR)
    
    用于 VSSBlock 的输入预处理和输出后处理
    """
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        kernel_size: int = 1, 
        stride: int = 1, 
        padding: int = None,
        bias: bool = False, 
        norm: str = "BN",
        act: str = None
    ):
        super().__init__()
        if padding is None:
            padding = (kernel_size - 1) // 2
        
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        
        # 归一化层
        if norm == "BN":
            self.norm = nn.BatchNorm2d(out_channels)
        elif norm == "LN":
            self.norm = LayerNorm2d(out_channels)
        elif norm == "GN":
            self.norm = nn.GroupNorm(32, out_channels)
        else:
            self.norm = nn.Identity()
        
        # 激活函数
        if act == "relu":
            self.act = nn.ReLU(inplace=True)
        elif act == "silu":
            self.act = nn.SiLU(inplace=True)
        elif act == "gelu":
            self.act = nn.GELU()
        else:
            self.act = nn.Identity()
        
        # 初始化
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class Mlp(nn.Module):
    """MLP/FFN 模块 (用于 VSSBlock)"""
    def __init__(
        self, 
        in_features: int, 
        hidden_features: int = None, 
        out_features: int = None, 
        act_layer: nn.Module = nn.GELU, 
        drop: float = 0.,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


# ==============================================================================
# VSSBlock: 灵活的 Visual State Space Block
# ==============================================================================

class VSSBlock(CNNBlockBase):
    """
    灵活的 VSSBlock，适配 ResNet 的 channel-first 格式
    
    🔥 设计特点 (参考 RT-DETR 和 VMamba)：
    1. 输入预处理：Conv1x1 + Norm (通道适配 + 特征变换)
    2. SS2D 核心：VMamba 风格的状态空间模型
    3. MLP：标准 FFN
    4. 输出后处理：Conv1x1 + Norm (可选，用于通道恢复)
    5. 残差连接：支持跨 block 残差
    
    结构 (Pre-Norm + 残差):
    Input (B, C_in, H, W) 
        → InputProj: Conv1x1 + Norm (C_in → hidden_dim)
        → permute → (B, H, W, hidden_dim)
        → Norm → SS2D → DropPath → +
        → Norm → MLP → DropPath → +
        → permute → (B, hidden_dim, H, W)
        → OutputProj: Conv1x1 + Norm (hidden_dim → C_out) [可选]
    Output (B, C_out, H, W)
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        hidden_dim: VSSBlock 内部隐藏维度 (None 则等于 out_channels)
        stride: 步长 (VSSBlock 不做下采样，固定为 1)
        ss2d_d_state: SS2D 状态维度
        ss2d_ratio: SS2D 扩展比例
        ss2d_forward_type: SS2D 版本
        mlp_ratio: MLP 扩展比例
        drop_path: DropPath 概率
        norm_type: 归一化类型 ("BN", "LN", "GN")
        use_checkpoint: 是否使用 gradient checkpointing
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_dim: int = None,
        stride: int = 1,
        # SS2D 配置
        ss2d_d_state: int = 16,
        ss2d_ratio: float = 1.0,
        ss2d_forward_type: str = "v2",
        # MLP 配置
        mlp_ratio: float = 2.0,
        # 正则化
        drop_path: float = 0.0,
        norm_type: str = "LN",
        # 其他
        use_checkpoint: bool = False,
    ):
        assert stride == 1, "VSSBlock does not support stride != 1"
        super().__init__(in_channels, out_channels, stride)
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_dim = hidden_dim if hidden_dim is not None else out_channels
        self.use_checkpoint = use_checkpoint
        
        # ======================================================================
        # 输入预处理 (参考 RT-DETR: Conv1x1 + BN + Act)
        # 功能：通道适配 + 特征域转换 + 非线性变换
        # ======================================================================
        self.input_proj = ConvNormLayer(
            in_channels, self.hidden_dim, 
            kernel_size=1, norm=norm_type, act="silu"  # 🔥 添加 SiLU 激活函数
        )
        
        # ======================================================================
        # SS2D 分支 (Pre-Norm)
        # ======================================================================
        self.norm1 = nn.LayerNorm(self.hidden_dim)
        self.ss2d = SS2D(
            d_model=self.hidden_dim,
            d_state=ss2d_d_state,
            ssm_ratio=ss2d_ratio,
            dt_rank="auto",
            forward_type=ss2d_forward_type,
            channel_first=False,  # SS2D 期望 (B, H, W, C)
        )
        
        # ======================================================================
        # MLP 分支 (Pre-Norm)
        # ======================================================================
        self.norm2 = nn.LayerNorm(self.hidden_dim)
        mlp_hidden_dim = int(self.hidden_dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=self.hidden_dim,
            hidden_features=mlp_hidden_dim,
            act_layer=nn.GELU,
            drop=0.0,
        )
        
        # ======================================================================
        # 输出后处理 (可选：当 hidden_dim != out_channels 时需要)
        # ======================================================================
        if self.hidden_dim != out_channels:
            self.output_proj = ConvNormLayer(
                self.hidden_dim, out_channels,
                kernel_size=1, norm=norm_type, act=None
            )
        else:
            self.output_proj = nn.Identity()
        
        # ======================================================================
        # 残差连接 (当 in_channels != out_channels 时需要投影)
        # ======================================================================
        if in_channels != out_channels:
            self.shortcut = ConvNormLayer(
                in_channels, out_channels,
                kernel_size=1, norm=norm_type, act=None
            )
        else:
            self.shortcut = nn.Identity()
        
        # DropPath
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
    
    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        """核心前向传播"""
        # 保存残差
        shortcut = self.shortcut(x)
        
        # 输入预处理
        x = self.input_proj(x)
        
        # 转换为 channel-last: (B, C, H, W) -> (B, H, W, C)
        x = x.permute(0, 2, 3, 1).contiguous()
        
        # SS2D 分支 (Pre-Norm + 残差)
        x = x + self.drop_path(self.ss2d(self.norm1(x)))
        
        # MLP 分支 (Pre-Norm + 残差)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        
        # 转换回 channel-first: (B, H, W, C) -> (B, C, H, W)
        x = x.permute(0, 3, 1, 2).contiguous()
        
        # 输出后处理
        x = self.output_proj(x)
        
        # 跨 block 残差连接
        x = x + shortcut
        
        return x
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training:
            return checkpoint.checkpoint(self._forward_impl, x)
        else:
            return self._forward_impl(x)


# ==============================================================================
# make_hybrid_stage: 构建灵活的混合 Stage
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
    # VSSBlock 配置
    vss_indices: List[int] = None,  # 🔥 指定哪些位置使用 VSSBlock (替换 Bottleneck)
    vss_hidden_dim: int = None,     # VSSBlock 内部隐藏维度
    ss2d_d_state: int = 16,
    ss2d_ratio: float = 1.0,
    ss2d_forward_type: str = "v2",
    mlp_ratio: float = 2.0,
    drop_path: float = 0.0,
    vss_norm_type: str = "LN",
) -> nn.Sequential:
    """
    构建灵活的混合 Stage
    
    🔥 核心特性：
    1. 可在任意位置（除 index=0 外）插入 VSSBlock
    2. VSSBlock 替换对应位置的 Bottleneck
    3. 自动处理通道数适配
    
    Args:
        num_blocks: 总 block 数量 (Bottleneck + VSSBlock)
        in_channels: Stage 输入通道数
        out_channels: Stage 输出通道数
        bottleneck_channels: Bottleneck 瓶颈层通道数
        stride: 第一个 block 的步长
        norm: Bottleneck 归一化类型
        num_groups: 分组卷积的组数
        stride_in_1x1: 是否在 1x1 卷积中使用 stride
        vss_indices: 使用 VSSBlock 的位置索引列表 (不能包含 0)
        vss_hidden_dim: VSSBlock 内部隐藏维度 (None 则等于 out_channels)
        ss2d_d_state: SS2D 状态维度
        ss2d_ratio: SS2D 扩展比例
        ss2d_forward_type: SS2D 版本
        mlp_ratio: MLP 扩展比例
        drop_path: DropPath 概率
        vss_norm_type: VSSBlock 归一化类型
    
    Returns:
        nn.Sequential: 包含所有 block 的 Sequential 模块
    """
    if vss_indices is None:
        vss_indices = []
    
    # 验证 vss_indices
    assert 0 not in vss_indices, "Index 0 is reserved for downsampling block, cannot use VSSBlock"
    assert all(0 < idx < num_blocks for idx in vss_indices), \
        f"vss_indices must be in range (0, {num_blocks}), got {vss_indices}"
    
    blocks = []
    
    for i in range(num_blocks):
        block_stride = stride if i == 0 else 1
        block_in_channels = in_channels if i == 0 else out_channels
        
        if i in vss_indices:
            # 使用 VSSBlock
            block = VSSBlock(
                in_channels=block_in_channels,
                out_channels=out_channels,
                hidden_dim=vss_hidden_dim,
                stride=1,  # VSSBlock 不做下采样
                ss2d_d_state=ss2d_d_state,
                ss2d_ratio=ss2d_ratio,
                ss2d_forward_type=ss2d_forward_type,
                mlp_ratio=mlp_ratio,
                drop_path=drop_path,
                norm_type=vss_norm_type,
            )
        else:
            # 使用标准 Bottleneck
            block = BottleneckBlock(
                in_channels=block_in_channels,
                out_channels=out_channels,
                bottleneck_channels=bottleneck_channels,
                stride=block_stride,
                num_groups=num_groups,
                norm=norm,
                stride_in_1x1=stride_in_1x1,
            )
        
        blocks.append(block)
    
    return nn.Sequential(*blocks)


# ==============================================================================
# build_hybrid_vss_backbone: 构建灵活的 Hybrid VSS 骨干网络
# ==============================================================================

@BACKBONE_REGISTRY.register()
def build_hybrid_backbone_v1(cfg, input_shape: ShapeSpec) -> Backbone:
    """
    构建灵活的 Hybrid VSS 骨干网络
    
    🔥 配置项 (cfg.MODEL.HYBRID_VSS):
        VSS_INDICES_RES2: res2 中使用 VSSBlock 的位置，默认 []
        VSS_INDICES_RES3: res3 中使用 VSSBlock 的位置，默认 [3] (最后一个)
        VSS_INDICES_RES4: res4 中使用 VSSBlock 的位置，默认 [5] (最后一个)
        VSS_INDICES_RES5: res5 中使用 VSSBlock 的位置，默认 []
        VSS_HIDDEN_DIM: VSSBlock 内部隐藏维度，默认 None (等于 out_channels)
        SS2D_D_STATE: SS2D 状态维度，默认 16
        SS2D_RATIO: SS2D 扩展比例，默认 1.0
        SS2D_FORWARD_TYPE: SS2D 版本，默认 "v2"
        MLP_RATIO: MLP 扩展比例，默认 2.0
        DROP_PATH_RATE: DropPath 概率，默认 0.1
        VSS_NORM_TYPE: VSSBlock 归一化类型，默认 "LN"
    
    结构示例 (默认配置):
        - Stem: 7x7 Conv, stride=2
        - res2: 3×Bottleneck
        - res3: 3×Bottleneck + 1×VSSBlock (index=3)
        - res4: 5×Bottleneck + 1×VSSBlock (index=5)
        - res5: 3×Bottleneck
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
    
    # Hybrid VSS 配置
    hybrid_cfg = cfg.MODEL.get("HYBRID_VSS", None)
    if hybrid_cfg is not None:
        vss_indices_res2 = list(hybrid_cfg.get("VSS_INDICES_RES2", []))
        vss_indices_res3 = list(hybrid_cfg.get("VSS_INDICES_RES3", [3]))
        vss_indices_res4 = list(hybrid_cfg.get("VSS_INDICES_RES4", [5]))
        vss_indices_res5 = list(hybrid_cfg.get("VSS_INDICES_RES5", []))
        vss_hidden_dim = hybrid_cfg.get("VSS_HIDDEN_DIM", None)
        ss2d_d_state = hybrid_cfg.get("SS2D_D_STATE", 16)
        ss2d_ratio = hybrid_cfg.get("SS2D_RATIO", 1.0)
        ss2d_forward_type = hybrid_cfg.get("SS2D_FORWARD_TYPE", "v2")
        mlp_ratio = hybrid_cfg.get("MLP_RATIO", 2.0)
        drop_path_rate = hybrid_cfg.get("DROP_PATH_RATE", 0.1)
        vss_norm_type = hybrid_cfg.get("VSS_NORM_TYPE", "LN")
    else:
        vss_indices_res2 = []
        vss_indices_res3 = [3]
        vss_indices_res4 = [5]
        vss_indices_res5 = []
        vss_hidden_dim = None
        ss2d_d_state = 16
        ss2d_ratio = 1.0
        ss2d_forward_type = "v2"
        mlp_ratio = 2.0
        drop_path_rate = 0.1
        vss_norm_type = "LN"
    
    # ResNet-50 的 block 数量
    num_blocks_per_stage = [3, 4, 6, 3]  # res2, res3, res4, res5
    
    # 计算 bottleneck 通道数
    bottleneck_channels = num_groups * width_per_group  # 64 for ResNet-50
    
    # 构建 Stem
    stem = BasicStem(
        in_channels=input_shape.channels,
        out_channels=stem_out_channels,
        norm=norm,
    )
    
    # res2 (Stage1)
    res2 = make_hybrid_stage(
        num_blocks=num_blocks_per_stage[0],
        in_channels=stem_out_channels,
        out_channels=res2_out_channels,  # 256
        bottleneck_channels=bottleneck_channels,  # 64
        stride=1,
        norm=norm,
        num_groups=num_groups,
        stride_in_1x1=stride_in_1x1,
        vss_indices=vss_indices_res2,
        vss_hidden_dim=vss_hidden_dim,
        ss2d_d_state=ss2d_d_state,
        ss2d_ratio=ss2d_ratio,
        ss2d_forward_type=ss2d_forward_type,
        mlp_ratio=mlp_ratio,
        drop_path=drop_path_rate * 0.5,  # 浅层 drop_path 较小
        vss_norm_type=vss_norm_type,
    )
    
    # res3 (Stage2)
    res3 = make_hybrid_stage(
        num_blocks=num_blocks_per_stage[1],
        in_channels=res2_out_channels,
        out_channels=res2_out_channels * 2,  # 512
        bottleneck_channels=bottleneck_channels * 2,  # 128
        stride=2,
        norm=norm,
        num_groups=num_groups,
        stride_in_1x1=stride_in_1x1,
        vss_indices=vss_indices_res3,
        vss_hidden_dim=vss_hidden_dim,
        ss2d_d_state=ss2d_d_state,
        ss2d_ratio=ss2d_ratio,
        ss2d_forward_type=ss2d_forward_type,
        mlp_ratio=mlp_ratio,
        drop_path=drop_path_rate * 0.75,
        vss_norm_type=vss_norm_type,
    )
    
    # res4 (Stage3)
    res4 = make_hybrid_stage(
        num_blocks=num_blocks_per_stage[2],
        in_channels=res2_out_channels * 2,
        out_channels=res2_out_channels * 4,  # 1024
        bottleneck_channels=bottleneck_channels * 4,  # 256
        stride=2,
        norm=norm,
        num_groups=num_groups,
        stride_in_1x1=stride_in_1x1,
        vss_indices=vss_indices_res4,
        vss_hidden_dim=vss_hidden_dim,
        ss2d_d_state=ss2d_d_state,
        ss2d_ratio=ss2d_ratio,
        ss2d_forward_type=ss2d_forward_type,
        mlp_ratio=mlp_ratio,
        drop_path=drop_path_rate,
        vss_norm_type=vss_norm_type,
    )
    
    # res5 (Stage4)
    res5 = make_hybrid_stage(
        num_blocks=num_blocks_per_stage[3],
        in_channels=res2_out_channels * 4,
        out_channels=res2_out_channels * 8,  # 2048
        bottleneck_channels=bottleneck_channels * 8,  # 512
        stride=2,
        norm=norm,
        num_groups=num_groups,
        stride_in_1x1=stride_in_1x1,
        vss_indices=vss_indices_res5,
        vss_hidden_dim=vss_hidden_dim,
        ss2d_d_state=ss2d_d_state,
        ss2d_ratio=ss2d_ratio,
        ss2d_forward_type=ss2d_forward_type,
        mlp_ratio=mlp_ratio,
        drop_path=drop_path_rate,
        vss_norm_type=vss_norm_type,
    )
    
    # 构建 ResNet
    return ResNet(
        stem=stem,
        stages=[res2, res3, res4, res5],
        num_classes=None,
        out_features=out_features,
        freeze_at=freeze_at,
    )
