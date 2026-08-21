"""
Multi-Scale Deformable Attention (MSDeformableAttention)

参考 RT-DETR 官方实现:
https://github.com/lyuwenyu/RT-DETR/blob/main/rtdetrv2_pytorch/src/zoo/rtdetr/rtdetr_decoder.py

这是 RT-DETR/DETR 系列模型的核心组件，用于：
1. 基于 reference_points 进行局部采样
2. 多尺度特征融合
3. 边界框迭代优化
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from typing import List, Tuple


def deformable_attention_core_func(
    value: torch.Tensor,
    value_spatial_shapes: List[Tuple[int, int]],
    sampling_locations: torch.Tensor,
    attention_weights: torch.Tensor
) -> torch.Tensor:
    """
    可变形注意力的核心采样函数
    
    Args:
        value: [bs, value_length, n_head, c] 值特征
        value_spatial_shapes: [(H_0, W_0), (H_1, W_1), ...] 各层特征图尺寸
        sampling_locations: [bs, query_length, n_head, n_levels, n_points, 2] 采样位置 (归一化坐标)
        attention_weights: [bs, query_length, n_head, n_levels, n_points] 注意力权重
    
    Returns:
        output: [bs, query_length, n_head * c]
    """
    bs, _, n_head, c = value.shape
    _, Len_q, _, n_levels, n_points, _ = sampling_locations.shape
    
    # 按层分割 value
    split_shape = [h * w for h, w in value_spatial_shapes]
    value_list = value.split(split_shape, dim=1)
    
    # 将归一化坐标转换为 grid_sample 需要的 [-1, 1] 范围
    sampling_grids = 2 * sampling_locations - 1
    
    sampling_value_list = []
    for level, (h, w) in enumerate(value_spatial_shapes):
        # [bs, H*W, n_head, c] -> [bs, n_head, c, H, W] -> [bs*n_head, c, H, W]
        value_l = value_list[level].permute(0, 2, 3, 1).reshape(bs * n_head, c, h, w)
        
        # [bs, Len_q, n_head, n_points, 2] -> [bs, n_head, Len_q, n_points, 2] -> [bs*n_head, Len_q, n_points, 2]
        sampling_grid_l = sampling_grids[:, :, :, level].permute(0, 2, 1, 3, 4).flatten(0, 1)
        
        # grid_sample: [bs*n_head, c, Len_q, n_points]
        sampling_value_l = F.grid_sample(
            value_l,
            sampling_grid_l,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False
        )
        sampling_value_list.append(sampling_value_l)
    
    # [bs, Len_q, n_head, n_levels, n_points] -> [bs*n_head, 1, Len_q, n_levels*n_points]
    attention_weights = attention_weights.permute(0, 2, 1, 3, 4).reshape(
        bs * n_head, 1, Len_q, n_levels * n_points
    )
    
    # stack 所有层的采样值并加权求和
    # [bs*n_head, c, Len_q, n_levels, n_points] -> [bs*n_head, c, Len_q, n_levels*n_points]
    output = (
        torch.stack(sampling_value_list, dim=-2).flatten(-2) * attention_weights
    ).sum(-1).reshape(bs, n_head * c, Len_q)
    
    return output.permute(0, 2, 1)  # [bs, Len_q, n_head * c]


class MSDeformableAttention(nn.Module):
    """
    多尺度可变形注意力模块
    
    核心思想：
    - 不是对所有位置做全局注意力
    - 而是基于 reference_points，在多尺度特征图上采样少量关键位置
    - 然后对采样点进行加权聚合
    
    这使得模型能够：
    1. 关注与目标相关的局部区域
    2. 高效处理高分辨率特征
    3. 通过 reference_points 实现边界框的迭代优化
    """
    
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_levels: int = 3,
        num_points: int = 4,
    ):
        """
        Args:
            embed_dim: 嵌入维度
            num_heads: 注意力头数
            num_levels: 多尺度特征层数
            num_points: 每个参考点在每层采样的点数
        """
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        self.total_points = num_heads * num_levels * num_points
        
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        # 采样偏移预测
        self.sampling_offsets = nn.Linear(embed_dim, self.total_points * 2)
        
        # 注意力权重预测
        self.attention_weights = nn.Linear(embed_dim, self.total_points)
        
        # 值投影
        self.value_proj = nn.Linear(embed_dim, embed_dim)
        
        # 输出投影
        self.output_proj = nn.Linear(embed_dim, embed_dim)
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        """初始化参数（RT-DETR 官方初始化方式）"""
        # sampling_offsets: 初始化为网格偏移
        init.constant_(self.sampling_offsets.weight, 0)
        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = grid_init / grid_init.abs().max(-1, keepdim=True).values
        grid_init = grid_init.reshape(self.num_heads, 1, 1, 2).tile([1, self.num_levels, self.num_points, 1])
        scaling = torch.arange(1, self.num_points + 1, dtype=torch.float32).reshape(1, 1, -1, 1)
        grid_init *= scaling
        self.sampling_offsets.bias.data[...] = grid_init.flatten()
        
        # attention_weights
        init.constant_(self.attention_weights.weight, 0)
        init.constant_(self.attention_weights.bias, 0)
        
        # projections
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
        value_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            query: [bs, query_length, embed_dim] 查询特征
            reference_points: [bs, query_length, num_levels, 2] 或 [bs, query_length, num_levels, 4]
                             参考点坐标 (归一化，范围 [0, 1])
                             2维: (x, y) 中心点
                             4维: (x, y, w, h) 边界框
            value: [bs, value_length, embed_dim] 值特征
            value_spatial_shapes: [(H_0, W_0), (H_1, W_1), ...] 各层特征图尺寸
            value_mask: [bs, value_length] 可选的 padding mask
        
        Returns:
            output: [bs, query_length, embed_dim]
        """
        bs, Len_q = query.shape[:2]
        Len_v = value.shape[1]
        
        # 值投影
        value = self.value_proj(value)
        
        # 应用 mask
        if value_mask is not None:
            value = value * value_mask.unsqueeze(-1).to(value.dtype)
        
        # reshape for multi-head
        value = value.reshape(bs, Len_v, self.num_heads, self.head_dim)
        
        # 预测采样偏移
        sampling_offsets = self.sampling_offsets(query).reshape(
            bs, Len_q, self.num_heads, self.num_levels, self.num_points, 2
        )
        
        # 预测注意力权重
        attention_weights = self.attention_weights(query).reshape(
            bs, Len_q, self.num_heads, self.num_levels * self.num_points
        )
        attention_weights = F.softmax(attention_weights, dim=-1).reshape(
            bs, Len_q, self.num_heads, self.num_levels, self.num_points
        )
        
        # 计算采样位置
        if reference_points.shape[-1] == 2:
            # reference_points: [bs, Len_q, num_levels, 2]
            # 偏移量归一化
            offset_normalizer = torch.tensor(value_spatial_shapes, device=query.device, dtype=query.dtype)
            offset_normalizer = offset_normalizer.flip([1]).reshape(1, 1, 1, self.num_levels, 1, 2)
            
            sampling_locations = reference_points.reshape(
                bs, Len_q, 1, self.num_levels, 1, 2
            ) + sampling_offsets / offset_normalizer
            
        elif reference_points.shape[-1] == 4:
            # reference_points: [bs, Len_q, num_levels, 4] (cx, cy, w, h)
            # 偏移量按照框的大小缩放
            sampling_locations = (
                reference_points[:, :, None, :, None, :2] + 
                sampling_offsets / self.num_points * reference_points[:, :, None, :, None, 2:] * 0.5
            )
        else:
            raise ValueError(f"reference_points last dim must be 2 or 4, got {reference_points.shape[-1]}")
        
        # 可变形注意力核心计算
        output = deformable_attention_core_func(
            value, value_spatial_shapes, sampling_locations, attention_weights
        )
        
        # 输出投影
        output = self.output_proj(output)
        
        return output
