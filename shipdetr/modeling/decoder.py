"""
ShipDETR Transformer 解码器 + 检测头

RT-DETR 风格架构：
- 支持 Query Selection (IoU-aware Query Selection)
- 支持动态 Query (来自 Encoder 输出)
- 🔥【关键】使用多尺度可变形注意力 (MSDeformableAttention)
- 分类头 + 回归头 (迭代优化)
- 支持辅助损失 (每层都有预测头)

所有模块按照 Detectron2 格式注册，便于后续修改和管理。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple, Dict, Optional

from detectron2.config import configurable
from detectron2.layers import ShapeSpec
from detectron2.utils.registry import Registry

# 🔥 导入多尺度可变形注意力
from .deformable_attention import MSDeformableAttention

# ============================================================================
# Registry 定义
# ============================================================================
SHIPDETR_DECODER_REGISTRY = Registry("SHIPDETR_DECODER")
SHIPDETR_DECODER_REGISTRY.__doc__ = """
Registry for ShipDETR Transformer Decoder.
"""


def build_shipdetr_decoder(cfg, input_shape: Optional[Dict[str, ShapeSpec]] = None):
    """
    构建 ShipDETR 解码器
    """
    name = cfg.MODEL.SHIPDETR.DECODER.get("NAME", "ShipDETRTransformerDecoder")
    return SHIPDETR_DECODER_REGISTRY.get(name)(cfg, input_shape)


# ============================================================================
# 辅助函数
# ============================================================================
def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """逆 Sigmoid 函数"""
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)


def gen_sineembed_for_position(pos_tensor: torch.Tensor) -> torch.Tensor:
    """
    为位置生成正弦位置编码 (参考DINO/MaskDINO)
    
    Args:
        pos_tensor: [num_queries, batch_size, 2 or 4] 位置张量
                   如果是2维，表示(x, y)中心点
                   如果是4维，表示(x, y, w, h)边界框
    
    Returns:
        pos: [num_queries, batch_size, 256 or 512] 正弦位置编码
    """
    scale = 2 * math.pi
    dim_t = torch.arange(128, dtype=torch.float32, device=pos_tensor.device)
    dim_t = 10000 ** (2 * (dim_t // 2) / 128)
    
    x_embed = pos_tensor[:, :, 0] * scale
    y_embed = pos_tensor[:, :, 1] * scale
    pos_x = x_embed[:, :, None] / dim_t
    pos_y = y_embed[:, :, None] / dim_t
    pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
    pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
    
    if pos_tensor.size(-1) == 2:
        pos = torch.cat((pos_y, pos_x), dim=2)
    elif pos_tensor.size(-1) == 4:
        w_embed = pos_tensor[:, :, 2] * scale
        pos_w = w_embed[:, :, None] / dim_t
        pos_w = torch.stack((pos_w[:, :, 0::2].sin(), pos_w[:, :, 1::2].cos()), dim=3).flatten(2)

        h_embed = pos_tensor[:, :, 3] * scale
        pos_h = h_embed[:, :, None] / dim_t
        pos_h = torch.stack((pos_h[:, :, 0::2].sin(), pos_h[:, :, 1::2].cos()), dim=3).flatten(2)

        pos = torch.cat((pos_y, pos_x, pos_w, pos_h), dim=2)
    else:
        raise ValueError("Unknown pos_tensor shape(-1):{}".format(pos_tensor.size(-1)))
    return pos


def build_2d_sincos_position_embedding(
    w: int, 
    h: int, 
    embed_dim: int = 256, 
    temperature: float = 10000.
) -> torch.Tensor:
    """
    生成 2D Sine-Cosine 位置编码
    """
    grid_w = torch.arange(w, dtype=torch.float32)
    grid_h = torch.arange(h, dtype=torch.float32)
    grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='xy')
    
    assert embed_dim % 4 == 0
    pos_dim = embed_dim // 2
    omega = torch.arange(pos_dim // 2, dtype=torch.float32)
    omega /= (pos_dim // 2)
    omega = 1. / (temperature ** omega)

    out_w = torch.einsum('m,d->md', grid_w.flatten(), omega)
    out_h = torch.einsum('m,d->md', grid_h.flatten(), omega)

    pos_emb = torch.cat([torch.sin(out_w), torch.cos(out_w), 
                         torch.sin(out_h), torch.cos(out_h)], dim=1)[None, :, :]
    return pos_emb


# ============================================================================
# MLP 模块
# ============================================================================
class MLP(nn.Module):
    """
    多层感知机
    """
    def __init__(
        self, 
        input_dim: int, 
        hidden_dim: int, 
        output_dim: int, 
        num_layers: int,
        activation: str = "relu",
    ):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )
        self.activation = nn.ReLU() if activation == "relu" else nn.SiLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = self.activation(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


# ============================================================================
# Transformer Decoder Layer (使用多尺度可变形注意力)
# ============================================================================
class TransformerDecoderLayer(nn.Module):
    """
    Transformer 解码器层 (RT-DETR 风格)
    
    🔥【关键修改】Cross-Attention 使用 MSDeformableAttention
    - 自注意力 (Self-Attention): 标准多头注意力
    - 交叉注意力 (Cross-Attention): 多尺度可变形注意力
    - 前馈网络 (FFN)
    """
    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        num_levels: int = 3,
        num_points: int = 4,
    ):
        super().__init__()
        
        # Self-Attention (标准多头注意力，batch_first=True)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        
        # 🔥【关键】Cross-Attention: 使用多尺度可变形注意力
        self.cross_attn = MSDeformableAttention(d_model, nhead, num_levels, num_points)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        
        # FFN
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.activation = nn.ReLU()
    
    def with_pos_embed(
        self, 
        tensor: torch.Tensor, 
        pos: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """添加位置编码"""
        return tensor if pos is None else tensor + pos
    
    def forward(
        self,
        tgt: torch.Tensor,
        reference_points: torch.Tensor,
        memory: torch.Tensor,
        memory_spatial_shapes: List[Tuple[int, int]],
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        query_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            tgt: [batch_size, num_queries, d_model] 查询特征
            reference_points: [batch_size, num_queries, num_levels, 4] 参考点
            memory: [batch_size, sum(H_i*W_i), d_model] 编码器输出
            memory_spatial_shapes: [(H_0, W_0), (H_1, W_1), ...] 各层特征图尺寸
            tgt_mask: [num_queries, num_queries] 自注意力掩码 (CDN 使用)
            memory_mask: [batch_size, sum(H_i*W_i)] padding mask
            query_pos: [batch_size, num_queries, d_model] 查询位置编码
        """
        # Self-Attention
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2, _ = self.self_attn(q, k, value=tgt, attn_mask=tgt_mask)
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        
        # 🔥【关键】Cross-Attention with MSDeformableAttention
        tgt2 = self.cross_attn(
            query=self.with_pos_embed(tgt, query_pos),
            reference_points=reference_points,
            value=memory,
            value_spatial_shapes=memory_spatial_shapes,
            value_mask=memory_mask,
        )
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        
        # FFN
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout4(tgt2)
        tgt = self.norm3(tgt)
        
        return tgt


# ============================================================================
# ShipDETR Transformer Decoder
# ============================================================================
@SHIPDETR_DECODER_REGISTRY.register()
class ShipDETRTransformerDecoder(nn.Module):
    """
    ShipDETR Transformer 解码器 (RT-DETR 风格)
    
    功能：
    - 支持 Query Selection 产生的动态 Query
    - 🔥【关键】使用多尺度可变形注意力 (MSDeformableAttention)
    - 分类头 + 回归头 (迭代优化，每层修正预测)
    - 支持辅助损失 (每层都有预测头)
    """
    
    @configurable
    def __init__(
        self,
        *,
        hidden_dim: int,
        num_queries: int,
        num_classes: int,
        num_decoder_layers: int,
        nheads: int,
        dim_feedforward: int,
        dropout: float,
        return_intermediate: bool,
        num_reg_layers: int,
        num_cls_layers: int,
        num_levels: int = 3,
        num_points: int = 4,
    ):
        """
        Args:
            hidden_dim: 隐藏层维度
            num_queries: Object Queries 数量
            num_classes: 类别数
            num_decoder_layers: Decoder 层数
            nheads: 注意力头数
            dim_feedforward: FFN 隐藏层维度
            dropout: Dropout 比例
            return_intermediate: 是否返回中间层结果
            num_reg_layers: 回归头 MLP 层数
            num_cls_layers: 分类头 MLP 层数
            num_levels: 多尺度特征层数
            num_points: 每个参考点采样点数
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries
        self.num_classes = num_classes
        self.num_decoder_layers = num_decoder_layers
        self.return_intermediate = return_intermediate
        self.num_levels = num_levels
        
        # 可学习的 Object Queries (兼容模式，当不使用 Query Selection 时启用)
        self.query_embed = nn.Embedding(num_queries, hidden_dim * 2)  # 包含 content 和 pos
        
        # 🔥【关键】Transformer Decoder Layers (使用 MSDeformableAttention)
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(
                d_model=hidden_dim,
                nhead=nheads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                num_levels=num_levels,
                num_points=num_points,
            )
            for _ in range(num_decoder_layers)
        ])
        
        # 每层独立的检测头 (RT-DETR 风格：迭代修正)
        self.class_embed = nn.ModuleList([
            nn.Linear(hidden_dim, num_classes)
            for _ in range(num_decoder_layers)
        ])
        
        self.bbox_embed = nn.ModuleList([
            MLP(hidden_dim, hidden_dim, 4, num_reg_layers)
            for _ in range(num_decoder_layers)
        ])
        
        # 🔥【RT-DETR 风格】Reference Point 投影层
        # 直接将4维bbox坐标(cx, cy, w, h)投影到hidden_dim
        self.ref_point_head = MLP(4, hidden_dim * 2, hidden_dim, 2)
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        """权重初始化"""
        # 初始化 query embedding
        nn.init.normal_(self.query_embed.weight)
        
        # 初始化分类头 (Prior probability)
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        for head in self.class_embed:
            nn.init.constant_(head.bias, bias_value)
        
        # 初始化回归头
        for head in self.bbox_embed:
            nn.init.constant_(head.layers[-1].weight, 0)
            nn.init.constant_(head.layers[-1].bias, 0)
    
    @classmethod
    def from_config(cls, cfg, input_shape: Optional[Dict[str, ShapeSpec]] = None):
        """从配置文件创建解码器"""
        return {
            "hidden_dim": cfg.MODEL.SHIPDETR.HIDDEN_DIM,
            "num_queries": cfg.MODEL.SHIPDETR.NUM_QUERIES,
            "num_classes": cfg.MODEL.SHIPDETR.NUM_CLASSES,
            "num_decoder_layers": cfg.MODEL.SHIPDETR.DECODER.NUM_DECODER_LAYERS,
            "nheads": cfg.MODEL.SHIPDETR.DECODER.NHEADS,
            "dim_feedforward": cfg.MODEL.SHIPDETR.DECODER.DIM_FEEDFORWARD,
            "dropout": cfg.MODEL.SHIPDETR.DECODER.DROPOUT,
            "return_intermediate": cfg.MODEL.SHIPDETR.DECODER.RETURN_INTERMEDIATE,
            "num_reg_layers": cfg.MODEL.SHIPDETR.HEAD.NUM_REG_LAYERS,
            "num_cls_layers": cfg.MODEL.SHIPDETR.HEAD.NUM_CLS_LAYERS,
            "num_levels": cfg.MODEL.SHIPDETR.DECODER.NUM_FEATURE_LEVELS,
            "num_points": cfg.MODEL.SHIPDETR.DECODER.get("NUM_POINTS", 4),
        }

    def forward(
        self,
        memory: torch.Tensor,
        spatial_shapes: List[Tuple[int, int]],
        memory_mask: Optional[torch.Tensor] = None,
        target: Optional[torch.Tensor] = None,
        init_reference: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播 (RT-DETR 风格)
        
        🔥【关键】使用多尺度可变形注意力
        
        Args:
            memory: [batch_size, sum(H_i*W_i), C] 编码器输出的多尺度特征
            spatial_shapes: [(H_0, W_0), (H_1, W_1), ...] 各层特征图的空间尺寸
            memory_mask: [batch_size, sum(H_i*W_i)] padding mask (可选)
            target: [batch_size, num_queries, C] Query Selection 产生的 Content Query (可选)
            init_reference: [batch_size, num_queries, 4] Query Selection 产生的初始参考点 (可选)
            attn_mask: [num_queries, num_queries] CDN 自注意力掩码 (可选)
        
        Returns:
            pred_logits: [num_layers, batch_size, num_queries, num_classes] 分类预测
            pred_boxes: [num_layers, batch_size, num_queries, 4] 边界框预测 (归一化坐标)
        """
        batch_size = memory.shape[0]
        device = memory.device
        
        # 初始化 queries
        if target is not None and init_reference is not None:
            # RT-DETR 模式：使用 Query Selection 产生的动态 query
            tgt = target  # [B, num_queries, C]
            reference_points = init_reference  # [B, num_queries, 4]
        else:
            # 兼容模式：使用可学习的 Object Queries
            query_embed = self.query_embed.weight  # [num_queries, 2*C]
            query_embed = query_embed.unsqueeze(0).repeat(batch_size, 1, 1)  # [B, num_queries, 2*C]
            tgt = query_embed[..., :self.hidden_dim]  # Content query
            
            # 初始化参考点为图像中心
            reference_points = torch.full(
                (batch_size, self.num_queries, 4), 0.5, device=device
            )  # [B, num_queries, 4] 初始化为 (0.5, 0.5, 0.5, 0.5)
        
        # 存储中间层结果
        intermediate_class = []
        intermediate_boxes = []
        
        # Decoder forward
        for layer_idx, decoder_layer in enumerate(self.decoder_layers):
            # 🔥【关键】生成 query position embedding
            query_pos = self.ref_point_head(reference_points)  # [B, num_queries, C]
            
            # 🔥【关键】扩展 reference_points 到多尺度
            # [B, num_queries, 4] -> [B, num_queries, num_levels, 4]
            reference_points_input = reference_points.unsqueeze(2).repeat(1, 1, self.num_levels, 1)
            
            # Decoder Layer (使用 MSDeformableAttention)
            tgt = decoder_layer(
                tgt=tgt,
                reference_points=reference_points_input,
                memory=memory,
                memory_spatial_shapes=spatial_shapes,
                tgt_mask=attn_mask,
                memory_mask=memory_mask,
                query_pos=query_pos,
            )
            
            # 每层都进行预测 (迭代修正)
            outputs_class = self.class_embed[layer_idx](tgt)  # [B, num_queries, num_classes]
            
            # 回归头预测的是相对于参考点的偏移量
            bbox_delta = self.bbox_embed[layer_idx](tgt)  # [B, num_queries, 4]
            
            # 🔥【关键】将偏移量加到参考点上，然后 sigmoid
            outputs_coord = (inverse_sigmoid(reference_points) + bbox_delta).sigmoid()
            
            # 更新参考点 (用于下一层) - detach防止梯度回传影响前面层
            reference_points = outputs_coord.detach()
            
            intermediate_class.append(outputs_class)
            intermediate_boxes.append(outputs_coord)
        
        # Stack 所有层的预测结果
        pred_logits = torch.stack(intermediate_class)  # [num_layers, B, num_queries, num_classes]
        pred_boxes = torch.stack(intermediate_boxes)   # [num_layers, B, num_queries, 4]
        
        return {
            "pred_logits": pred_logits,
            "pred_boxes": pred_boxes,
        }
