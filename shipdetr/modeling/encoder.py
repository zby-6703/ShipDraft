"""
ShipDETR 混合编码器 (Hybrid Encoder)

架构参考 RT-DETR，包含：
- AIFI (Attention-based Intra-scale Feature Interaction): 在最大分辨率特征图上进行窗口注意力
- CCFM (CNN-based Cross-scale Feature Fusion Module): 跨尺度特征融合

所有模块按照 Detectron2 格式注册，便于后续修改和管理。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple, Dict, Optional

from detectron2.config import configurable
from detectron2.layers import Conv2d, ShapeSpec, get_norm
from detectron2.utils.registry import Registry

# ============================================================================
# Registry 定义
# ============================================================================
SHIPDETR_ENCODER_REGISTRY = Registry("SHIPDETR_ENCODER")
SHIPDETR_ENCODER_REGISTRY.__doc__ = """
Registry for ShipDETR Hybrid Encoder.
"""


def build_shipdetr_encoder(cfg, input_shape: Dict[str, ShapeSpec]):
    """
    构建 ShipDETR 编码器
    """
    name = cfg.MODEL.SHIPDETR.ENCODER.get("NAME", "ShipDETRHybridEncoder")
    return SHIPDETR_ENCODER_REGISTRY.get(name)(cfg, input_shape)


# ============================================================================
# 辅助函数
# ============================================================================
def build_2d_sincos_position_embedding(w: int, h: int, embed_dim: int = 256, temperature: float = 10000.):
    """
    生成 2D Sine-Cosine 位置编码
    
    Args:
        w: 宽度
        h: 高度
        embed_dim: 嵌入维度
        temperature: 温度参数
    
    Returns:
        位置编码 [1, H*W, embed_dim]
    """
    grid_w = torch.arange(w, dtype=torch.float32)
    grid_h = torch.arange(h, dtype=torch.float32)
    grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='xy')
    
    assert embed_dim % 4 == 0, 'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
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
# 基础模块
# ============================================================================
class RepVggBlock(nn.Module):
    """
    RepVGG 风格的卷积块
    
    训练时使用多分支结构 (3x3 + 1x1)，推理时可以重参数化为单个 3x3 卷积
    
    重参数化原理：
    - 3x3 conv + BN 可以融合为一个 3x3 conv
    - 1x1 conv + BN 可以扩展为 3x3 conv (中心权重)
    - 两个 3x3 conv 可以直接相加
    """
    def __init__(self, ch_in: int, ch_out: int, act: str = 'relu', norm: str = "BN"):
        super().__init__()
        self.ch_in = ch_in
        self.ch_out = ch_out
        self.deploy = False
        
        # 训练时的多分支结构
        self.conv1 = Conv2d(ch_in, ch_out, 3, 1, 1, bias=False, norm=get_norm(norm, ch_out))
        self.conv2 = Conv2d(ch_in, ch_out, 1, 1, 0, bias=False, norm=get_norm(norm, ch_out))
        self.act = nn.SiLU() if act == 'silu' else nn.ReLU()

    def forward(self, x):
        if self.deploy:
            # 推理时使用融合后的单个卷积
            return self.act(self.conv_deploy(x))
        else:
            # 训练时使用多分支
            return self.act(self.conv1(x) + self.conv2(x))
    
    def convert_to_deploy(self):
        """
        将多分支结构重参数化为单个 3x3 卷积
        
        推理时调用此方法，可以显著提升推理速度 (约 30%)
        """
        if self.deploy:
            return
        
        # 融合 conv1 (3x3) 和其 BN
        kernel1, bias1 = self._fuse_conv_bn(self.conv1)
        
        # 融合 conv2 (1x1) 和其 BN，并扩展为 3x3
        kernel2, bias2 = self._fuse_conv_bn(self.conv2)
        kernel2 = F.pad(kernel2, [1, 1, 1, 1])  # 1x1 -> 3x3 (中心填充)
        
        # 合并两个分支
        kernel = kernel1 + kernel2
        bias = bias1 + bias2
        
        # 创建部署用的单个卷积
        self.conv_deploy = nn.Conv2d(
            self.ch_in, self.ch_out, 3, 1, 1, bias=True
        )
        self.conv_deploy.weight.data = kernel
        self.conv_deploy.bias.data = bias
        
        # 删除原来的模块
        del self.conv1
        del self.conv2
        
        self.deploy = True
    
    def _fuse_conv_bn(self, conv_module):
        """
        融合卷积和 BatchNorm
        
        Conv: y = W * x
        BN: y = gamma * (x - mean) / sqrt(var + eps) + beta
           = gamma / sqrt(var + eps) * x + (beta - gamma * mean / sqrt(var + eps))
        
        融合后: y = (gamma / sqrt(var + eps) * W) * x + (beta - gamma * mean / sqrt(var + eps))
        """
        # 获取卷积权重
        conv = conv_module
        kernel = conv.weight.data
        
        # 获取 BN 参数 (Detectron2 的 Conv2d 有 norm 属性)
        if hasattr(conv, 'norm') and conv.norm is not None:
            bn = conv.norm
            if hasattr(bn, 'running_mean'):  # 标准 BN
                running_mean = bn.running_mean
                running_var = bn.running_var
                gamma = bn.weight
                beta = bn.bias
                eps = bn.eps
            else:  # FrozenBatchNorm2d
                running_mean = bn.running_mean
                running_var = bn.running_var
                gamma = bn.weight
                beta = bn.bias
                eps = bn.eps if hasattr(bn, 'eps') else 1e-5
            
            std = (running_var + eps).sqrt()
            t = (gamma / std).view(-1, 1, 1, 1)
            
            fused_kernel = kernel * t
            fused_bias = beta - running_mean * gamma / std
        else:
            fused_kernel = kernel
            fused_bias = torch.zeros(kernel.size(0), device=kernel.device)
        
        return fused_kernel, fused_bias


class CSPRepLayer(nn.Module):
    """
    CSP (Cross Stage Partial) 风格的 RepVGG 层
    
    将输入分为两个分支，一个经过多个 RepVggBlock，另一个直接连接
    """
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        num_blocks: int = 3, 
        norm: str = "BN"
    ):
        super().__init__()
        self.conv1 = Conv2d(in_channels, out_channels, 1, 1, 0, norm=get_norm(norm, out_channels))
        self.conv2 = Conv2d(in_channels, out_channels, 1, 1, 0, norm=get_norm(norm, out_channels))
        self.bottlenecks = nn.Sequential(*[
            RepVggBlock(out_channels, out_channels, act='silu', norm=norm) 
            for _ in range(num_blocks)
        ])
    
    def forward(self, x):
        x0 = self.conv1(x)
        x1 = self.conv2(x)
        out = self.bottlenecks(x0)
        return out + x1


class TransformerEncoderLayer(nn.Module):
    """
    标准 Transformer 编码器层
    
    包含：
    - 多头自注意力 (可选位置编码注入)
    - 前馈网络 (FFN)
    - 残差连接和层归一化
    """
    def __init__(
        self, 
        d_model: int, 
        nhead: int, 
        dim_feedforward: int = 2048, 
        dropout: float = 0.1
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self, 
        src: torch.Tensor, 
        src_mask: Optional[torch.Tensor] = None, 
        src_key_padding_mask: Optional[torch.Tensor] = None, 
        pos_embed: Optional[torch.Tensor] = None
    ):
        """
        Args:
            src: [SeqLen, Batch, Dim]
            pos_embed: [SeqLen, 1 or Batch, Dim] 位置编码
        """
        src2 = self.norm1(src)
        q = k = src2
        
        # 注入位置编码
        if pos_embed is not None:
            q = q + pos_embed
            k = k + pos_embed
            
        src2 = self.self_attn(q, k, value=src2, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(F.relu(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src


# ============================================================================
# 窗口注意力辅助函数
# ============================================================================
def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    将特征图划分为不重叠的窗口
    
    Args:
        x: [B, C, H, W]
        window_size: 窗口大小
    
    Returns:
        windows: [B*num_windows, C, window_size, window_size]
    """
    B, C, H, W = x.shape
    x = x.view(B, C, H // window_size, window_size, W // window_size, window_size)
    windows = x.permute(0, 2, 4, 1, 3, 5).contiguous().view(-1, C, window_size, window_size)
    return windows


def window_reverse(
    windows: torch.Tensor, 
    window_size: int, 
    H: int, 
    W: int
) -> torch.Tensor:
    """
    将窗口合并回特征图
    
    Args:
        windows: [B*num_windows, C, window_size, window_size]
        window_size: 窗口大小
        H, W: 原始特征图尺寸
    
    Returns:
        x: [B, C, H, W]
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, -1, window_size, window_size)
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous().view(B, -1, H, W)
    return x


# ============================================================================
# ShipDETR 混合编码器
# ============================================================================
@SHIPDETR_ENCODER_REGISTRY.register()
class ShipDETRHybridEncoder(nn.Module):
    """
    ShipDETR 混合编码器 (按照 RT-DETR 正确架构)
    
    架构：
    1. AIFI: 在 S5 (stride=32) 上进行全局/窗口注意力（语义最强、分辨率最低）
    2. Top-Down: S5_AIFI -> N4 -> N3 (FPN 风格)
    3. Bottom-Up: N3 -> P4 -> P5 (PAN 风格)
    
    输入: [res3, res4, res5] (stride=8, 16, 32)
    输出: 
        - encoder_outputs: [P3, P4, P5] 多尺度特征
        - memory: 扁平化的多尺度特征，用于 Query Selection 和 Decoder
        - spatial_shapes: 各层特征图的空间尺寸
    """
    
    @configurable
    def __init__(
        self,
        input_shape: Dict[str, ShapeSpec],
        *,
        in_features: List[str],
        hidden_dim: int,
        num_encoder_layers: int,
        nheads: int,
        dim_feedforward: int,
        dropout: float,
        norm: str,
        window_size: int,
        num_csp_blocks: int,
    ):
        """
        Args:
            input_shape: 输入特征图的 shape 字典
            in_features: 使用的输入特征名称列表
            hidden_dim: 隐藏层维度
            num_encoder_layers: AIFI Transformer 层数
            nheads: 注意力头数
            dim_feedforward: FFN 隐藏层维度
            dropout: Dropout 比例
            norm: 归一化类型
            window_size: 窗口注意力大小
            num_csp_blocks: CSPRepLayer 中的 block 数量
        """
        super().__init__()
        
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.window_size = window_size
        
        # 获取输入通道数
        in_channels = [input_shape[f].channels for f in in_features]
        
        # 输入投影层：将 backbone 特征投影到统一的 hidden_dim
        self.input_proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch, hidden_dim, 1, bias=False),
                nn.BatchNorm2d(hidden_dim) if norm == "BN" else nn.GroupNorm(32, hidden_dim)
            ) for ch in in_channels
        ])

        # AIFI Transformer Encoder (在 stride=32 的 S5 上进行注意力)
        self.encoder = nn.ModuleList([
            TransformerEncoderLayer(hidden_dim, nheads, dim_feedforward, dropout)
            for _ in range(num_encoder_layers)
        ])
        
        # Top-Down Path (自顶向下融合) - 先做 FPN
        # S5 -> N4 -> N3
        self.top_down_blocks = nn.ModuleList([
            CSPRepLayer(hidden_dim, hidden_dim, num_blocks=num_csp_blocks, norm=norm) 
            for _ in range(len(in_channels) - 1)
        ])
        
        # Bottom-Up Path (自底向上融合) - 再做 PAN
        # N3 -> P4 -> P5
        self.bottom_up_convs = nn.ModuleList([
             Conv2d(hidden_dim, hidden_dim, 3, 2, 1, norm=get_norm(norm, hidden_dim))
             for _ in range(len(in_channels) - 1)
        ])
        
        self.bottom_up_blocks = nn.ModuleList([
            CSPRepLayer(hidden_dim, hidden_dim, num_blocks=num_csp_blocks, norm=norm) 
            for _ in range(len(in_channels) - 1)
        ])
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    @classmethod
    def from_config(cls, cfg, input_shape: Dict[str, ShapeSpec]):
        """从配置文件创建编码器"""
        in_features = cfg.MODEL.SHIPDETR.IN_FEATURES
        
        return {
            "input_shape": input_shape,
            "in_features": in_features,
            "hidden_dim": cfg.MODEL.SHIPDETR.HIDDEN_DIM,
            "num_encoder_layers": cfg.MODEL.SHIPDETR.ENCODER.NUM_ENCODER_LAYERS,
            "nheads": cfg.MODEL.SHIPDETR.ENCODER.NHEADS,
            "dim_feedforward": cfg.MODEL.SHIPDETR.ENCODER.DIM_FEEDFORWARD,
            "dropout": cfg.MODEL.SHIPDETR.ENCODER.DROPOUT,
            "norm": cfg.MODEL.SHIPDETR.ENCODER.NORM,
            "window_size": cfg.MODEL.SHIPDETR.ENCODER.WINDOW_SIZE,
            "num_csp_blocks": cfg.MODEL.SHIPDETR.ENCODER.NUM_CSP_BLOCKS,
        }

    def forward(self, features: Dict[str, torch.Tensor]) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        前向传播
        
        RT-DETR 正确架构：
        1. AIFI: 在 S5 (stride=32) 上进行注意力，因为 S5 语义最强、分辨率最低
        2. Top-Down: S5_AIFI -> N4 -> N3
        3. Bottom-Up: N3 -> P4 -> P5
        
        Args:
            features: backbone 输出的特征字典 {name: tensor}
        
        Returns:
            encoder_outputs: [P3, P4, P5] 多尺度特征 (stride=8, 16, 32)
            memory: 用于 decoder 和 Query Selection 的扁平化多尺度特征
        """
        # 提取输入特征
        feats = [features[f] for f in self.in_features]
        
        # 投影到统一维度
        projs = [proj(f) for proj, f in zip(self.input_proj, feats)]
        s3, s4, s5 = projs[0], projs[1], projs[2]  # stride=8, 16, 32
        
        # =====================================================================
        # AIFI on S5 (stride=32) - 语义最强的特征层
        # S5 分辨率最低，可以直接使用全局注意力或窗口注意力
        # =====================================================================
        B, C, H5, W5 = s5.shape
        ws = self.window_size
        
        # 对于 S5，如果尺寸足够小，使用全局注意力；否则使用窗口注意力
        use_global_attn = (H5 * W5) <= (ws * ws * 4)  # 如果序列长度不太长，使用全局注意力
        
        if use_global_attn:
            # 全局注意力
            pos_embed = build_2d_sincos_position_embedding(W5, H5, self.hidden_dim).to(s5.device)
            pos_embed = pos_embed.permute(1, 0, 2)  # [H5*W5, 1, C]
            
            s5_flat = s5.flatten(2).permute(2, 0, 1)  # [H5*W5, B, C]
            
            for layer in self.encoder:
                s5_flat = layer(s5_flat, pos_embed=pos_embed)
            
            s5_aifi = s5_flat.permute(1, 2, 0).reshape(B, C, H5, W5)
        else:
            # 窗口注意力 (对于大尺寸特征图)
            pad_r = (ws - W5 % ws) % ws
            pad_b = (ws - H5 % ws) % ws
            if pad_r > 0 or pad_b > 0:
                s5_padded = F.pad(s5, (0, pad_r, 0, pad_b))
            else:
                s5_padded = s5
            _, _, Hp, Wp = s5_padded.shape
            
            s5_windows = window_partition(s5_padded, ws)
            
            pos_embed = build_2d_sincos_position_embedding(ws, ws, self.hidden_dim).to(s5.device)
            pos_embed = pos_embed.permute(1, 0, 2)  # [ws*ws, 1, C]
            
            s5_flat = s5_windows.flatten(2).permute(2, 0, 1)  # [ws*ws, B*num_windows, C]
            
            for layer in self.encoder:
                s5_flat = layer(s5_flat, pos_embed=pos_embed)
            
            s5_windows = s5_flat.permute(1, 2, 0).reshape(-1, C, ws, ws)
            s5_aifi = window_reverse(s5_windows, ws, Hp, Wp)
            
            if pad_r > 0 or pad_b > 0:
                s5_aifi = s5_aifi[:, :, :H5, :W5].contiguous()
        
        # =====================================================================
        # Top-Down Path: S5_AIFI -> N4 -> N3
        # =====================================================================
        # S5 -> N4
        s5_up = F.interpolate(s5_aifi, size=s4.shape[2:], mode='nearest')
        n4 = self.top_down_blocks[0](s5_up + s4)
        
        # N4 -> N3
        n4_up = F.interpolate(n4, size=s3.shape[2:], mode='nearest')
        n3 = self.top_down_blocks[1](n4_up + s3)
        
        # =====================================================================
        # Bottom-Up Path: N3 -> P4 -> P5
        # =====================================================================
        # N3 -> P4
        n3_down = self.bottom_up_convs[0](n3)
        if n3_down.shape[2:] != n4.shape[2:]:
            n3_down = F.interpolate(n3_down, size=n4.shape[2:], mode='bilinear', align_corners=False)
        p4 = self.bottom_up_blocks[0](n3_down + n4)
        
        # P4 -> P5
        p4_down = self.bottom_up_convs[1](p4)
        if p4_down.shape[2:] != s5_aifi.shape[2:]:
            p4_down = F.interpolate(p4_down, size=s5_aifi.shape[2:], mode='bilinear', align_corners=False)
        p5 = self.bottom_up_blocks[1](p4_down + s5_aifi)
        
        # =====================================================================
        # 输出
        # =====================================================================
        p3 = n3
        encoder_outputs = [p3, p4, p5]  # stride=8, 16, 32
        
        # 将多尺度特征扁平化，用于 Query Selection 和 Decoder
        # memory: [B, sum(H_i * W_i), C]
        memory_list = []
        spatial_shapes = []
        for feat in encoder_outputs:
            b, c, h, w = feat.shape
            spatial_shapes.append((h, w))
            memory_list.append(feat.flatten(2).permute(0, 2, 1))  # [B, H*W, C]
        
        memory = torch.cat(memory_list, dim=1)  # [B, sum(H_i * W_i), C]
        
        return encoder_outputs, memory, spatial_shapes
    
    @property
    def output_shape(self) -> Dict[str, ShapeSpec]:
        """返回输出特征的 shape"""
        return {
            "n3": ShapeSpec(channels=self.hidden_dim, stride=8),
            "n4": ShapeSpec(channels=self.hidden_dim, stride=16),
            "n5": ShapeSpec(channels=self.hidden_dim, stride=32),
        }
