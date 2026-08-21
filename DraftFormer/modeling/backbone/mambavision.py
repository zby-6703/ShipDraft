import torch
import torch.nn as nn
from detectron2.modeling import BACKBONE_REGISTRY, Backbone, ShapeSpec
from .mambavision_src.mamba_vision import MambaVision, window_partition, window_reverse

class D2MambaVision(Backbone):
    """
    Detectron2 包装器，用于 MambaVision backbone。
    
    注意：参数必须与官方预训练权重匹配！
    使用 tools/convert_mambavision_weights.py 转换权重后再加载。
    """
    def __init__(self, cfg, input_shape, depths, num_heads, window_size, dim, 
                 drop_path_rate, in_dim=64, mlp_ratio=4, layer_scale=None, 
                 layer_scale_conv=None, resolution=224):
        super().__init__()

        self.model = MambaVision(
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            dim=dim,
            in_dim=in_dim,  # 🔥 使用正确的 in_dim (Base/Large 用 64)
            mlp_ratio=mlp_ratio,
            drop_path_rate=drop_path_rate,
            layer_scale=layer_scale,  # 🔥 Base 需要 layer_scale=1e-5
            layer_scale_conv=layer_scale_conv,
            resolution=resolution,
            num_classes=0  # 不需要分类头
        )
        
        # 🔥 不在这里加载预训练权重！
        # Detectron2 的 checkpointer 会自动加载 MODEL.WEIGHTS
        # 权重需要使用 tools/convert_mambavision_weights.py 预先转换为 D2 格式
        # 转换后的权重键名格式: backbone.model.xxx

        self._out_feature_strides = {"res2": 4, "res3": 8, "res4": 16, "res5": 32}
        self.dim = dim
        
        # 🔥 动态计算通道数，适配所有 MambaVision 变体
        # res2: Stage1 Blocks输出 (Downsample前) - stride=4
        # res3: Stage2 Blocks输出 (Downsample前) - stride=8  
        # res4: Stage3 Blocks输出 (Downsample前) - stride=16
        # res5: Stage4 最终输出 - stride=32
        self._out_feature_channels = {
            "res2": dim * 1,  # Stage 1 Blocks输出（Downsample前）
            "res3": dim * 2,  # Stage 2 Blocks输出（Downsample前）
            "res4": dim * 4,  # Stage 3 Blocks输出（Downsample前）
            "res5": dim * 8   # Stage 4 最终输出
        }
        self._out_features = ["res2", "res3", "res4", "res5"]

    def _process_feature(self, feat):
        """
        更安全的特征处理逻辑：优先匹配 Channel First
        """
        if feat.dim() == 4:
            B, D1, D2, D3 = feat.shape
            expected_channels = [self.dim * (2**i) for i in range(4)]
            
            # 优先检查 D1 (Channel First)
            if D1 in expected_channels:
                return feat, D1
            
            # 只有当 D1 不合法，且 D3 合法时，才认为是 Channel Last
            if D3 in expected_channels:
                feat = feat.permute(0, 3, 1, 2).contiguous()
                return feat, D3
        
        return feat, feat.shape[1]

    def forward(self, x):
        outputs = {}
        
        # 1. Stem (Patch Embedding) - (H/4, W/4, C)
        x = self.model.patch_embed(x)
        
        # 2. Stage 1 (ConvBlock) - res2 = Blocks输出（Downsample之前）
        level = self.model.levels[0]
        for blk in level.blocks:
            x = blk(x)
        feat, c = self._process_feature(x)
        outputs["res2"] = feat  # (H/4, W/4, C)
        if level.downsample is not None:
            x = level.downsample(x)  # -> (H/8, W/8, 2C)
        
        # 3. Stage 2 (ConvBlock) - res3 = Blocks输出（Downsample之前）
        level = self.model.levels[1]
        for blk in level.blocks:
            x = blk(x)
        feat, c = self._process_feature(x)
        outputs["res3"] = feat  # (H/8, W/8, 2C)
        if level.downsample is not None:
            x = level.downsample(x)  # -> (H/16, W/16, 4C)
        
        # 4. Stage 3 (Mamba+Attn) - res4 = Blocks输出（Downsample之前）
        level = self.model.levels[2]
        # 🔥 Stage 3是Mamba+Attention，需要手动处理window partition
        _, _, H, W = x.shape
        pad_r = (level.window_size - W % level.window_size) % level.window_size
        pad_b = (level.window_size - H % level.window_size) % level.window_size
        if pad_r > 0 or pad_b > 0:
            x = torch.nn.functional.pad(x, (0, pad_r, 0, pad_b))
            _, _, Hp, Wp = x.shape
        else:
            Hp, Wp = H, W
        
        x = window_partition(x, level.window_size)
        for blk in level.blocks:
            x = blk(x)
        x = window_reverse(x, level.window_size, Hp, Wp)
        if pad_r > 0 or pad_b > 0:
            x = x[:, :, :H, :W].contiguous()
        
        feat, c = self._process_feature(x)
        outputs["res4"] = feat  # (H/16, W/16, 4C)
        if level.downsample is not None:
            x = level.downsample(x)  # -> (H/32, W/32, 8C)
        
        # 5. Stage 4 (Mamba+Attn) - res5 = 最终输出
        x = self.model.levels[3](x)
        feat, c = self._process_feature(x)
        outputs["res5"] = feat  # (H/32, W/32, 8C)

        return outputs

    def output_shape(self):
        return {
            name: ShapeSpec(
                channels=self._out_feature_channels[name], stride=self._out_feature_strides[name]
            )
            for name in self._out_features
        }

# 注册函数
# ==============================================================================
# 注册 MambaVision Backbone 构建函数
# 参数必须与官方预训练权重完全匹配！
# 参考: mambavision_src/mamba_vision.py 中的 mamba_vision_T/S/B/L 函数
# ==============================================================================

@BACKBONE_REGISTRY.register()
def build_mambavision_tiny_backbone(cfg, input_shape):
    """MambaVision Tiny - ~26M 参数"""
    return D2MambaVision(
        cfg, input_shape,
        depths=[1, 3, 8, 4],
        num_heads=[2, 4, 8, 16],
        window_size=[8, 8, 14, 7],  # 🔥 修复: 官方配置
        dim=80,
        in_dim=32,  # 🔥 Tiny 用 32
        drop_path_rate=0.2
    )

@BACKBONE_REGISTRY.register()
def build_mambavision_small_backbone(cfg, input_shape):
    """MambaVision Small - ~50M 参数"""
    return D2MambaVision(
        cfg, input_shape,
        depths=[3, 3, 7, 5],
        num_heads=[2, 4, 8, 16],
        window_size=[8, 8, 14, 7],  # 🔥 修复: 官方配置
        dim=96,
        in_dim=64,  # 🔥 Small 用 64
        drop_path_rate=0.2
    )

@BACKBONE_REGISTRY.register()
def build_mambavision_base_backbone(cfg, input_shape):
    """MambaVision Base - ~93M 参数
    
    官方配置 (来自 mamba_vision_B):
    - depths: [3, 3, 10, 5]
    - num_heads: [2, 4, 8, 16]  
    - window_size: [8, 8, 14, 7]
    - dim: 128
    - in_dim: 64
    - drop_path_rate: 0.3
    - layer_scale: 1e-5
    """
    return D2MambaVision(
        cfg, input_shape,
        depths=[3, 3, 10, 5],  # 🔥 修复: 官方是 10 不是 12
        num_heads=[2, 4, 8, 16],
        window_size=[8, 8, 14, 7],  # 🔥 修复: 官方配置
        dim=128,
        in_dim=64,  # 🔥 修复: 官方是 64 不是 32
        drop_path_rate=0.3,  # 🔥 修复: 官方是 0.3
        layer_scale=1e-5  # 🔥 修复: Base 需要 layer_scale
    )

@BACKBONE_REGISTRY.register()
def build_mambavision_large_backbone(cfg, input_shape):
    """MambaVision Large - ~228M 参数"""
    return D2MambaVision(
        cfg, input_shape,
        depths=[3, 3, 10, 5],
        num_heads=[4, 8, 16, 32],
        window_size=[8, 8, 14, 7],  # 🔥 修复: 官方配置
        dim=196,
        in_dim=64,
        drop_path_rate=0.3,
        layer_scale=1e-5
    )