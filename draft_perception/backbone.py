"""DINOv2-S and single-scale projector for RF-DETR Nano and Seg Nano.

Adapted from Roboflow RF-DETR 1.14.2 (rfdetr/models/backbone), Apache-2.0.
Copyright (c) 2025 Roboflow. All Rights Reserved.
DINOv2 adaptations copyright 2024 Meta Inc. and the HuggingFace Inc. team.
Projector based on LW-DETR, copyright (c) 2024 Baidu, and ViTDet,
copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
"""
import torch
from torch import nn
from torch.nn import functional as F


class WindowEmbeddings(nn.Module):
    """Seg Nano attends to the full grid. Detection Nano partitions it into four windows."""

    def __init__(self, grid, patch_size, windowed):
        super().__init__()
        h, w = grid
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 384))
        # Kept for compatibility with existing model and optimizer checkpoints.
        self.mask_token = nn.Parameter(torch.zeros(1, 384))
        self.position_embeddings = nn.Parameter(torch.empty(1, h * w + 1, 384))
        nn.init.trunc_normal_(self.position_embeddings, std=.02)
        self.patch = nn.Conv2d(3, 384, kernel_size=patch_size, stride=patch_size)
        self.windowed = windowed

    def forward(self, images):
        patches = self.patch(images.to(self.patch.weight.dtype))
        b, c, h, w = patches.shape
        tokens = torch.cat((self.cls_token.expand(b, -1, -1), patches.flatten(2).transpose(1, 2)), 1)
        tokens = tokens + self.position_embeddings
        if not self.windowed:
            return tokens
        windows = tokens[:, 1:].reshape(b * 2, h // 2, 2, w // 2, c).transpose(1, 2)
        return torch.cat((tokens[:, :1].repeat(4, 1, 1), windows.reshape(b * 4, -1, c)), 1)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(384, 384)
        self.key = nn.Linear(384, 384)
        self.value = nn.Linear(384, 384)
        self.proj = nn.Linear(384, 384)

    def forward(self, tokens):
        q, k, v = (op(tokens).unflatten(-1, (6, 64)).transpose(1, 2)
                   for op in (self.query, self.key, self.value))
        attended = F.scaled_dot_product_attention(q, k, v)
        return self.proj(attended.transpose(1, 2).contiguous().flatten(2))


class LayerScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(384))

    def forward(self, x):
        return x * self.weight


class Block(nn.Module):
    def __init__(self, global_attention):
        super().__init__()
        self.global_attention = global_attention
        self.norm1 = nn.LayerNorm(384, eps=1e-6)
        self.attention = Attention()
        self.scale1 = LayerScale()
        self.norm2 = nn.LayerNorm(384, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(384, 1536), nn.GELU(), nn.Linear(1536, 384))
        self.scale2 = LayerScale()

    def forward(self, windows):
        tokens = windows
        if self.global_attention:
            # All four CLS tokens participate in the global attention.
            tokens = windows.reshape(windows.shape[0] // 4, -1, 384)
        attended = self.attention(self.norm1(tokens)).reshape_as(windows)
        x = self.scale1(attended) + windows
        return self.scale2(self.mlp(self.norm2(x))) + x


class WindowEncoder(nn.Module):
    def __init__(self, grid, patch_size, windowed):
        super().__init__()
        self.grid = grid
        self.embeddings = WindowEmbeddings(grid, patch_size, windowed)
        # Only the four-window variant needs to merge windows for global attention.
        self.blocks = nn.ModuleList(Block(windowed and i in (4, 7, 10)) for i in range(1, 13))
        self.norm = nn.LayerNorm(384, eps=1e-6)

    def forward(self, images):
        b = images.shape[0]
        h, w = self.grid
        windows = self.embeddings(images)
        stages = []
        for stage, block in enumerate(self.blocks, 1):
            windows = block(windows)
            if stage % 3 == 0:
                stages.append(windows)
        # Normalize after the last block to preserve the original gradient accumulation order.
        features = []
        for stage_tokens in stages:
            patches = self.norm(stage_tokens)[:, 1:]
            grid = patches
            if self.embeddings.windowed:
                grid = patches.reshape(b * 2, 2, h // 2, w // 2, 384).transpose(1, 2)
            features.append(grid.reshape(b, h, w, 384).permute(0, 3, 1, 2).contiguous())
        return torch.cat(features, dim=1)


class ChannelNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvNorm(nn.Module):
    def __init__(self, inputs, outputs, kernel):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False)
        self.norm = ChannelNorm(outputs, eps=1e-6)

    def forward(self, x):
        return F.silu(self.norm(self.conv(x.contiguous())), inplace=True)


class P4Projector(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce = ConvNorm(4 * 384, 256, 1)
        self.fuse = ConvNorm(5 * 128, 256, 1)
        self.blocks = nn.ModuleList(nn.Sequential(ConvNorm(128, 128, 3), ConvNorm(128, 128, 3))
                                    for _ in range(3))
        self.norm = ChannelNorm(256, eps=1e-6)

    def forward(self, x):
        branches = list(self.reduce(x).split(128, dim=1))
        for block in self.blocks:
            branches.append(block(branches[-1]))
        return self.norm(self.fuse(torch.cat(branches, dim=1)))


class NanoBackbone(nn.Module):
    """Project RGB tensors to a 256-channel map at the backbone patch stride."""

    def __init__(self, hw=(512, 256), *, segmentation=False):
        super().__init__()
        self.hw = tuple(hw)
        patch = 12 if segmentation else 16
        # Seg Nano can pad partial patches as long as the stride-4 mask grid is exact.
        divisor = 4 if segmentation else 2 * patch
        if len(self.hw) != 2 or any(n <= 0 or n % divisor for n in self.hw):
            raise ValueError(f"Nano expects positive image dimensions divisible by {divisor}")
        self.pad_hw = tuple(-n % patch for n in self.hw)
        grid = tuple((n + pad) // patch for n, pad in zip(self.hw, self.pad_hw))
        self.encoder = WindowEncoder(grid, patch, windowed=not segmentation)
        self.projector = P4Projector()

    def forward(self, images):
        if images.shape[-2:] != self.hw:
            raise ValueError(f"Expected {self.hw}, got {tuple(images.shape[-2:])}")
        bottom, right = self.pad_hw
        if bottom or right:
            images = F.pad(images, (0, right, 0, bottom))
        return self.projector(self.encoder(images))
