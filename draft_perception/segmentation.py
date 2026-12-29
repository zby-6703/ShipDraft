"""RF-DETR-Seg Nano mask head, adapted from Roboflow RF-DETR 1.14.2.

Copyright (c) 2025 Roboflow. All Rights Reserved. Apache-2.0.
One spatial refinement block per decoder layer, shared projections for every query.
"""
import torch
from torch import nn
from torch.nn import functional as F


class SpatialBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.dwconv = nn.Conv2d(256, 256, 3, padding=1, groups=256)
        self.norm = nn.LayerNorm(256, eps=1e-6)
        self.pwconv1 = nn.Linear(256, 256)

    def forward(self, features):
        x = self.dwconv(features).permute(0, 2, 3, 1)
        x = F.gelu(self.pwconv1(self.norm(x)))
        return features + x.permute(0, 3, 1, 2)


class QueryBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_in = nn.LayerNorm(256)
        self.layers = nn.Sequential(nn.Linear(256, 1024), nn.GELU(), nn.Linear(1024, 256))

    def forward(self, queries):
        return queries + self.layers(self.norm_in(queries))


class InstanceMaskHead(nn.Module):
    def __init__(self, depth):
        super().__init__()
        self.blocks = nn.ModuleList(SpatialBlock() for _ in range(depth))
        self.spatial_features_proj = nn.Conv2d(256, 256, 1)
        self.query_features_block = QueryBlock()
        self.query_features_proj = nn.Linear(256, 256)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, features, states, image_hw):
        # Patch stride 12 -> mask stride 4. Crop the partial patch padding
        # before refinement so mask cells stay aligned with the RGB canvas.
        pixels = F.interpolate(features, scale_factor=3, mode="bilinear", align_corners=False)
        h, w = image_hw
        pixels = pixels[..., :h // 4, :w // 4]
        masks = []
        for index, (block, queries) in enumerate(zip(self.blocks, states, strict=True)):
            pixels = block(pixels)
            if self.training or index == len(self.blocks) - 1:
                keys = self.spatial_features_proj(pixels).flatten(2)
                vectors = self.query_features_proj(self.query_features_block(queries))
                logits = torch.bmm(vectors, keys).unflatten(-1, pixels.shape[-2:])
                masks.append(logits + self.bias)
        return masks
