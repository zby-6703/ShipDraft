"""Hybrid encoder adapted from RT-DETRv4.

Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
See THIRD_PARTY.md and licenses/RT-DETRv4.txt.
"""
from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F


class ConvNormLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel, stride=1, groups=1, activate=False):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel, stride,
                              padding=(kernel - 1) // 2, groups=groups, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True) if activate else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class VGGBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = ConvNormLayer(channels, channels, 3)
        self.conv2 = ConvNormLayer(channels, channels, 1)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv1(x) + self.conv2(x))


class CSPLayer(nn.Module):
    def __init__(self, in_channels, channels=64):
        super().__init__()
        self.conv1 = ConvNormLayer(in_channels, channels, 1, activate=True)
        self.conv2 = ConvNormLayer(in_channels, channels, 1, activate=True)
        self.bottlenecks = nn.Sequential(VGGBlock(channels))

    def forward(self, x):
        skip = self.conv2(x)
        return self.bottlenecks(self.conv1(x)) + skip


class RepNCSPELAN4(nn.Module):
    def __init__(self):
        super().__init__()
        self.cv1 = ConvNormLayer(512, 512, 1, activate=True)
        self.cv2 = nn.Sequential(CSPLayer(256), ConvNormLayer(64, 64, 3, activate=True))
        self.cv3 = nn.Sequential(CSPLayer(64), ConvNormLayer(64, 64, 3, activate=True))
        self.cv4 = ConvNormLayer(640, 256, 1, activate=True)

    def forward(self, x):
        a, b = self.cv1(x).split((256, 256), dim=1)
        c = self.cv2(b)
        return self.cv4(torch.cat((a, b, c, self.cv3(c)), dim=1))


class SCDown(nn.Module):
    def __init__(self):
        super().__init__()
        self.cv1 = ConvNormLayer(256, 256, 1)
        self.cv2 = ConvNormLayer(256, 256, 3, stride=2, groups=256)

    def forward(self, x):
        return self.cv2(self.cv1(x))


class TransformerEncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(256, 8, batch_first=True)
        self.linear1 = nn.Linear(256, 1024)
        self.linear2 = nn.Linear(1024, 256)
        self.norm1 = nn.LayerNorm(256)
        self.norm2 = nn.LayerNorm(256)

    def forward(self, src, position):
        q = k = src + position
        attended, _ = self.self_attn(q, k, value=src)
        src = self.norm1(src + attended)
        return self.norm2(src + self.linear2(F.gelu(self.linear1(src))))


class TransformerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([TransformerEncoderLayer()])

    def forward(self, src, position):
        return self.layers[0](src, position)


def position_embedding(width, height, device=None):
    grid_w = torch.arange(width, dtype=torch.float32, device=device)
    grid_h = torch.arange(height, dtype=torch.float32, device=device)
    grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing="ij")
    omega = 1. / (10000. ** (torch.arange(64, dtype=torch.float32, device=device) / 64))
    out_w = grid_w.flatten()[..., None] @ omega[None]
    out_h = grid_h.flatten()[..., None] @ omega[None]
    return torch.cat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None]


class HybridEncoder(nn.Module):
    def __init__(self, image_hw):
        super().__init__()
        self.input_proj = nn.ModuleList(nn.Sequential(OrderedDict([
            ("conv", nn.Conv2d(channels, 256, 1, bias=False)), ("norm", nn.BatchNorm2d(256)),
        ])) for channels in (256, 512, 1024))
        self.encoder = nn.ModuleList([TransformerEncoder()])
        self.lateral_convs = nn.ModuleList(ConvNormLayer(256, 256, 1) for _ in range(2))
        self.fpn_blocks = nn.ModuleList(RepNCSPELAN4() for _ in range(2))
        self.downsample_convs = nn.ModuleList(nn.Sequential(SCDown()) for _ in range(2))
        self.pan_blocks = nn.ModuleList(RepNCSPELAN4() for _ in range(2))
        h, w = image_hw
        self.register_buffer("pos_embed2", position_embedding(w // 32, h // 32), persistent=False)

    def forward(self, features):
        projected = [layer(x) for layer, x in zip(self.input_proj, features)]
        coarse = projected[-1]
        h, w = coarse.shape[-2:]
        position = position_embedding(w, h, coarse.device) if self.training else self.pos_embed2
        memory = self.encoder[0](coarse.flatten(2).permute(0, 2, 1), position)
        inner = [memory.permute(0, 2, 1).reshape(-1, 256, h, w).contiguous()]
        for i in range(2):
            high = self.lateral_convs[i](inner[0])
            inner[0] = high
            upsampled = F.interpolate(high, scale_factor=2., mode="nearest")
            inner.insert(0, self.fpn_blocks[i](torch.cat((upsampled, projected[1 - i]), dim=1)))
        outputs = [inner[0]]
        for i in range(2):
            downsampled = self.downsample_convs[i](outputs[-1])
            outputs.append(self.pan_blocks[i](torch.cat((downsampled, inner[i + 1]), dim=1)))
        return outputs
