"""HGNetv2-B0 adapted from RT-DETRv4.

Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
See THIRD_PARTY.md and licenses/RT-DETRv4.txt.
"""
import torch
from torch import nn
from torch.nn import functional as F


class LearnableAffineBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return self.scale * x + self.bias


class ConvBNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel, stride=1, groups=1, activate=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel, stride,
                              padding=(kernel - 1) // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU() if activate else nn.Identity()
        self.lab = LearnableAffineBlock() if activate else nn.Identity()

    def forward(self, x):
        return self.lab(self.act(self.bn(self.conv(x))))


class LightConvBNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel):
        super().__init__()
        self.conv1 = ConvBNAct(in_channels, out_channels, 1, activate=False)
        self.conv2 = ConvBNAct(out_channels, out_channels, kernel, groups=out_channels)

    def forward(self, x):
        return self.conv2(self.conv1(x))


class StemBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem1 = ConvBNAct(3, 16, 3, stride=2)
        self.stem2a = ConvBNAct(16, 8, 2)
        self.stem2b = ConvBNAct(8, 16, 2)
        self.stem3 = ConvBNAct(32, 16, 3, stride=2)
        self.stem4 = ConvBNAct(16, 16, 1)
        self.pool = nn.MaxPool2d(2, stride=1, ceil_mode=True)

    def forward(self, x):
        x = F.pad(self.stem1(x), (0, 1, 0, 1))
        branch = self.stem2b(F.pad(self.stem2a(x), (0, 1, 0, 1)))
        return self.stem4(self.stem3(torch.cat([self.pool(x), branch], dim=1)))


class HGBlock(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, kernel, light, residual):
        super().__init__()
        self.residual = residual
        conv = LightConvBNAct if light else ConvBNAct
        self.layers = nn.ModuleList(conv(channels, mid_channels, kernel)
                                    for channels in (in_channels, mid_channels, mid_channels))
        self.aggregation = nn.Sequential(
            ConvBNAct(in_channels + 3 * mid_channels, out_channels // 2, 1),
            ConvBNAct(out_channels // 2, out_channels, 1),
        )

    def forward(self, x):
        outputs = [x]
        for layer in self.layers:
            outputs.append(layer(outputs[-1]))
        result = self.aggregation(torch.cat(outputs, dim=1))
        return result + x if self.residual else result


class HGStage(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, blocks, downsample, light, kernel):
        super().__init__()
        self.downsample = (ConvBNAct(in_channels, in_channels, 3, stride=2,
                                     groups=in_channels, activate=False)
                           if downsample else nn.Identity())
        self.blocks = nn.Sequential(*(
            HGBlock(in_channels if i == 0 else out_channels, mid_channels, out_channels,
                    kernel, light, residual=i > 0)
            for i in range(blocks)
        ))

    def forward(self, x):
        return self.blocks(self.downsample(x))


class HGNetv2(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = StemBlock()
        self.stages = nn.ModuleList((
            HGStage(16, 16, 64, 1, False, False, 3),
            HGStage(64, 32, 256, 1, True, False, 3),
            HGStage(256, 64, 512, 2, True, True, 5),
            HGStage(512, 128, 1024, 1, True, True, 5),
        ))

    def forward(self, x):
        outputs = []
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
            outputs.append(x)
        return outputs
