"""MTL-VDR 的 Darknet 骨干和模型配置。

通过 python archive/Comparison_Experiment_01/predict.py 加载原权重。
原实现取自 ShipDraft-Paper 68d7f6f。
"""
import torch
from torch import nn

from .._literature.model import CSP, Conv, LiteratureModel


class Focus(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = Conv(12, channels, 3)

    def forward(self, x):
        return self.conv(torch.cat((x[..., ::2, ::2], x[..., 1::2, ::2],
                                    x[..., ::2, 1::2], x[..., 1::2, 1::2]), dim=1))


class PyramidPooling(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = channels // 2
        self.conv1, self.conv2 = Conv(channels, hidden), Conv(4*hidden, channels)
        self.m = nn.ModuleList(nn.MaxPool2d(k, 1, k//2) for k in (5, 9, 13))

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(torch.cat([x, *(pool(x) for pool in self.m)], dim=1))


class Darknet(nn.Module):
    channels = (32, 64, 128, 256, 512)

    def __init__(self):
        super().__init__()
        self.stem = Focus(32)
        self.dark2 = nn.Sequential(Conv(32, 64, 3, 2), CSP(64, 64, shortcut=True))
        self.dark3 = nn.Sequential(Conv(64, 128, 3, 2), CSP(128, 128, 3, True))
        self.dark4 = nn.Sequential(Conv(128, 256, 3, 2), CSP(256, 256, 3, True))
        self.dark5 = nn.Sequential(Conv(256, 512, 3, 2), PyramidPooling(512), CSP(512, 512))

    def forward(self, x):
        p1 = self.stem(x)
        p2 = self.dark2(p1)
        p3 = self.dark3(p2)
        p4 = self.dark4(p3)
        return p1, p2, p3, p4, self.dark5(p4)


class MTLVDR(LiteratureModel):
    def __init__(self):
        super().__init__("qu", Darknet())
