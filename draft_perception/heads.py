"""Pixel-shuffle head for water segmentation on shared features."""
from torch import nn
from torch.nn import functional as F


class WaterHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, 64, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Conv2d(64, 16, 1),
            nn.PixelShuffle(4),
        )

    def forward(self, features, size):
        logits = self.layers(features)
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)[:, 0]
