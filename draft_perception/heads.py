"""Water segmentation from a decoded query or the original dense baseline."""
import torch
from torch import nn
from torch.nn import functional as F


def _pixel_layers(channels, out_channels):
    """Project P4 to a stride-4 grid while preserving sub-patch detail."""
    return nn.Sequential(
        nn.Conv2d(channels, 64, 1, bias=False),
        nn.BatchNorm2d(64),
        nn.SiLU(),
        nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False),
        nn.BatchNorm2d(64),
        nn.SiLU(),
        nn.Conv2d(64, 16 * out_channels, 1),
        nn.PixelShuffle(4),
    )


class QueryMaskHead(nn.Module):
    """The decoded water query supplies the coefficients of a per-image pixel classifier."""

    def __init__(self, channels, mask_dim=16):
        super().__init__()
        self.pixels = _pixel_layers(channels, mask_dim)
        self.mask_embed = nn.Linear(channels, mask_dim, bias=False)

    def forward(self, features, water_query, size):
        pixels = self.pixels(features)
        logits = torch.bmm(self.mask_embed(water_query), pixels.flatten(2))
        logits = logits.unflatten(-1, pixels.shape[-2:])
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)[:, 0]


class WaterHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = _pixel_layers(channels, 1)

    def forward(self, features, size):
        logits = self.layers(features)
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)[:, 0]
