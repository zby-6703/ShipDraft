"""The paper's character-mask model and its matched direct-Query control."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .geometry import prediction_packet
from .physical import CompactPairs, DualHead
from .scale_reader import MetricReader, NumericCorrection, measurement_packet
from .visual import MaskVisual, WaterCharacterReader

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights"


class PointDraft(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = MaskVisual()
        self.adapter = NumericCorrection()
        self.neural = MetricReader()
        self.pair = CompactPairs()
        self.head = DualHead()

    def forward(self, images, geometries, *, return_training=False):
        regions = images.new_tensor([g["valid_region_xyxy"] for g in geometries])
        raw, features = self.visual(images, regions)
        packet = prediction_packet(raw, features, geometries)
        scales = self.adapter(**packet["input"], visual_features=features, aspect=packet["aspect"])
        neural = self.neural(**measurement_packet(scales, packet))
        pairs = self.pair(packet)
        readings = self.head(pairs, neural)
        if return_training:
            return readings, dict(raw=raw, packet=packet, pairs=pairs, scales=scales)
        return readings


class DirectDraft(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = MaskVisual()
        self.water_projection = nn.Linear(64, 256)
        self.neural = WaterCharacterReader()

    def forward(self, images, geometries, *, return_training=False):
        regions = images.new_tensor([g["valid_region_xyxy"] for g in geometries])
        features_in = []
        with self.visual.mask_head.classifier.register_forward_pre_hook(lambda _, values: features_in.append(values[0])):
            raw, characters = self.visual(images, regions)
        water_map, = features_in
        grid = raw["water_points"][:, None] * 2 - 1
        samples = F.grid_sample(water_map, grid, mode="bilinear", padding_mode="border", align_corners=False)
        water = self.water_projection(samples.squeeze(2).transpose(1, 2))
        out = {"draft_m": self.neural(torch.cat((characters, water), dim=1))}
        if return_training:
            return out, dict(raw=raw, character_features=characters, water_features=water)
        return out


def load_model(variant="v5", checkpoint=None, device="cpu"):
    if variant == "v5":
        model = PointDraft()
    elif variant == "direct":
        model = DirectDraft()
    else:
        raise ValueError(f"Unknown model: {variant}")
    path = Path(checkpoint) if checkpoint is not None else WEIGHTS / f"{variant}_best.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device).eval(), saved["epoch"]
