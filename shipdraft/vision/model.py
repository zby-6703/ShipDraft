"""Two-layer RF-DETR-Seg Nano for vessel draft marks and water."""
from pathlib import Path

import torch
from torch import nn

from .backbone import NanoBackbone
from .decoder import NanoDecoder
from .segmentation import InstanceMaskHead
from .weights import load_coco

CLASS_NAMES = tuple("0123468M")
INSTANCE_NAMES = CLASS_NAMES + ("water",)
WATER_ID = INSTANCE_NAMES.index("water")
IMAGE_HW = (512, 256)
INSTANCE_DEPTH = 2
INSTANCE_QUERIES = 60


class RFDETRSegNano(nn.Module):
    """Every query predicts a class, a box and an instance mask."""

    def __init__(self, weights: str | Path | None = None):
        super().__init__()
        self.hw = IMAGE_HW
        self.queries = INSTANCE_QUERIES
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])
        self.backbone = NanoBackbone(self.hw)
        h, w = self.hw
        bottom, right = self.backbone.pad_hw
        # Decoder references use the padded grid. Padding is on the bottom and right.
        scale = torch.tensor([(w + right) / w, (h + bottom) / h] * 2)
        self.register_buffer("box_scale", scale, persistent=False)
        # Import the complete COCO initializer before truncation to reproduce
        # the seeded initialization of the draft classifiers in the original run.
        depth = 4 if weights is not None else INSTANCE_DEPTH
        self.detector = NanoDecoder(len(INSTANCE_NAMES), self.queries, depth=depth)
        self.segmentation_head = InstanceMaskHead(depth)
        if weights is not None:
            load_coco(self, weights)
            del self.detector.layers[INSTANCE_DEPTH:]
            del self.segmentation_head.blocks[INSTANCE_DEPTH:]

    @classmethod
    def from_checkpoint(cls, path: str | Path):
        """Load a trained ShipDraft model without using the COCO initializer."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint.get("model", checkpoint)
        if tuple(checkpoint.get("classes", INSTANCE_NAMES)) != INSTANCE_NAMES:
            raise ValueError("Unexpected ShipDraft class order")
        layers = {key.split(".")[2] for key in state if key.startswith("detector.layers.")}
        if (tuple(checkpoint.get("hw", IMAGE_HW)) != IMAGE_HW or len(layers) != INSTANCE_DEPTH
                or "segmentation_head.bias" not in state):
            raise ValueError("Expected a two-layer 512x256 ShipDraft instance checkpoint")
        model = cls()
        model.load_state_dict(state)
        return model

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected RGB images shaped [B, 3, H, W]")
        features = self.backbone((images - self.mean) / self.std)
        output, hidden = self.detector(features)
        for layer in [output, *output["aux_outputs"]]:
            layer["pred_boxes"] = layer["pred_boxes"] * self.box_scale
        masks = self.segmentation_head(features, hidden, self.hw)
        output["pred_masks"] = masks[-1]
        if self.training:
            for layer, mask in zip(output["aux_outputs"][:-1], masks[:-1], strict=True):
                layer["pred_masks"] = mask
        return output
