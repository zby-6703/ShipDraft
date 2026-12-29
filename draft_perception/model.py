"""RF-DETR Nano with shared draft-character detection and dense water segmentation."""
from pathlib import Path

import torch
from torch import nn

from .backbone import NanoBackbone
from .decoder import CharacterDetector
from .heads import WaterHead
from .weights import load_coco, task_state

CLASS_NAMES = tuple("0123468M")
IMAGE_HW = (512, 256)


class RFMultiTask(nn.Module):
    """Map RGB crops in [0, 1] to character logits, normalized cxcywh boxes and water logits.

    Use weights for COCO initialization only. Trained dual-task files load directly
    with from_checkpoint, including the first comparison's best.pt and last.pt.
    """

    def __init__(self, num_classes=len(CLASS_NAMES), weights: str | Path | None = None,
                 hw=IMAGE_HW, queries=100):
        super().__init__()
        self.hw = tuple(hw)
        self.queries = queries
        if num_classes < 1 or queries < 1:
            raise ValueError("Expected positive class and query counts")
        self.detector = CharacterDetector(num_classes, queries)
        self.backbone = NanoBackbone(self.hw)
        self.water = WaterHead(256)
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])
        if weights is not None:
            load_coco(self, weights)

    @classmethod
    def from_checkpoint(cls, path: str | Path):
        """Restore a trained model on CPU without loading the pretraining file."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint.get("model", checkpoint)
        if "detector.query_feat.weight" not in state or not any(k.startswith("water.") for k in state):
            raise ValueError("Expected a trained RFMultiTask checkpoint with both task heads")
        if tuple(checkpoint.get("classes", CLASS_NAMES)) != CLASS_NAMES:
            raise ValueError("Checkpoint character order does not match the draft-scale vocabulary")
        model = cls(hw=checkpoint.get("hw", IMAGE_HW), queries=state["detector.query_feat.weight"].shape[0])
        model.load_state_dict(state)
        return model

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Accept both native weights and the first benchmark's RFMultiTask layout."""
        return super().load_state_dict(task_state(state_dict), strict=strict, assign=assign)

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected a batch of RGB images shaped [B, 3, H, W]")
        features = self.backbone((images - self.mean) / self.std)
        output = self.detector(features)
        output["mask_logits"] = self.water(features, self.hw)
        return output
