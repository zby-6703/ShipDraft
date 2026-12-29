"""RF-DETR-Seg Nano for draft-scale instances and the earlier two-task baselines."""
from pathlib import Path

import torch
from torch import nn

from .backbone import NanoBackbone
from .decoder import NanoDecoder
from .heads import QueryMaskHead, WaterHead
from .segmentation import InstanceMaskHead
from .weights import load_coco, task_state

CLASS_NAMES = tuple("0123468M")
IMAGE_HW = (512, 256)
INSTANCE_NAMES = CLASS_NAMES + ("water",)
WATER_ID = INSTANCE_NAMES.index("water")
INSTANCE_HW = IMAGE_HW
INSTANCE_DEPTH = 2
INSTANCE_QUERIES = 60


class _Nano(nn.Module):
    """Shared RGB preprocessing and strict checkpoint restoration."""

    def __init__(self, hw, queries):
        super().__init__()
        self.hw = tuple(hw)
        self.queries = queries
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    @staticmethod
    def from_checkpoint(path: str | Path):
        """Restore a trained model on CPU without loading the pretraining file."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint.get("model", checkpoint)
        if "detector.query_feat.weight" not in state:
            raise ValueError("Expected a trained draft perception checkpoint")
        instances = "segmentation_head.bias" in state
        classes = INSTANCE_NAMES if instances else CLASS_NAMES
        if tuple(checkpoint.get("classes", classes)) != classes:
            raise ValueError("Checkpoint character order does not match the draft-scale vocabulary")
        if instances:
            depth = len({key.split(".")[2] for key in state if key.startswith("detector.layers.")})
            hw = checkpoint.get("hw")
            if hw is None:
                # Original 384 x 192 state dicts have 32 x 16 patches plus CLS.
                tokens = state["backbone.encoder.embeddings.position_embeddings"].shape[1]
                hw = (384, 192) if tokens == 513 else INSTANCE_HW
            model = RFDETRSegNano(hw=hw, depth=depth)
        else:
            model = RFMultiTask(hw=checkpoint.get("hw", IMAGE_HW), queries=state["detector.query_feat.weight"].shape[0],
                                shared_decoder="detector.water_query.weight" in state)
        model.load_state_dict(state)
        return model

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Accept both native weights and the first benchmark's RFMultiTask layout."""
        return super().load_state_dict(task_state(state_dict), strict=strict, assign=assign)

    def _features(self, images):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected a batch of RGB images shaped [B, 3, H, W]")
        return self.backbone((images - self.mean) / self.std)


class RFDETRSegNano(_Nano):
    """Sixty interchangeable queries, each predicting a class, box and instance mask."""

    def __init__(self, weights: str | Path | None = None, *, hw=INSTANCE_HW, depth=INSTANCE_DEPTH):
        if depth not in (2, 4):
            raise ValueError("Seg Nano decoder depth must be 2 or 4")
        super().__init__(hw, INSTANCE_QUERIES)
        self.backbone = NanoBackbone(self.hw, segmentation=True)
        h, w = self.hw
        bottom, right = self.backbone.pad_hw
        # Decoder references use the padded patch grid. Only the right and
        # bottom edges are padded, so cxcywh needs scaling without translation.
        scale = torch.tensor([(w + right) / w, (h + bottom) / h] * 2) if bottom or right else None
        self.register_buffer("box_scale", scale, persistent=False)
        # Load the complete COCO model first so both depths start with identical
        # shared tensors, including the randomly initialized task classifiers.
        self.detector = NanoDecoder(len(INSTANCE_NAMES), self.queries, depth=4 if weights is not None else depth)
        self.segmentation_head = InstanceMaskHead(len(self.detector.layers))
        if weights is not None:
            load_coco(self, weights)
            del self.detector.layers[depth:]
            del self.segmentation_head.blocks[depth:]

    def forward(self, images):
        features = self._features(images)
        output, hidden = self.detector(features)
        if self.box_scale is not None:
            for layer in [output, *output["aux_outputs"]]:
                layer["pred_boxes"] = layer["pred_boxes"] * self.box_scale
        masks = self.segmentation_head(features, hidden, self.hw)
        output["pred_masks"] = masks[-1]
        if self.training:
            for layer, mask in zip(output["aux_outputs"][:-1], masks[:-1], strict=True):
                layer["pred_masks"] = mask
        return output


class RFMultiTask(_Nano):
    """Earlier Nano baselines with separate character and binary water supervision."""

    def __init__(self, num_classes=len(CLASS_NAMES), weights: str | Path | None = None,
                 hw=IMAGE_HW, queries=100, *, shared_decoder=True):
        super().__init__(hw, queries)
        self.shared_decoder = shared_decoder
        if num_classes < 1 or queries < 1:
            raise ValueError("Expected positive class and query counts")
        self.detector = NanoDecoder(num_classes, queries, depth=2, water_query=shared_decoder)
        self.backbone = NanoBackbone(self.hw)
        self.water = QueryMaskHead(256) if shared_decoder else WaterHead(256)
        if weights is not None:
            load_coco(self, weights)

    def forward(self, images):
        features = self._features(images)
        output, hidden = self.detector(features)
        if self.shared_decoder:
            output["mask_logits"] = self.water(features, hidden[-1, :, -1:], self.hw)
        else:
            output["mask_logits"] = self.water(features, self.hw)
        return output
