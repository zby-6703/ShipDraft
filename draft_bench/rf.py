"""RF-DETR Nano with one query group and a dense semantic water branch."""
import argparse
from pathlib import Path

import torch
from torch import nn

from .heads import WaterHead


class RFMultiTask(nn.Module):
    def __init__(self, num_classes: int, weights: Path, hw=(512, 256), queries=100):
        super().__init__()
        from rfdetr.config import RFDETRNanoConfig
        from rfdetr.models.lwdetr import build_model_from_config
        from rfdetr.models.weights import interpolate_position_embeddings

        self.hw = tuple(hw)
        # The builder adds one output channel to the largest contiguous ID.
        cfg = RFDETRNanoConfig(num_classes=num_classes - 1, device="cpu", resolution=self.hw,
                               group_detr=1, num_queries=queries, num_select=queries)
        self.detector = build_model_from_config(cfg)
        with torch.serialization.safe_globals([argparse.Namespace]):
            state = torch.load(weights, map_location="cpu", weights_only=True)["model"]
        interpolate_position_embeddings(state, cfg.positional_encoding_size, source_pe_size=24)
        for key in ("refpoint_embed.weight", "query_feat.weight"):
            state[key] = state[key][:queries]
        # Require a full match for every retained COCO layer, except the new
        # character classifiers and the empty keypoint buffer in this release.
        retained = self.detector.state_dict()
        for key in retained:
            if not key.startswith(("class_embed.", "transformer.enc_out_class_embed.", "_kp_active_mask")):
                retained[key] = state[key]
        self.detector.load_state_dict(retained)
        self.water = WaterHead(cfg.hidden_dim)
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    @property
    def backbone(self):
        return self.detector.backbone[0].encoder

    def forward(self, images):
        if images.shape[-2:] != self.hw:
            raise ValueError(f"Expected {self.hw}, got {tuple(images.shape[-2:])}")
        # Tap the single projected P4 map without duplicating the ViT forward
        # or keeping activations alive between batches.
        features = []
        with self.detector.backbone.register_forward_hook(
                lambda module, args, result: features.append(result[0][0].tensors)):
            output = self.detector((images - self.mean) / self.std)
        output["mask_logits"] = self.water(features[0], self.hw)
        output["aux_outputs"].append(output.pop("enc_outputs"))
        return output
