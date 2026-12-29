"""Import only the Nano tensors used by the two waterline tasks."""
import argparse

import torch
from torch.nn import functional as F


def _backbone_key(key: str) -> str:
    """Translate one original Nano key relative to 'backbone.0.'."""
    if key.startswith("encoder.encoder."):
        key = key.removeprefix("encoder.")
        return (key.replace("embeddings.patch_embeddings.projection.", "embeddings.patch.")
                .replace("encoder.encoder.layer.", "encoder.blocks.")
                .replace("attention.attention.", "attention.")
                .replace("attention.output.dense.", "attention.proj.")
                .replace("layer_scale1.lambda1", "scale1.weight")
                .replace("layer_scale2.lambda1", "scale2.weight")
                .replace("mlp.fc1.", "mlp.0.").replace("mlp.fc2.", "mlp.2.")
                .replace("encoder.layernorm.", "encoder.norm."))
    if key.startswith("projector.stages.0."):
        return (key.replace("stages.0.1.", "norm.")
                .replace("stages.0.0.cv1.", "reduce.")
                .replace("stages.0.0.cv2.", "fuse.")
                .replace("stages.0.0.m.", "blocks.")
                .replace(".cv1.", ".0.").replace(".cv2.", ".1.").replace(".bn.", ".norm."))
    raise KeyError(key)


def _detector_key(key: str) -> str:
    """Map an RF-DETR detector key to the decoder or the first proposal group."""
    for prefix, target in (
        ("transformer.decoder.", ""),
        ("transformer.enc_output.0.", "enc_output."),
        ("transformer.enc_output_norm.0.", "enc_norm."),
        ("transformer.enc_out_bbox_embed.0.", "enc_bbox."),
        ("transformer.enc_out_class_embed.0.", "enc_class."),
    ):
        if key.startswith(prefix):
            return target + key[len(prefix):]
    return key


def _nano_key(key):
    if key.startswith("segmentation_head."):
        return key
    if key.startswith("backbone.0."):
        return "backbone." + _backbone_key(key.removeprefix("backbone.0."))
    return "detector." + _detector_key(key)


def task_state(state):
    """Translate the previous benchmark layout. Preserve strict loading for native weights."""
    if "detector.backbone.0.encoder.encoder.embeddings.cls_token" not in state:
        return state
    converted = {}
    for key, tensor in state.items():
        if key == "detector._kp_active_mask" and not tensor.numel():
            continue  # Empty buffer of the unused keypoint task.
        if key.startswith("detector."):
            key = _nano_key(key.removeprefix("detector."))
        converted[key] = tensor
    return converted


def _position_grid(positions, size):
    """Resize the square COCO patch grid, leaving its CLS token untouched."""
    side = int((positions.shape[1] - 1) ** .5)
    patches = positions[:, 1:].reshape(1, side, side, 384).permute(0, 3, 1, 2)
    patches = F.interpolate(patches.float(), size=size, mode="bicubic", align_corners=False, antialias=True)
    return torch.cat((positions[:, :1], patches.to(positions).flatten(2).transpose(1, 2)), dim=1)


def load_coco(model, path):
    """Initialize the backbone and box detector from the official Nano COCO checkpoint."""
    with torch.serialization.safe_globals([argparse.Namespace]):
        source = torch.load(path, map_location="cpu", weights_only=True)["model"]
    if "backbone.0.encoder.encoder.embeddings.position_embeddings" not in source:
        raise ValueError("Expected Nano COCO weights. Use from_checkpoint for trained weights.")
    if ("segmentation_head.bias" in source) != hasattr(model, "segmentation_head"):
        raise ValueError("Check the COCO variant: Seg Nano and detection Nano have different backbones.")
    state = {}
    for key, tensor in source.items():
        if key.startswith(("class_embed.", "transformer.enc_out_class_embed.")):
            continue  # New character classes replace the COCO vocabulary.
        if key.startswith("transformer.enc_") and key.split(".")[2] != "0":
            continue  # Only the first proposal group is used.
        if key.endswith(".position_embeddings"):
            tensor = _position_grid(tensor, model.backbone.encoder.grid)
        if key in ("refpoint_embed.weight", "query_feat.weight"):
            tensor = tensor[:model.queries]
        state[_nano_key(key)] = tensor
    fresh = ("water.", "detector.water_query.", "detector.class_embed.", "detector.enc_class.")
    state.update({k: v for k, v in model.state_dict().items() if k in ("mean", "std") or k.startswith(fresh)})
    model.load_state_dict(state)
