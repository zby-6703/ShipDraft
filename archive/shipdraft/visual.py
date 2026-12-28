"""Shared point-box character decoder and dense water head for PointDraft v5.

The gated layer and sampling are adapted from RT-DETRv4.
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
See THIRD_PARTY.md and licenses/RT-DETRv4.txt.
"""
from collections import OrderedDict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .backbone import HGNetv2
from .encoder import HybridEncoder

IMAGE_HW = (640, 320)
CHAR_QUERIES = 90
WATER_QUERIES = 10

class MLP(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = F.silu(layer(x))
        return self.layers[-1](x)


def refine(head, features, reference):
    return (head(features) + torch.logit(reference.clamp(1e-5, 1 - 1e-5))).sigmoid()


class BoxCrossAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_points_list = (3, 6, 3)
        self.register_buffer("num_points_scale", torch.tensor([1 / 3] * 3 + [1 / 6] * 6 + [1 / 3] * 3))
        self.sampling_offsets = nn.Linear(256, 8 * 12 * 2)
        self.attention_weights = nn.Linear(256, 8 * 12)

    def forward(self, query, boxes, value, shapes):
        batch, count = query.shape[:2]
        offsets = self.sampling_offsets(query).reshape(batch, count, 8, 12, 2)
        weights = self.attention_weights(query).reshape(batch, count, 8, 12).softmax(-1)
        boxes = boxes[:, :, None, None]
        locations = boxes[..., :2] + offsets * self.num_points_scale.to(query)[None, None, None, :, None] * boxes[..., 2:] * .5
        grids = (2 * locations - 1).permute(0, 2, 1, 3, 4).flatten(0, 1)
        sampled = [
            F.grid_sample(level.reshape(batch * 8, 32, h, w), grid, align_corners=False)
            for level, (h, w), grid in zip(value, shapes, grids.split(self.num_points_list, dim=-2))
        ]
        weights = weights.permute(0, 2, 1, 3).reshape(batch * 8, 1, count, 12)
        return (torch.cat(sampled, dim=-1) * weights).sum(-1).reshape(batch, 256, count).permute(0, 2, 1)


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(512, 512)
        self.norm = nn.LayerNorm(256)

    def forward(self, target, cross):
        a, b = self.gate(torch.cat([target, cross], dim=-1)).sigmoid().chunk(2, dim=-1)
        return self.norm(a * target + b * cross)


class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(256, 8, batch_first=True)
        self.norm1 = nn.LayerNorm(256)
        self.cross_attn = BoxCrossAttention()
        self.gateway = Gate()
        self.linear1 = nn.Linear(256, 1024)
        self.linear2 = nn.Linear(1024, 256)
        self.norm3 = nn.LayerNorm(256)

    def forward(self, target, position, boxes, value, shapes):
        q = k = target + position
        attended, _ = self.self_attn(q, k, value=target)
        target = self.norm1(target + attended)
        target = self.gateway(target, self.cross_attn(target + position, boxes, value, shapes))
        target = target + self.linear2(F.silu(self.linear1(target), inplace=True))
        return self.norm3(target.clamp(min=-65504, max=65504))


class UnifiedPointHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.coordinates = MLP([256, 256, 256, 2])
        self.classifier = nn.Linear(256, 9)

    def forward(self, features, references):
        points = refine(self.coordinates, features, references)
        logits = self.classifier(features)
        return dict(point_logits=logits, all_points=points,
                    char_logits=logits[:, :CHAR_QUERIES, :8], water_logits=logits[:, CHAR_QUERIES:, 8:],
                    char_points=points[:, :CHAR_QUERIES], water_points=points[:, CHAR_QUERIES:])


class WaterPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.seed = nn.Parameter(torch.zeros(1, 1, 128))
        self.norm = nn.LayerNorm(128)
        self.attention = nn.MultiheadAttention(128, 4, batch_first=True)

    def forward(self, water, padding=None):
        norm = self.norm(water)
        pooled, _ = self.attention(self.seed.expand(len(water), -1, -1), norm, norm,
                                   key_padding_mask=padding, need_weights=False)
        return pooled


class WaterCharacterReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128))
        self.water_pool = WaterPool()
        layer = nn.TransformerDecoderLayer(128, 4, dim_feedforward=512, dropout=0,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, 2, norm=nn.LayerNorm(128))
        self.regression = MLP([128, 128, 1])

    def forward(self, features):
        projected = self.projection(features)
        water = self.decoder(tgt=projected[:, CHAR_QUERIES:], memory=projected[:, :CHAR_QUERIES])
        return self.regression(self.water_pool(water)[:, 0]).squeeze(-1)


def _conv_bn_silu(in_channels: int, out_channels: int, kernel: int = 1,
                  groups: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2,
                  groups=groups, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )


class WaterDecoder(nn.Module):
    """64-channel depthwise decoder of P3, optionally fused with backbone P2."""

    def __init__(self, stride: int, width: int = 64):
        super().__init__()
        if stride not in (4, 8):
            raise ValueError("WaterDecoder stride must be 4 or 8")
        self.stride = stride
        self.p3_proj = _conv_bn_silu(256, width)
        self.p2_proj = _conv_bn_silu(64, width) if stride == 4 else None
        self.refine = nn.Sequential(
            _conv_bn_silu(width, width, kernel=3, groups=width),
            _conv_bn_silu(width, width),
        )
        self.classifier = nn.Conv2d(width, 1, kernel_size=1)

    def forward(self, p2: Tensor | None, p3: Tensor,
                output_size: tuple[int, int]) -> Tensor:
        feature = self.p3_proj(p3)
        if self.p2_proj is not None:
            if p2 is None:
                raise ValueError("stride-4 water decoder requires backbone P2")
            feature = F.interpolate(feature, size=p2.shape[-2:], mode="bilinear",
                                    align_corners=False) + self.p2_proj(p2)
        logits = self.classifier(self.refine(feature))
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


class MaskVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = HGNetv2()
        self.encoder = HybridEncoder(IMAGE_HW)
        self.decoder_layers = nn.ModuleList(DecoderLayer() for _ in range(3))
        self.enc_output = nn.Sequential(OrderedDict([("proj", nn.Linear(256, 256)), ("norm", nn.LayerNorm(256))]))
        self.enc_char_score = nn.Linear(256, 8)
        self.enc_point_head = MLP([256, 256, 256, 2])
        self.query_position = MLP([6, 512, 256])
        self.task_type = nn.Embedding(2, 256)
        self.point_head = UnifiedPointHead()
        self.enc_box_head = MLP([256, 256, 256, 4])
        self.box_head = MLP([256, 256, 256, 4])
        self.mask_head = WaterDecoder(4)

    def forward(self, images, regions):
        # This is v1's character path with the water query group replaced by
        # a dense decoder. P2 bypasses the encoder and feeds only the mask head.
        p2, *backbone = self.backbone(images)
        encoded = self.encoder(backbone)
        shapes = [list(feature.shape[-2:]) for feature in encoded]
        memory = torch.cat([feature.flatten(2).transpose(1, 2) for feature in encoded], dim=1)
        anchors, scales = [], []
        for level, (height, width) in enumerate(shapes):
            y, x = torch.meshgrid(torch.arange(height, device=images.device),
                                  torch.arange(width, device=images.device), indexing="ij")
            anchors.append(torch.stack(((x+.5)/width, (y+.5)/height), -1).reshape(-1, 2))
            scales.append(memory.new_full((height*width, 2), .05 * 2**level))
        anchors = torch.cat(anchors).to(memory)[None].expand(len(images), -1, -1)
        box_anchors = torch.cat((anchors, torch.cat(scales)[None].expand(len(images), -1, -1)), -1)
        regions = regions.to(memory)
        valid = ((anchors >= regions[:, None, :2]) & (anchors <= regions[:, None, 2:])).all(-1)
        if (valid.sum(-1) < CHAR_QUERIES).any():
            raise ValueError("Fewer valid positions than character query capacity")
        transformed = self.enc_output(memory * valid[..., None])
        points = (self.enc_point_head(transformed) + torch.logit(anchors.clamp(1e-5, 1-1e-5))).sigmoid()
        boxes = refine(self.enc_box_head, transformed, box_anchors)
        scores = self.enc_char_score(transformed)
        indices = scores.max(-1).values.masked_fill(~valid, -torch.inf).topk(90, dim=1).indices
        features = transformed.gather(1, indices[..., None].expand(-1, -1, 256)) + self.task_type.weight[0]
        refs = torch.cat((points, boxes), -1).gather(1, indices[..., None].expand(-1, -1, 6)).detach()
        sizes = [height*width for height, width in shapes]
        value = (memory * valid[..., None]).reshape(len(images), -1, 8, 32).permute(0, 2, 3, 1).split(sizes, dim=-1)
        predictions = []
        for layer in self.decoder_layers:
            features = layer(features, self.query_position(refs), refs[..., 2:], value, shapes)
            prediction = self.point_head(features, refs[..., :2])
            char_boxes = refine(self.box_head, features, refs[..., 2:])
            prediction["char_boxes"] = char_boxes
            predictions.append(prediction)
            refs = torch.cat((prediction["char_points"], char_boxes), -1).detach()
        raw = dict(predictions[-1], aux_outputs=predictions[:-1],
                    encoder_outputs=dict(char_logits=scores, char_points=points, char_boxes=boxes, valid_mask=valid),
                    mask_logits=self.mask_head(p2, encoded[0], IMAGE_HW)[:, 0])
        raw.update(mask_water_observation(raw["mask_logits"], regions))
        return raw, features


WATER_COLUMNS = 10
PROFILE_ROWS = 160
BOTTOM_LIMIT = .98
WATER_CONFIDENCE_FLOOR = .42


def mask_water_observation(logits, regions):
    """Generate v5 water packet geometry from soft occupancy in valid RGB.

    Each water column is integrated up to 98% of the unpadded crop height.
    For one continuous body extending to the lower bank of that interval,
    the area above its surface gives the waterline ordinate. Low water
    probability near the interval's lower end suppresses its evidence.
    """
    lower, upper = regions[:, :2], regions[:, 2:]
    extent = upper - lower
    x = (torch.arange(WATER_COLUMNS, device=logits.device, dtype=logits.dtype) + .5) / WATER_COLUMNS
    y = (torch.arange(PROFILE_ROWS, device=logits.device, dtype=logits.dtype) + .5) / PROFILE_ROWS * BOTTOM_LIMIT
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    relative = torch.stack((grid_x, grid_y), -1)
    coordinates = lower[:, None, None] + extent[:, None, None] * relative
    profile = F.grid_sample(logits[:, None], 2 * coordinates - 1,
                            mode="bilinear", padding_mode="border", align_corners=False)[:, 0].sigmoid()
    relative_y = BOTTOM_LIMIT * (1 - profile.mean(dim=1))
    position = torch.stack((coordinates[:, 0, :, 0],
                            lower[:, 1, None] + extent[:, 1, None] * relative_y), -1)
    lower_support = profile[:, -8:].mean(dim=1)
    confidence = ((lower_support - WATER_CONFIDENCE_FLOOR) / (1 - WATER_CONFIDENCE_FLOOR)).clamp(0, 1)
    box_top = position[..., 1].amin(dim=1)
    centre = torch.stack(((lower[:, 0] + upper[:, 0]) / 2, (box_top + upper[:, 1]) / 2), -1)
    size = torch.stack((extent[:, 0], upper[:, 1] - box_top), -1)
    box = torch.cat((centre, size), -1)[:, None].expand(-1, WATER_COLUMNS, -1)
    return {"water_points": position, "water_boxes": box,
            "water_logits": torch.logit(confidence, eps=1e-6)[..., None]}
