"""RF-DETR Nano decoder shared by draft-scale characters and water.

Adapted from Roboflow RF-DETR 1.14.2 (lwdetr, transformer, _transformer_ops
and deformable attention), Apache-2.0. Copyright (c) 2025 Roboflow.
Based on LW-DETR (c) 2024 Baidu, Conditional DETR (c) 2021 Microsoft,
DETR (c) Facebook, Inc. and its affiliates, and Deformable DETR (c) 2020
SenseTime. All rights reserved.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


class MLP(nn.Module):
    def __init__(self, *widths):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(widths, widths[1:]))

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x)


def _refine(boxes, delta):
    """Translate centers in units of the original size and scale widths/heights."""
    center, size = boxes.split(2, dim=-1)
    return torch.cat((delta[..., :2] * size + center, delta[..., 2:].exp() * size), dim=-1)


def _position(boxes):
    # Nano encodes y, x, w, h with 64 sine/cosine pairs per coordinate.
    x, y, w, h = boxes.unbind(-1)
    coord = torch.stack((y, x, w, h), dim=-1)
    frequencies = 10000 ** (torch.arange(64, device=boxes.device, dtype=boxes.dtype) / 64)
    angle = (coord * (2 * math.pi)).unsqueeze(-1) / frequencies
    return torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(2)


class DeformableAttention(nn.Module):
    """Each of 16 heads samples two points relative to the query's box on P4."""

    def __init__(self):
        super().__init__()
        self.sampling_offsets = nn.Linear(256, 64)
        self.attention_weights = nn.Linear(256, 32)
        self.value_proj = nn.Linear(256, 256)
        self.output_proj = nn.Linear(256, 256)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        angles = torch.arange(16, dtype=torch.float32) * (2 * math.pi / 16)
        unit = torch.stack((angles.cos(), angles.sin()), dim=-1)
        unit = unit / unit.abs().amax(-1, keepdim=True)
        self.sampling_offsets.bias.copy_(torch.stack((unit, 2 * unit), dim=1).flatten())
        nn.init.zeros_(self.sampling_offsets.weight)
        nn.init.zeros_(self.attention_weights.weight)
        nn.init.zeros_(self.attention_weights.bias)
        for layer in (self.value_proj, self.output_proj):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, query, boxes, memory, hw):
        batch, count, _ = query.shape
        values = self.value_proj(memory).transpose(1, 2).contiguous().view(batch * 16, 16, *hw)
        weights = self.attention_weights(query).view(batch, count, 16, 2).softmax(-1)
        offsets = self.sampling_offsets(query).view(batch, count, 16, 2, 2)
        center, size = boxes[:, :, None, None].split(2, dim=-1)
        points = center + offsets / 2 * size * .5
        grid = (2 * points - 1).transpose(1, 2).flatten(0, 1)
        samples = F.grid_sample(values, grid, align_corners=False)
        weights = weights.transpose(1, 2).reshape(batch * 16, 1, count, 2)
        output = (samples * weights).sum(-1).view(batch, 256, count)
        return self.output_proj(output.transpose(1, 2).contiguous())


class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(256, 8, batch_first=True)
        self.norm1 = nn.LayerNorm(256)
        self.cross_attn = DeformableAttention()
        self.linear1 = nn.Linear(256, 2048)
        self.linear2 = nn.Linear(2048, 256)
        self.norm2 = nn.LayerNorm(256)
        self.norm3 = nn.LayerNorm(256)

    def _attention(self, query, qk):
        if not (self.training and query.is_cuda):
            return self.self_attn(qk, qk, query, need_weights=False)[0]
        # CUDA training in RF-DETR adds bias after the projection matmul. The
        # fused bias path of MultiheadAttention rounds differently for batch 1.
        batch, count, _ = query.shape
        weights = self.self_attn.in_proj_weight.chunk(3)
        biases = self.self_attn.in_proj_bias.chunk(3)
        heads = []
        for x, weight, bias in zip((qk, qk, query), weights, biases):
            y = torch.mm(x.flatten(0, 1), weight.t())
            y = y + bias.to(y.dtype)
            heads.append(y.view(batch, count, 8, 32).transpose(1, 2))
        attended = F.scaled_dot_product_attention(*heads)
        return self.self_attn.out_proj(attended.transpose(1, 2).reshape_as(query))

    def forward(self, query, position, boxes, memory, hw):
        # Under autocast both projections share the same rounded input and
        # accumulate its two gradient contributions in the compute dtype.
        dtype = query.dtype
        if self.training and query.is_cuda and torch.is_autocast_enabled():
            dtype = torch.get_autocast_dtype("cuda")
        query = self.norm1(query + self._attention(query, (query + position).to(dtype)))
        query = self.norm2(query + self.cross_attn((query + position).to(dtype), boxes, memory, hw))
        return self.norm3(query + self.linear2(F.relu(self.linear1(query))))


class NanoDecoder(nn.Module):
    """Decode character proposals together with an optional full-image water query."""

    def __init__(self, num_classes, queries=100, *, shared_decoder=True):
        super().__init__()
        layer = DecoderLayer()
        self.layers = nn.ModuleList([layer, copy.deepcopy(layer)])
        self.norm = nn.LayerNorm(256)
        self.ref_point_head = MLP(512, 256, 256)
        self.enc_output = nn.Linear(256, 256)
        self.enc_norm = nn.LayerNorm(256)
        for param in self.parameters():
            if param.ndim > 1:
                nn.init.xavier_uniform_(param)
        for layer in self.layers:
            layer.cross_attn.reset_parameters()

        classifier = nn.Linear(256, num_classes)
        nn.init.constant_(classifier.bias, -math.log(99))
        regressor = MLP(256, 256, 256, 4)
        nn.init.zeros_(regressor.layers[-1].weight)
        nn.init.zeros_(regressor.layers[-1].bias)
        # Independent heads with identical initialization, in checkpoint parameter order.
        self.enc_bbox = copy.deepcopy(regressor)
        self.enc_class = copy.deepcopy(classifier)
        self.class_embed = classifier
        self.bbox_embed = regressor
        self.refpoint_embed = nn.Embedding(queries, 4)
        self.query_feat = nn.Embedding(queries, 256)
        nn.init.zeros_(self.refpoint_embed.weight)
        self.water_query = nn.Embedding(1, 256) if shared_decoder else None
        # The water region can span the entire crop, independently of character proposals.
        self.register_buffer("water_reference", torch.tensor([.5, .5, 1., 1.]), persistent=False)

    def _proposals(self, memory, hw):
        # Keep the divisor on-device. CUDA scalar division can multiply by a
        # rounded reciprocal, shifting proposals on non-power-of-two grids.
        axes = []
        for n in hw:
            axis = torch.arange(n, device=memory.device, dtype=torch.float32)
            axes.append((axis + .5) / torch.full_like(axis, n))
        y, x = torch.meshgrid(*axes, indexing="ij")
        centers = torch.stack((x, y), dim=-1).view(1, -1, 2)
        anchors = torch.cat((centers, torch.full_like(centers, .05)), dim=-1)
        valid = ((anchors > .01) & (anchors < .99)).all(-1, keepdim=True)
        anchors = anchors.masked_fill(~valid, 0).to(memory).expand(len(memory), -1, -1)
        hidden = self.enc_output(memory.masked_fill(~valid, 0))
        scores = self.enc_class(self.enc_norm(hidden)).max(-1).values
        k = min(self.query_feat.num_embeddings, scores.shape[1])
        indices = scores.topk(k, dim=1).indices.unsqueeze(-1)
        selected = self.enc_norm(hidden.gather(1, indices.expand(-1, -1, 256)))
        prior = anchors.gather(1, indices.expand(-1, -1, 4))
        return dict(pred_logits=self.enc_class(selected), pred_boxes=_refine(prior, self.enc_bbox(selected)))

    def forward(self, features):
        batch, _, height, width = features.shape
        hw = (height, width)
        memory = features.flatten(2).transpose(1, 2).contiguous()
        encoder = self._proposals(memory, hw)
        prior = encoder["pred_boxes"].detach()
        offsets = self.refpoint_embed.weight.expand(batch, -1, -1).contiguous()
        count = prior.shape[1]
        boxes = _refine(prior, offsets[:, :count])
        if count < offsets.shape[1]:
            boxes = torch.cat((boxes, offsets[:, count:]), dim=1)

        # Nano uses the same initial references in both decoder layers.
        query = self.query_feat.weight.expand(batch, -1, -1).contiguous()
        references = boxes
        if self.water_query is not None:
            query = torch.cat((query, self.water_query.weight.expand(batch, -1, -1)), dim=1)
            references = torch.cat((boxes, self.water_reference.expand(batch, 1, 4)), dim=1)
        position = self.ref_point_head(_position(references))
        states = []
        for layer in self.layers:
            query = layer(query, position, references, memory, hw)
            states.append(self.norm(query))

        # Only character queries enter the class and box heads, including for auxiliary losses.
        water = states[-1][:, -1:] if self.water_query is not None else None
        hidden = torch.stack([state[:, :boxes.shape[1]] for state in states])
        predictions = _refine(boxes, self.bbox_embed(hidden))
        logits = self.class_embed(hidden)
        first = dict(pred_logits=logits[0], pred_boxes=predictions[0])
        characters = dict(pred_logits=logits[1], pred_boxes=predictions[1], aux_outputs=[first, encoder])
        return characters, water
