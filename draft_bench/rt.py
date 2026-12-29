"""RT-DETRv4-S inference architecture with character and binary water heads.

Fine-grained distribution refinement and quality estimation follow
https://github.com/AIMIA-PKU/RT-DETRv4/tree/main/engine/rtv4 (Apache-2.0).
We fine-tune without the training-only teacher and denoising queries.
"""
import math
from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn

from archive.shipdraft.backbone import HGNetv2
from archive.shipdraft.encoder import HybridEncoder
from archive.shipdraft.visual import DecoderLayer, MLP
from draft_perception.heads import WaterHead


def _anchors(shapes):
    levels = []
    for i, (h, w) in enumerate(shapes):
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        centers = torch.stack(((x + .5) / w, (y + .5) / h), dim=-1)
        sizes = torch.full_like(centers, .05 * 2**i)
        levels.append(torch.cat((centers, sizes), dim=-1).reshape(-1, 4))
    return torch.cat(levels)


def _bins(up, scale):
    """33 nonuniform distance bins, expressed in units of the starting box."""
    bound = abs(up * scale)
    positive = (1 + bound) ** (torch.arange(1, 16) / 15) - 1
    positive = torch.cat((positive, torch.tensor([2 * bound])))
    return torch.cat((-positive.flip(0), torch.zeros(1), positive)) / abs(scale)


class RTMultiTask(nn.Module):
    def __init__(self, num_classes: int, weights: Path, hw=(512, 256), queries=100):
        super().__init__()
        if any(n <= 0 or n % 32 for n in hw):
            raise ValueError("Expected positive input dimensions divisible by 32")
        self.hw = tuple(hw)
        self.queries = queries
        self.shapes = [(hw[0] // s, hw[1] // s) for s in (8, 16, 32)]
        anchors = _anchors(self.shapes)
        valid = ((anchors > .01) & (anchors < .99)).all(-1)
        if not 0 < queries <= int(valid.sum()):
            raise ValueError("Invalid number of queries for input dimensions")
        self.register_buffer("anchors", torch.logit(anchors), persistent=False)
        self.register_buffer("valid", valid, persistent=False)

        self.backbone = HGNetv2()
        self.encoder = HybridEncoder(hw)
        self.enc_output = nn.Sequential(OrderedDict(
            proj=nn.Linear(256, 256), norm=nn.LayerNorm(256)))
        self.enc_bbox_head = MLP([256, 256, 256, 4])
        self.query_pos_head = MLP([4, 512, 256])
        self.pre_bbox_head = MLP([256, 256, 256, 4])
        self.layers = nn.ModuleList(DecoderLayer() for _ in range(3))
        self.dec_bbox_head = nn.ModuleList(MLP([256, 256, 256, 4 * 33]) for _ in self.layers)
        self.quality = nn.ModuleList(MLP([20, 64, 1]) for _ in self.layers)

        source = torch.load(weights, weights_only=True, map_location="cpu")["ema"]["module"]
        self.register_buffer("bins", _bins(source["decoder.up"].item(), source["decoder.reg_scale"].item()))
        for name, module in self.named_children():
            if name in ("backbone", "encoder"):
                prefix = name
            elif name == "layers":
                prefix = "decoder.decoder.layers"
            elif name == "quality":
                for i, head in enumerate(module):
                    self._load(head, source, f"decoder.decoder.lqe_layers.{i}.reg_conf")
                continue
            else:
                prefix = f"decoder.{name}"
            self._load(module, source, prefix)

        self.enc_score = nn.Linear(256, num_classes)
        self.dec_score = nn.ModuleList(nn.Linear(256, num_classes) for _ in self.layers)
        for head in (self.enc_score, *self.dec_score):
            nn.init.constant_(head.bias, math.log(.01 / .99))
        self.water = WaterHead(256)

    @staticmethod
    def _load(module, state, prefix):
        module.load_state_dict({k: state[f"{prefix}.{k}"] for k in module.state_dict()}, strict=True)

    def _proposals(self, memory):
        features = self.enc_output(memory * self.valid[:, None])
        logits = self.enc_score(features)
        scores = logits.amax(-1).masked_fill(~self.valid, -torch.inf)
        selected = scores.topk(self.queries, dim=1).indices
        queries = features.gather(1, selected[..., None].expand(-1, -1, features.shape[-1]))
        classes = logits.gather(1, selected[..., None].expand(-1, -1, logits.shape[-1]))
        box_logits = self.enc_bbox_head(queries) + self.anchors[selected]
        return queries, classes, box_logits

    def forward(self, images):
        if images.shape[-2:] != self.hw:
            raise ValueError(f"Expected {self.hw}, got {tuple(images.shape[-2:])}")
        encoded = self.encoder(self.backbone(images)[1:])
        memory = torch.cat([level.flatten(2).transpose(1, 2) for level in encoded], dim=1)
        sizes = [h * w for h, w in self.shapes]
        values = memory.reshape(len(images), -1, 8, 32).permute(0, 2, 3, 1).split(sizes, dim=-1)
        query, scores, box_logits = self._proposals(memory)
        outputs = [dict(pred_logits=scores, pred_boxes=box_logits.sigmoid())]
        query = query.detach()
        reference = outputs[0]["pred_boxes"].detach()
        previous, corners = 0, 0
        for i, layer in enumerate(self.layers):
            position = self.query_pos_head(reference).clamp(-10, 10)
            query = layer(query, position, reference, values, self.shapes)
            scores = self.dec_score[i](query)
            if i == 0:
                first = (self.pre_bbox_head(query) + box_logits.detach()).sigmoid()
                outputs.append(dict(pred_logits=scores, pred_boxes=first))
                center, size = first.detach().chunk(2, -1)

            # Accumulate edge distributions relative to the first predicted box.
            corners = corners + self.dec_bbox_head[i](query + previous)
            prob = corners.float().unflatten(-1, (4, 33)).softmax(dim=-1)
            left_top, right_bottom = (prob * self.bins).sum(-1).chunk(2, -1)
            xy = center + size * (right_bottom - left_top) / 2
            wh = size * (1 + left_top + right_bottom)
            boxes = torch.cat((xy, wh.clamp_min(1e-6)), dim=-1)

            top = prob.topk(4, dim=-1).values
            stats = torch.cat((top, top.mean(-1, keepdim=True)), dim=-1)
            scores = scores + self.quality[i](stats.flatten(-2))
            outputs.append(dict(pred_logits=scores, pred_boxes=boxes))
            reference, previous = boxes.detach(), query.detach()

        return dict(**outputs[-1], aux_outputs=outputs[:-1],
                    mask_logits=self.water(encoded[0], self.hw))
