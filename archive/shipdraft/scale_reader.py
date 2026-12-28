"""Character relations, soft numeric scale tokens, and local metric readout."""
import torch
from torch import nn
from torch.nn import functional as F

from .visual import CHAR_QUERIES, WaterCharacterReader

SCALE_CLASSES_DM = tuple(range(2, 61, 2))


def relations(points, boxes, aspect):
    ratio = 1. if aspect is None else (4 * aspect).exp()[:, None, None]
    centre = (boxes[..., :2] + boxes[..., 2:]) / 2
    size = (boxes[..., 2:] - boxes[..., :2]).clamp_min(1e-4)
    unit = ((size[:, :, None, 1] + size[:, None, :, 1]) / 2).clamp_min(1e-4)
    dc = centre[:, None] - centre[:, :, None]
    dp = points[:, None] - points[:, :, None]
    rx, ry = dc[..., 0] * ratio / unit, dc[..., 1] / unit
    px, py = dp[..., 0] * ratio / unit, dp[..., 1] / unit
    scale = (size[:, None] / size[:, :, None]).log().clamp(-4, 4)
    distance = torch.stack((rx.square() + ry.square(), px.square() + py.square()), -1).clamp(max=400) / 20
    return torch.cat((torch.stack((rx, ry, px, py), -1).clamp(-20, 20), scale, distance), -1)


def glyph_evidence(probabilities, confidence, points, boxes):
    return torch.cat((probabilities * confidence[..., None], confidence[..., None], points, boxes), -1)


def mlp(in_features, hidden, out_features):
    return nn.Sequential(nn.Linear(in_features, hidden), nn.GELU(), nn.Linear(hidden, out_features))


class RelationLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(32)
        self.query = nn.Linear(32, 16)
        self.key = nn.Linear(32, 16)
        self.value = nn.Linear(32, 32)
        self.fusion = nn.Linear(64, 32)
        self.geometry = mlp(8, 16, 1)
        self.sender = nn.Linear(32, 1)
        self.gate = nn.Linear(32, 1)
        self.null_key = nn.Parameter(torch.zeros(16))
        self.null_bias = nn.Parameter(torch.zeros(()))
        self.relative_value = nn.Linear(8, 32, bias=False)

    def forward(self, h, confidence, geometry, valid):
        z = self.norm(h)
        q, k = self.query(z), self.key(z)
        reliability = (torch.logit(confidence.clamp(1e-5, 1 - 1e-5)) + self.sender(z).squeeze(-1)).sigmoid() * valid
        score = q @ k.transpose(-1, -2) / 4 + self.geometry(geometry).squeeze(-1)
        score = score + reliability.clamp_min(1e-12).log()[:, None]
        forbidden = ~valid[:, None, :] | torch.eye(h.shape[1], device=h.device, dtype=torch.bool)[None]
        score = score.masked_fill(forbidden, -torch.inf)
        null = (q * self.null_key).sum(-1) / 4 + self.null_bias
        attention = torch.cat((score, null[..., None]), -1).softmax(-1)
        real = attention[..., :-1]
        message = real @ self.value(z) + self.relative_value(torch.einsum("bij,bijr->bir", real, geometry))
        trust = (real * reliability[:, None]).sum(-1) * valid
        gate = self.gate(z).sigmoid().squeeze(-1) * trust
        update = F.gelu(self.fusion(torch.cat((h, message), -1)))
        return h + gate[..., None] * (update - h), dict(
            attention=attention, sender=reliability, null=attention[..., -1], gate=gate)


class ScaleSet(nn.Module):
    def __init__(self):
        super().__init__()
        self.evidence = nn.Linear(15, 32)
        self.visual_projection = nn.Linear(256, 32, bias=False)
        self.norm = nn.LayerNorm(32)
        self.layers = nn.ModuleList([RelationLayer(), RelationLayer()])
        self.value = nn.Linear(32, 30)
        self.geometry = mlp(32, 32, 4)
        self.quality = mlp(64, 16, 2)
        self.register_buffer("values_m", torch.arange(2, 61, 2).float() / 10, persistent=False)

    def forward(self, probabilities, confidence, points, boxes, visual_features=None, aspect=None):
        if probabilities.shape[1:] != (CHAR_QUERIES, 8):
            raise ValueError("Expected 90 unordered character queries")
        valid = confidence > 0
        local = self.evidence(glyph_evidence(probabilities, confidence, points, boxes))
        if visual_features is not None:
            local = local + self.visual_projection(visual_features)
        local = F.gelu(self.norm(local))
        h = local
        relation = relations(points, boxes, aspect)
        traces = {}
        for i, layer in enumerate(self.layers):
            h, trace = layer(h, confidence, relation, valid)
            traces.update({f"{name}_{i}": value for name, value in trace.items()})
        logits = self.value(h)
        p = logits.softmax(-1)
        raw = self.geometry(h)
        height = (boxes[..., 3] - boxes[..., 1]).clamp_min(1e-4)
        ratio = torch.ones(len(h), 1, device=h.device) if aspect is None else (4 * aspect).exp()[:, None]
        unit = torch.stack((height / ratio, height), -1)
        centre = (boxes[..., :2] + boxes[..., 2:]) / 2 + 3 * raw[..., :2].tanh() * unit
        size = unit * raw[..., 2:].clamp(-3, 3).exp() * h.new_tensor([2., 1.])
        box = torch.cat((centre - size / 2, centre + size / 2), -1)
        quality = self.quality(torch.cat((h, local), -1))
        presence = quality[..., 0].sigmoid() * valid
        return dict(value_probabilities=p, local_probabilities=p, value_logits=logits, value_m=p @ self.values_m,
                    boxes=box, points=torch.stack((centre[..., 0], box[..., 3]), -1),
                    physical_presence=presence, reliability=presence * (.1 + .9 * quality[..., 1].sigmoid()),
                    quality_logits=quality, latent=h, **traces)


class NumericCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = ScaleSet()
        self.correction = mlp(62, 32, 30)
        self.trust = mlp(62, 16, 1)

    def forward(self, probabilities, confidence, points, boxes, visual_features=None, aspect=None):
        out = self.base(probabilities, confidence, points, boxes, visual_features, aspect)
        raw = glyph_evidence(probabilities, confidence, points, boxes)
        attention = out["attention_1"][..., :CHAR_QUERIES] * out["sender_1"][:, None]
        evidence = torch.cat((raw, attention @ raw, out["latent"]), -1)
        logits = out["value_logits"] + self.correction(evidence)
        probability = logits.softmax(-1)
        trust_logits = self.trust(evidence).squeeze(-1)
        trust = trust_logits.sigmoid()
        reliability = (out["reliability"] * trust / trust_logits.new_tensor(4.).sigmoid()).clamp(max=1.)
        return {**out, "value_logits": logits, "value_probabilities": probability, "local_probabilities": probability,
                "value_m": probability @ self.base.values_m, "reliability": reliability,
                "numeric_trust_logits": trust_logits, "numeric_trust": trust}


def measurement_packet(scales, packet):
    p, box, point = scales["value_probabilities"], scales["boxes"], scales["points"]
    table = F.one_hot(torch.arange(2, 61, 2, device=p.device), 81).to(p)
    geometry = torch.cat((point, (box[..., :2] + box[..., 2:]) / 2, box[..., 2:] - box[..., :2]), -1)
    value = scales["value_m"][..., None]
    one = torch.ones_like(value)
    features = torch.cat((p @ table, value / 10, geometry, one, one * 0,
                          packet["aspect"][:, None, None].expand_as(one)), -1)
    return dict(features=torch.cat((features, packet["water"]), 1), object_weight=scales["reliability"],
                water_padding=packet["water_padding"], water_weight=packet["water_weight"])


class AbsoluteReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_projection = nn.Linear(91, 256)
        self.reader = WaterCharacterReader()

    def forward(self, features, object_weight, water_padding, water_weight):
        projected = self.reader.projection(self.input_projection(features))
        objects, water = projected[:, :CHAR_QUERIES], projected[:, CHAR_QUERIES:]
        null = objects.new_zeros(len(objects), 1)
        memory = torch.cat((objects * object_weight[..., None], null[..., None].expand(-1, -1, 128)), 1)
        bias = object_weight.clamp_min(1e-12).log().masked_fill(object_weight <= 0, -torch.inf)
        bias = torch.cat((bias, null), -1)
        water_bias = water_weight.clamp_min(1e-6).log().masked_fill(water_padding, -torch.inf)
        decoded = self.reader.decoder(tgt=water, memory=memory,
                                      tgt_key_padding_mask=water_bias, memory_key_padding_mask=bias)
        return self.reader.regression(self.reader.water_pool(decoded, water_bias)[:, 0]).squeeze(-1)


def water_at_x(features, padding, weights, x):
    points = torch.where(((weights > 0) & ~padding)[..., None], features[:, CHAR_QUERIES:, 82:84], 0.)
    w = weights * (~padding)
    w = w / w.sum(-1, keepdim=True).clamp_min(1e-8)
    centre = (points * w[..., None]).sum(1)
    delta = points - centre[:, None]
    variance = (w * delta[..., 0].square()).sum(-1)
    slope = (w * delta[..., 0] * delta[..., 1]).sum(-1) / (variance + 1e-4)
    return centre[:, 1, None] + slope[:, None] * (x - centre[:, 0, None]), centre, slope, variance


class MetricReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = AbsoluteReader()
        self.offset = mlp(10, 32, 1)
        self.score = mlp(10, 16, 1)
        self.gate = mlp(7, 16, 1)

    def forward(self, features, object_weight, water_padding, water_weight=None, return_aux=False):
        if water_weight is None:
            water_weight = torch.ones_like(water_padding, dtype=features.dtype)
        base = self.base(features, object_weight, water_padding, water_weight)
        f = torch.where((object_weight > 0)[..., None], features[:, :CHAR_QUERIES], 0.)
        height = f[..., 87].clamp_min(1e-4)
        point = f[..., 82:84]
        water, centre, slope, variance = water_at_x(features, water_padding, water_weight, point[..., 0])
        dy = ((water - point[..., 1]) / height).clamp(-30, 30)
        aspect = f[..., 90]
        ratio = (4 * aspect).exp()
        dx = ((centre[:, 0, None] - point[..., 0]) * ratio / height).clamp(-30, 30)
        p = f[..., features.new_tensor(SCALE_CLASSES_DM, dtype=torch.long)]
        entropy = -(p * p.clamp_min(1e-8).log()).sum(-1) / 3.4011973816621555
        peak = p.amax(-1)
        # A single water point has zero spread and should contribute zero spread gradient.
        zero_spread = variance == 0
        spread = variance.masked_fill(zero_spread, 1.).sqrt().masked_fill(zero_spread, 0.)
        geometry = torch.stack((dy / 10, dx / 10, height.log() / 5,
            (f[..., 86] * ratio / height).clamp(max=20) / 5, slope[:, None].expand_as(height) / ratio,
            spread[:, None].expand_as(height), aspect, entropy, peak, object_weight), -1)

        # Read each scale using the nominal 0.10 m glyph height plus a learned correction.
        delta = -.1 * dy + .15 * self.offset(geometry).squeeze(-1).tanh()
        individual = f[..., 81] * 10 + delta
        weight = object_weight * (2 * self.score(geometry).sigmoid().squeeze(-1))
        total = weight.sum(-1)
        metric = ((weight * individual).sum(-1) + .05 * base) / (total + .05)
        normalized = weight / (total[:, None] + 1e-8)
        effective = total.square() / (weight.square().sum(-1) + 1e-8)
        valid_water = water_weight * (~water_padding)
        context = torch.stack((total.log1p() / 3, effective.log1p() / 3, (normalized * entropy).sum(-1),
            (normalized * dy).sum(-1) / 10, (normalized * height.log()).sum(-1) / 5,
            (normalized * (individual - metric[:, None]).abs()).sum(-1), valid_water.mean(-1)), -1)
        water_mass = valid_water.sum(-1)
        gate = self.gate(context).squeeze(-1).tanh() * water_mass / (water_mass + .05)
        draft = base + gate * (metric - base)
        if return_aux:
            return dict(draft_m=draft, metric_m=metric, base_m=base, gate=gate, total_weight=total,
                        effective_count=effective, individual_m=individual, local_offset_m=delta)
        return draft
