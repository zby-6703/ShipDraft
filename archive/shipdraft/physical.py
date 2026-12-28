"""Native glyph-pair and calibrated geometric hypotheses."""
import torch
from torch import nn
from torch.nn import functional as F

PAIR_COUNT = 16
GLYPHS = (0, 1, 2, 3, 4, 5, 6, 8)
VALUES_TENTHS = tuple(range(2, 61, 2))


def finite_zero(value):
    return torch.nan_to_num(value, nan=0., posinf=0., neginf=0.)


def fit_water_at_x(water, water_weight, water_padding, x, aspect=None, epsilon=1e-8):
    """Weighted predicted-water line, evaluated at normalized x/W coordinates.

    The native packet stores water x/y in columns82:84. x distances are first
    converted into y/H units with exp(4*aspect). ``x`` may have any shape with
    the same leading batch dimension. Empty water produces zero support and
    finite coordinates; it cannot give a pair usable evidence weight.
    """
    if water.ndim != 3 or water.shape[-1] != 91:
        raise ValueError("Expected native predicted water features [B,W,91]")
    if water_weight.shape != water.shape[:2] or water_padding.shape != water.shape[:2]:
        raise ValueError("Water weights/padding do not match predicted-water count")
    b = water.shape[0]
    if x.shape[0] != b:
        raise ValueError("Water query x must share the batch dimension")
    ratio = water.new_ones(b) if aspect is None else (aspect.reshape(b) * 4).exp()
    original = water[..., 82:84]
    valid = torch.isfinite(original).all(-1) & torch.isfinite(water_weight) & ~water_padding.bool()
    weight = finite_zero(water_weight).clamp(0, 1) * valid.to(water.dtype)
    point = finite_zero(original)
    metric = torch.stack([point[..., 0] * ratio[:, None], point[..., 1]], -1)
    mass = weight.sum(-1)
    normalized = weight / mass[:, None].clamp_min(epsilon)
    centre = (normalized[..., None] * metric).sum(1)
    delta = metric - centre[:, None]
    variance = (normalized * delta[..., 0].square()).sum(-1)
    covariance = (normalized * delta[..., 0] * delta[..., 1]).sum(-1)
    slope = covariance / (variance + epsilon)
    expand = (b,) + (1,) * (x.ndim - 1)
    water_y = centre[:, 1].reshape(expand) + slope.reshape(expand) * (
        x * ratio.reshape(expand) - centre[:, 0].reshape(expand))
    residual = (normalized * (metric[..., 1] - centre[:, 1, None] -
                              slope[:, None] * (metric[..., 0] - centre[:, 0, None])).square()).sum(-1)
    return {"water_at_x": water_y, "water_centre_metric": centre, "water_slope": slope,
            "water_variance": variance, "water_fit_residual": residual, "water_mass": mass,
            "water_support": mass / (mass + .05), "water_valid": mass > epsilon}


def scale_roles():
    return torch.tensor(VALUES_TENTHS, dtype=torch.float32) / 10, torch.tensor(
        [[GLYPHS.index(v // 10), GLYPHS.index(v % 10)] for v in VALUES_TENTHS], dtype=torch.long)


def weighted_median(means, weights):
    values, order = means.sort(-1)
    weight = weights.gather(-1, order)
    cumulative = weight.cumsum(-1)
    index = (cumulative >= .5 * weight.sum(-1, keepdim=True)).long().argmax(-1)
    return values.gather(-1, index[..., None]).squeeze(-1)


class CompactPairs(nn.Module):
    """Screen all spatial pairs, then calculate values only for selected pairs."""

    def __init__(self, count=PAIR_COUNT):
        super().__init__()
        self.count = count
        values, roles = scale_roles()
        self.register_buffer("values_m", values)
        self.register_buffer("roles", roles)
        supported = torch.zeros(8, 8)
        supported[roles[:, 0], roles[:, 1]] = 1
        self.register_buffer("supported", supported)

    def forward(self, packet):
        inputs = packet["input"]
        probability, confidence, point, box = (
            inputs[key] for key in ("probabilities", "confidence", "points", "boxes")
        )
        native_valid = (torch.isfinite(probability).all(-1) & torch.isfinite(confidence)
                        & torch.isfinite(point).all(-1) & torch.isfinite(box).all(-1)
                        & (box[..., 2:] > box[..., :2]).all(-1))
        confidence = finite_zero(confidence).clamp(0, 1) * native_valid
        point, box = finite_zero(point), finite_zero(box)
        legal = finite_zero(probability).clamp_min(0)
        legal = legal / legal.sum(-1, keepdim=True).clamp_min(1e-8)
        ratio = (4 * packet["aspect"]).exp()
        height = (box[..., 3] - box[..., 1]).clamp_min(1e-8)
        cx = ((box[..., 0] + box[..., 2]) * .5 + point[..., 0]) * .5 * ratio[:, None]
        mean_height = (height[:, :, None] + height[:, None, :]) * .5
        dx = cx[:, None, :] - cx[:, :, None]
        dy = point[:, None, :, 1] - point[:, :, None, 1]
        bottom_gap = box[:, None, :, 3] - box[:, :, None, 3]
        duplicate = torch.exp(-.5 * ((dx / (.2 * mean_height)).square()
                                     + (dy / (.2 * mean_height)).square()))
        density = (duplicate @ confidence[..., None]).squeeze(-1)
        effective = confidence.square() / density.clamp_min(1e-8)
        gap = dx / mean_height
        same_row = torch.exp(-.25 * ((dy / (.45 * mean_height)).square()
                                     + (bottom_gap / (.45 * mean_height)).square()))
        spacing = torch.exp(-.5 * ((gap - .9) / .75).square())
        height_ratio = height[:, :, None] / height[:, None, :]
        similar = torch.exp(-.5 * (height_ratio.log() / .65).square())
        bottom = torch.minimum(box[:, :, None, 3], box[:, None, :, 3])
        top = torch.maximum(box[:, :, None, 1], box[:, None, :, 1])
        shared = bottom - top
        fraction = (shared / torch.minimum(height[:, :, None], height[:, None, :])).clamp(0, 1)
        xmin = torch.minimum(box[:, :, None, 0], box[:, None, :, 0])
        xmax = torch.maximum(box[:, :, None, 2], box[:, None, :, 2])
        water = fit_water_at_x(packet["water"], packet["water_weight"], packet["water_padding"],
                                    (xmin + xmax) * .5, packet["aspect"])
        valid = (native_valid[:, :, None] & native_valid[:, None, :] & (dx > 0)
                 & (shared > 0) & water["water_valid"][:, None, None])
        offset = torch.where(valid, -.1 * (water["water_at_x"] - bottom) / shared.clamp_min(1e-8), 0.)
        weight = (effective[:, :, None] * effective[:, None, :] * same_row * spacing * similar
                  * (1 - duplicate).clamp_min(0) * fraction.square()
                  * water["water_support"][:, None, None] * valid)
        # Sum the legal role products without materializing [B,90,90,30].
        coverage = (legal @ self.supported) @ legal.transpose(-1, -2)
        evidence = weight * coverage * torch.exp(-offset.abs().clamp(max=10) / .4)
        n = confidence.shape[1]
        indices = evidence.flatten(1).topk(min(self.count, n * n), -1).indices
        left, right = indices // n, indices % n
        batch = torch.arange(len(indices), device=indices.device)[:, None]
        def pick(value):
            return value.flatten(1).gather(1, indices)
        h = pick(shared).clamp_min(1e-4)
        offset = pick(offset).clamp(-6, 6)
        slope = dy / torch.where(dx.abs() > 1e-8, dx, torch.ones_like(dx))
        geometry = torch.stack((
            offset.clamp(-2, 2), h.log().clamp(-10, 1) / 5,
            ((pick(xmax) - pick(xmin)).clamp_min(1e-4) / h).clamp(max=20) / 5,
            pick(same_row), pick(spacing), pick(similar), pick(gap).clamp(-10, 10) / 5,
            pick(slope).tanh(), pick(fraction), effective[batch, left], effective[batch, right],
            (water["water_fit_residual"].clamp_min(1e-12).sqrt()[:, None] / h).clamp(max=5),
            water["water_support"][:, None].expand_as(h),
            water["water_mass"].log1p()[:, None].expand_as(h) / 3,
            pick(bottom), pick(coverage),
        ), -1)
        features = packet["visual_features"]
        return dict(left_feature=features[batch, left], right_feature=features[batch, right],
                    left_probability=legal[batch, left], right_probability=legal[batch, right],
                    left_box=box[batch, left], right_box=box[batch, right],
                    pair_ids=torch.stack((left, right), -1), pair_weight=pick(weight),
                    offset_m=offset, valid=pick(valid), geometry=geometry,
                    has_water=packet["has_water_evidence"])


class DualHead(nn.Module):
    """Local calibration and a two-component mixture, without an inter-word grid."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 24), nn.GELU())
        self.calibrate = nn.Sequential(nn.Linear(80, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 19))
        self.gate = nn.Sequential(nn.Linear(11, 24), nn.GELU(), nn.Linear(24, 1))
        for layer in (self.calibrate[-1], self.gate[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.constant_(self.gate[-1].bias, -1.5)
        values, roles = scale_roles()
        self.register_buffer("values", values)
        self.register_buffer("roles", roles)

    def forward(self, x, neural):
        left, right = x["left_probability"], x["right_probability"]
        projected = self.projection(torch.stack((x["left_feature"], x["right_feature"]), -2)).flatten(-2)
        adjustment = self.calibrate(torch.cat((projected, left, right, x["geometry"]), -1))
        left = (left.clamp_min(1e-8).log() + 2 * adjustment[..., :8].tanh()).softmax(-1)
        right = (right.clamp_min(1e-8).log() + 2 * adjustment[..., 8:16].tanh()).softmax(-1)
        lexical = left[..., self.roles[:, 0]] * right[..., self.roles[:, 1]]
        rate, shift, quality = adjustment[..., 16:].unbind(-1)
        offset = x["offset_m"] * torch.exp(.3 * rate.tanh()) + .05 * shift.tanh()
        word_means = self.values + offset[..., None]
        mass = x["pair_weight"] * x["has_water"][:, None]
        valid = x["valid"] & (mass > 0)
        score = (lexical.clamp_min(1e-12).log() + mass.clamp_min(1e-12).log()[..., None]
                 + (3 * quality.tanh() - offset.abs() / .3)[..., None])
        log_physical = score.masked_fill(~valid[..., None], -1e4).flatten(1).log_softmax(-1)
        phys_weight = log_physical.exp()
        means = word_means.flatten(1)
        physical = weighted_median(means, phys_weight)
        evidence = (mass * lexical.sum(-1)).sum(1)
        have_physical = valid.any(1) & (evidence > 1e-6)
        physical = torch.where(have_physical, physical, neural)
        tightness = (phys_weight * (means - physical[:, None]).abs().clamp(max=2)).sum(-1)
        agreement = torch.logsumexp(log_physical - (means - neural[:, None]).abs() / .04, -1)
        entropy = -(phys_weight * log_physical).sum(1)
        word_weight = phys_weight.view_as(score).sum(-1)
        stats = torch.stack((
            neural / 6, physical / 6, (neural - physical).abs().clamp(max=3),
            evidence.log1p(), mass.sum(-1).log1p(), agreement.clamp_min(-30) / 10,
            tightness, entropy / 7, x["geometry"][..., 13].amax(1),
            (word_weight * offset.abs().clamp(max=2)).sum(1), valid.float().mean(1),
        ), -1)
        gate_logit = self.gate(stats).squeeze(-1)
        gate_logit = gate_logit + (evidence / (evidence + .05)).clamp_min(1e-12).log()
        gate_logit = gate_logit.masked_fill(~have_physical, -1e4)
        log_weight = torch.cat((F.logsigmoid(-gate_logit)[:, None],
                                F.logsigmoid(gate_logit)[:, None] + log_physical), -1)
        all_means = torch.cat((neural[:, None], means), -1)
        return dict(draft_m=weighted_median(all_means, log_weight.exp()), neural_m=neural,
                    physical_m=physical, physical_probability=gate_logit.sigmoid(), means=all_means,
                    log_weight=log_weight, word_means=word_means, left=left, right=right,
                    quality=quality, valid=valid, rate=rate, shift=shift)
