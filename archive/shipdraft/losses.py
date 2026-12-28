"""Visual, soft-scale and physical-candidate objectives used in the paper."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.ops import box_convert, generalized_box_iou
from .geometry import CHAR_CLASSES


def focal_loss(logits: Tensor, labels: Tensor, normalizer: int) -> Tensor:
    probability = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    p_target = probability * labels + (1 - probability) * (1 - labels)
    alpha = 0.25 * labels + 0.75 * (1 - labels)
    return (alpha * ce * (1 - p_target).pow(2)).sum() / max(normalizer, 1)


class PointBoxCriterion(nn.Module):
    point_beta = 1 / 320

    @staticmethod
    def point_scale(points):
        return points.new_tensor((1., 2.))

    @torch.no_grad()
    def assign(self, logits, points, boxes, labels, targets, target_boxes):
        probability = logits.sigmoid()
        negative = .75 * probability.square() * F.softplus(logits)
        positive = .25 * (1-probability).square() * F.softplus(-logits)
        scale = self.point_scale(points)
        cost = 2*(positive[:, labels]-negative[:, labels])
        cost = cost + 10*torch.cdist(points*scale, targets*scale, p=1)
        cost = cost + 5*torch.cdist(boxes, target_boxes, p=1)
        cost = cost - 2*generalized_box_iou(box_convert(boxes, "cxcywh", "xyxy"), box_convert(target_boxes, "cxcywh", "xyxy"))
        if not torch.isfinite(cost).all():
            raise FloatingPointError("Nonfinite point-box matching cost")
        r, c = linear_sum_assignment(cost.cpu().numpy())
        return torch.as_tensor(r, device=points.device), torch.as_tensor(c, device=points.device)

    def task(self, output, targets, kind):
        points, boxes = output[kind+"_points"], output[kind+"_boxes"]
        if "point_logits" in output:
            logits = output["point_logits"][:, :90] if kind == "char" else output["point_logits"][:, 90:]
        else:
            logits = output[kind+"_logits"]
        total = sum(len(t[kind+"_points"]) for t in targets)
        losses = {"classification": logits.sum()*0, "point": points.sum()*0,
                  "box_l1": boxes.sum()*0, "box_giou": boxes.sum()*0}
        for i, target in enumerate(targets):
            p, b, l = points[i], boxes[i], logits[i]
            if "valid_mask" in output:
                valid = output["valid_mask"][i]
                p, b, l = p[valid], b[valid], l[valid]
            truth, truth_box = target[kind+"_points"].to(p), target[kind+"_boxes"].to(b)
            labels = target["char_labels"].to(l.device) if kind == "char" else torch.full(
                (len(truth),), 8 if "point_logits" in output else 0, dtype=torch.long, device=l.device)
            rows, columns = self.assign(l, p, b, labels, truth, truth_box)
            expected = torch.zeros_like(l)
            expected[rows, labels[columns]] = 1
            losses["classification"] = losses["classification"] + focal_loss(l, expected, total)
            scale = self.point_scale(p)
            losses["point"] = losses["point"] + F.smooth_l1_loss(p[rows]*scale, truth[columns]*scale,
                beta=self.point_beta, reduction="sum") / max(total, 1)
            losses["box_l1"] = losses["box_l1"] + F.l1_loss(b[rows], truth_box[columns], reduction="sum") / max(total, 1)
            giou = generalized_box_iou(box_convert(b[rows], "cxcywh", "xyxy"), box_convert(truth_box[columns], "cxcywh", "xyxy"))
            losses["box_giou"] = losses["box_giou"] + (1-giou.diag()).sum()/max(total, 1)
        return losses




class VisualLoss(PointBoxCriterion):
    def forward(self, output, targets):
        levels = [(output, 1.)] + [(level, .5) for level in output["aux_outputs"]]
        levels.append((output["encoder_outputs"], .5))
        total = output["char_logits"].sum() * 0
        for level, weight in levels:
            terms = self.task(level, targets, "char")
            total = total + weight * (terms["classification"] + 10 * terms["point"]
                                      + 5 * terms["box_l1"] + 2 * terms["box_giou"])
        logits = output["mask_logits"].float()
        mask = torch.stack([target["mask"] for target in targets]).to(logits)
        valid = mask >= 0
        mask = mask.clamp_min(0)
        probability = logits.sigmoid() * valid
        axes = (-2, -1)
        bce = (F.binary_cross_entropy_with_logits(logits, mask, reduction="none") * valid).sum(axes) / valid.sum(axes)
        dice = (2 * (probability * mask).sum(axes) + 1) / (probability.sum(axes) + mask.sum(axes) + 1)
        return total + (bce + 1 - dice).mean()


def pair_iou(a, b, generalized=False):
    lo = torch.maximum(a[:, None, :2], b[None, :, :2])
    hi = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = (hi-lo).clamp_min(0).prod(-1)
    aa = (a[:, 2:]-a[:, :2]).clamp_min(0).prod(-1)
    bb = (b[:, 2:]-b[:, :2]).clamp_min(0).prod(-1)
    union = aa[:, None]+bb[None]-intersection
    iou = intersection/union.clamp_min(1e-8)
    if not generalized:
        return iou
    enclosing = (torch.maximum(a[:, None, 2:], b[None, :, 2:])-
                 torch.minimum(a[:, None, :2], b[None, :, :2])).clamp_min(0).prod(-1)
    return iou-(enclosing-union)/enclosing.clamp_min(1e-8)


def box_iou(a, b, generalized=False):
    intersection = (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])).clamp_min(0).prod(-1)
    aa = (a[..., 2:] - a[..., :2]).clamp_min(0).prod(-1)
    bb = (b[..., 2:] - b[..., :2]).clamp_min(0).prod(-1)
    union = (aa + bb - intersection).clamp_min(1e-8)
    iou = intersection / union
    if generalized:
        enclosing = (torch.maximum(a[..., 2:], b[..., 2:]) - torch.minimum(a[..., :2], b[..., :2])).clamp_min(0).prod(-1)
        iou = iou - (enclosing - union) / enclosing.clamp_min(1e-8)
    return iou


def match_supervision(packet, sample):
    gt, target = sample["input"], sample["target"]
    observed = torch.where(gt["confidence"] > 0)[0]
    boxes, truth_boxes = packet["boxes"], gt["boxes"][observed]
    h = (truth_boxes[:, 3]-truth_boxes[:, 1]).clamp_min(1e-5)
    ratio = float(np.exp(4*sample["aspect"]))
    difference = packet["points"][:, None]-gt["points"][observed][None]
    distance = ((difference*torch.tensor([ratio, 1.]))/h[None, :, None]).square().sum(-1).sqrt()
    iou = pair_iou(boxes, truth_boxes)
    eligible = (distance <= 1.25) & (packet["confidence"][:, None] >= .01)
    cost = distance+.25*(1-iou)-.02*packet["confidence"].clamp_min(1e-8).log()[:, None]
    ai, bi = linear_sum_assignment(cost.masked_fill(~eligible, 10000).numpy())
    inverse = torch.full((91,), 90, dtype=torch.long)
    queries = torch.full((90,), -1, dtype=torch.long)
    matched = 0
    for q, j in zip(ai, bi):
        if not eligible[q, j]: continue
        inverse[observed[j]] = int(q); queries[q] = target["query_labels"][observed[j]]; matched += 1
    full = {k: v.clone() for k, v in target.items()}
    full["role_query"] = inverse[full["role_query"]]; full["query_labels"] = queries
    visible = (full["role_query"] < 90).any(-1)
    supervision = {k: v.clone() for k, v in full.items()}
    for k in ("classes", "boxes", "role_boxes", "role_query", "geometry_weight", "identifiable"):
        supervision[k] = supervision[k][visible]
    return supervision, full, {"gt_characters": len(observed), "matched_characters": matched,
                              "gt_scales": len(visible), "visible_scales": int(visible.sum())}


def target_dense(target):
    ids = target["role_query"]
    anchor = torch.where(ids[:, 0] < 90, ids[:, 0], ids[:, 1])
    t = {"presence": torch.zeros(90), "pair": torch.full((90,), 90, dtype=torch.long),
         "role": torch.full((90,), -1, dtype=torch.long), "class": torch.zeros(90, dtype=torch.long),
         "known": torch.zeros(90, dtype=torch.bool), "box": torch.zeros(90, 4),
         "role_box": torch.zeros(90, 2, 4), "geometry_weight": torch.zeros(90)}
    t["presence"][anchor] = 1.; t["class"][anchor] = target["classes"]
    t["known"][anchor] = target["identifiable"]; t["box"][anchor] = target["boxes"]
    t["role_box"][anchor] = target["role_boxes"]; t["geometry_weight"][anchor] = target["geometry_weight"]
    paired = (ids < 90).all(-1); t["pair"][ids[paired, 0]] = ids[paired, 1]
    for r in range(2):
        seen = ids[:, r] < 90; t["role"][ids[seen, r]] = r
    return t


def conversion_batch(samples, device):
    x = {k: torch.stack([s[0][k] for s in samples]).to(device) for k in samples[0][0]}
    dense = [target_dense(s[1]) for s in samples]
    t = {k: torch.stack([s[k] for s in dense]).to(device) for k in dense[0]}
    # Ignore ambiguous source numeric regions instead of negative hallucinated labels.
    t["ignore"] = torch.zeros_like(t["presence"], dtype=torch.bool)
    for b, (_, target) in enumerate(samples):
        if len(target["ignored_boxes"]):
            boxes = target["ignored_boxes"].to(device)
            centre = (x["boxes"][b, :, :2]+x["boxes"][b, :, 2:])/2
            t["ignore"][b] = ((centre[:, None] >= boxes[None, :, :2]) & (centre[:, None] <= boxes[None, :, 2:])).all(-1).any(-1)
    return x, t


def pair_targets(features, original_target):
    """Loss-only geometric equivalence; duplicates may match the same real word."""
    gt = original_target['role_box']
    def iou(box, truth):
        left = torch.maximum(box[:, :, None, :2], truth[:, None, :, :2])
        right = torch.minimum(box[:, :, None, 2:], truth[:, None, :, 2:])
        intersection = (right - left).clamp_min(0).prod(-1)
        area = (box[..., 2:] - box[..., :2]).clamp_min(0).prod(-1)
        target_area = (truth[..., 2:] - truth[..., :2]).clamp_min(0).prod(-1)
        return intersection / (area[:, :, None] + target_area[:, None] - intersection).clamp_min(1e-8)
    allowed = original_target['known'] & (original_target['presence'] > 0) & (original_target['role_queries'] < 90).all(-1)
    match = torch.minimum(iou(features['left_box'], gt[..., 0, :]), iou(features['right_box'], gt[..., 1, :]))
    match = match * allowed[:, None]
    best, index = match.max(-1)
    label = original_target['class'].gather(1, index)
    ignored = original_target['ignore'].gather(1, features['pair_ids'][..., 0]) | original_target['ignore'].gather(1, features['pair_ids'][..., 1])
    return dict(truth=original_target['truth'], valid=original_target['valid'], count=original_target['count'],
                pair_quality=best, labels=label, known=(best >= .3) & features['valid'] &
                (features['pair_weight'] > 0) & features['has_water'][:, None], ignore=ignored)


@torch.no_grad()
def physical_targets(features, native_boxes, samples, truth, valid):
    """Use only complete annotated rows and ignore ambiguous marked regions."""
    boxes = features["left_box"]
    n = max(1, max(len(sample["target"]["classes"]) for sample in samples))
    role_boxes = boxes.new_zeros(len(samples), n, 2, 4)
    classes = torch.zeros(len(samples), n, dtype=torch.long, device=boxes.device)
    known = torch.zeros_like(classes, dtype=torch.bool)
    ignored = torch.zeros(len(samples), 90, dtype=torch.bool, device=boxes.device)
    for b, example in enumerate(samples):
        target = example["target"]
        count = len(target["classes"])
        role_boxes[b, :count] = target["role_boxes"].to(boxes)
        classes[b, :count] = target["classes"].to(classes.device)
        known[b, :count] = ((target["role_query"] < 90).all(-1) & target["identifiable"]).to(known.device)
        if len(target["ignored_boxes"]):
            regions = target["ignored_boxes"].to(boxes)
            centre = (native_boxes[b, :, :2] + native_boxes[b, :, 2:]) / 2
            inside = ((centre[:, None] >= regions[None, :, :2]) &
                      (centre[:, None] <= regions[None, :, 2:])).all(-1)
            ignored[b] = inside.any(-1)
    return pair_targets(features, {
        "role_box": role_boxes, "role_queries": torch.where(
            known[..., None].expand(-1, -1, 2), 0, 90
        ), "known": known, "presence": known, "class": classes,
        "ignore": ignored, "truth": truth, "valid": valid, "count": known.sum(-1),
    })





def cross_entropy(logits, dense):
    return F.cross_entropy(logits.flatten(0, 1), dense["cls"].flatten(), reduction="none").reshape_as(dense["presence"])


def conversion_loss(adapter, out, dense, probabilities):
    pos, box = dense["presence"], dense["box"]
    w = (pos * .9 + .1) * (~(dense["ignore"] & (pos == 0)))

    def avg(value, weight):
        return ((value * weight).sum(-1) / weight.sum(-1).clamp_min(1)).mean()

    existence = avg(F.binary_cross_entropy_with_logits(out["quality_logits"][..., 0], pos, reduction="none"), w)
    numeric = avg(cross_entropy(adapter.value(out["latent"]), dense), dense["known"])
    box_term = 5 * (out["boxes"] - box).abs().sum(-1) + 1 - box_iou(out["boxes"], box, generalized=True)
    bbox = avg(box_term, dense["geometry_weight"])
    point = torch.stack(((box[..., 0] + box[..., 2]) / 2, box[..., 3]), -1)
    point_loss = avg(5 * (out["points"] - point).abs().sum(-1), dense["geometry_weight"])
    quality_target = box_iou(out["boxes"], box).detach() * pos
    quality = avg(F.binary_cross_entropy_with_logits(out["quality_logits"][..., 1], quality_target, reduction="none"), w)
    labels = dense["query_labels"]
    reliability = (probabilities.gather(-1, labels.clamp_min(0)[..., None]).squeeze(-1) * (labels >= 0)).detach()
    sender = sum(F.binary_cross_entropy(out[f"sender_{i}"].clamp(1e-6, 1 - 1e-6), reliability) for i in (0, 1)) / 2
    return existence + numeric + bbox + point_loss + quality + .1 * sender


def numeric_loss(out, dense):
    known = dense["known"].to(out["value_logits"])
    ce = cross_entropy(out["value_logits"], dense)
    ce = (ce * known).sum() / known.sum().clamp_min(1)
    correct = (out["value_probabilities"].gather(-1, dense["cls"][..., None]).squeeze(-1) * known).detach()
    positive = dense["presence"]
    loss = F.binary_cross_entropy_with_logits(out["numeric_trust_logits"], correct, reduction="none")
    weight = positive + .05 * (1 - positive)
    return ce + .2 * (loss * weight).sum() / weight.sum().clamp_min(1)


def objective(output, target, head):
    valid = target["valid"]
    truth = torch.where(valid, target["truth"], output["neural_m"])
    count = valid.sum().clamp_min(1)
    error = (output["means"] - truth[:, None]).abs()
    log_weight = output["log_weight"]
    risk = ((log_weight.exp() * error).sum(-1) * valid).sum() / count
    likelihood = -(torch.logsumexp(log_weight - error / .03, -1) * valid).sum() / count
    known = target["known"] & valid[:, None]
    known_count = known.sum().clamp_min(1)
    selected = output["word_means"].gather(-1, target["labels"][..., None]).squeeze(-1)
    local_error = F.smooth_l1_loss(selected, truth[:, None].expand_as(selected), reduction="none", beta=.03)
    calibration = (local_error * known).sum() / known_count
    classes = head.roles[target["labels"]]
    left = output["left"].gather(-1, classes[..., :1]).squeeze(-1)
    right = output["right"].gather(-1, classes[..., 1:]).squeeze(-1)
    glyph = (-(left * right).clamp_min(1e-12).log() * known).sum() / known_count
    eligible = ~target["ignore"] & output["valid"] & valid[:, None]
    desired = target["pair_quality"] * torch.exp(-(selected.detach() - truth[:, None]).abs() / .08)
    quality = F.binary_cross_entropy_with_logits(output["quality"], desired, reduction="none")
    quality = (quality * eligible).sum() / eligible.sum().clamp_min(1)
    prior = torch.zeros_like(output["word_means"])
    prior.scatter_(-1, target["labels"][..., None], (known * target["pair_quality"])[..., None])
    prior = prior.flatten(1)
    prior = prior / prior.sum(1, keepdim=True).clamp_min(1e-8)
    prior = torch.cat((torch.ones_like(prior[:, :1]), prior), -1)
    oracle = (prior.clamp_min(1e-30).log().masked_fill(prior == 0, -1e4) - error.detach() / .03).softmax(-1)
    choice = (-(oracle * log_weight).sum(-1) * valid).sum() / count
    regularizer = output["rate"].square().mean() + output["shift"].square().mean()
    loss = 10 * risk + .2 * likelihood + .5 * choice + 5 * calibration + .2 * quality + .2 * glyph + .005 * regularizer
    return loss, torch.stack((risk, likelihood, choice, calibration, quality, glyph))

class TrainingLoss(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.detection = VisualLoss()

    def forward(self, model, output, details, annotations, samples):
        estimate = output.get("neural_m", output["draft_m"])
        valid = torch.tensor([s["reading_valid"] for s in samples], dtype=torch.bool, device=estimate.device)
        truth = estimate.new_tensor([s["truth"] for s in samples])
        detection = self.detection(details["raw"], annotations)
        safe_truth = torch.where(valid, truth, estimate.detach())
        neural = (F.smooth_l1_loss(estimate, safe_truth, beta=.1, reduction="none") * valid).sum()
        neural = neural / valid.sum().clamp_min(1)
        if self.variant == "direct":
            return detection + 3 * neural, dict(detection=detection, neural=neural)
        packet = details["packet"]["input"]
        target = physical_targets(details["pairs"], packet["boxes"], samples, truth, valid)
        fused, parts = objective(output, target, model.head)
        cpu_packets = [{k: v[b].detach().cpu() for k, v in packet.items()} for b in range(len(samples))]
        matches = [match_supervision(p, s)[0] for p, s in zip(cpu_packets, samples, strict=True)]
        _, labels = conversion_batch(list(zip(cpu_packets, matches, strict=True)), estimate.device)
        dense = dict(labels, cls=labels["class"], query_labels=torch.stack([t["query_labels"] for t in matches]).to(estimate.device))
        scales = details["scales"]
        scale = conversion_loss(model.adapter.base, scales, dense, packet["probabilities"]) + numeric_loss(scales, dense)
        return detection + fused + 3 * neural + .5 * scale, dict(detection=detection, fused=fused, neural=neural, scale=scale)
