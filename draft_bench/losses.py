"""DETR assignment and losses for detection, semantic and instance masks."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F
from torchvision.ops import box_convert, sigmoid_focal_loss


def _giou(a, b):
    """GIoU for broadcast-compatible cxcywh tensors."""
    a, b = (box_convert(t, "cxcywh", "xyxy") for t in (a, b))
    al, ar = a.chunk(2, -1)
    bl, br = b.chunk(2, -1)
    intersection = (torch.minimum(ar, br) - torch.maximum(al, bl)).clamp_min(0).prod(-1)
    union = (ar - al).prod(-1) + (br - bl).prod(-1) - intersection
    outer = (torch.maximum(ar, br) - torch.minimum(al, bl)).prod(-1)
    return intersection / union.clamp_min(1e-8) - 1 + union / outer.clamp_min(1e-8)


@torch.no_grad()
def _match(logits, boxes, targets, labels, counts, widths=None, mask_cost=None):
    """Transfer all layers' assignment costs in one CPU synchronization."""
    p = logits.sigmoid()
    pos = -.25 * (1 - p).square() * (p + 1e-8).log()
    neg = -.75 * p.square() * (1 - p + 1e-8).log()
    classes = (pos - neg).gather(2, labels.clamp_min(0)[:, None].expand(-1, p.shape[1], -1))
    cost = (2 * classes + 5 * torch.cdist(boxes, targets, p=1)
            - 2 * _giou(boxes[:, :, None], targets[:, None]))
    if mask_cost is not None:
        cost[:, :mask_cost.shape[1]] += mask_cost
    costs = cost.cpu().numpy()
    matched = []
    start = 0
    for width in widths or [logits.shape[1]]:
        for i, (item, n) in enumerate(zip(costs, counts, strict=True)):
            query, gold = linear_sum_assignment(item[start:start + width, :n])
            matched.append(np.stack((np.full_like(query, i), query + start, gold)))
        start += width
    return torch.as_tensor(np.concatenate(matched, axis=1), device=boxes.device).unbind()


def _detection(layers, targets, labels, counts, mask_cost=None):
    # Concatenating queries keeps the encoder usable on grids smaller than the query count.
    widths = [o["pred_logits"].shape[1] for o in layers]
    logits = torch.cat([o["pred_logits"] for o in layers], dim=1).float()
    boxes = torch.cat([o["pred_boxes"] for o in layers], dim=1).float()
    batch, query, gold = _match(logits, boxes, targets, labels, counts, widths, mask_cost)
    onehot = torch.zeros_like(logits)
    onehot[batch, query, labels[batch, gold]] = 1
    cls = sigmoid_focal_loss(logits, onehot, reduction="sum")
    pred, gt = boxes[batch, query], targets[batch, gold]
    loss = 2 * cls + 5 * (pred - gt).abs().sum() + 2 * (1 - _giou(pred, gt)).sum()
    return loss / (len(batch) or len(layers)), (batch, query, gold)


def detection_loss(output, targets, labels, counts):
    return _detection([output, *output["aux_outputs"]], targets, labels, counts)[0]


def _mask_targets(masks, size):
    """Preserve partial cells, including foreground smaller than one output pixel."""
    if not masks.shape[1]:
        empty = masks.new_empty((*masks.shape[:2], size[0] * size[1]), dtype=torch.float32)
        return empty, empty

    def pool(binary):
        return F.adaptive_avg_pool2d(binary.float(), size).flatten(2)

    return pool(masks > 0), pool(masks >= 0)


@torch.no_grad()
def _mask_cost(logits, foreground, valid):
    """Pairwise BCE + Dice via dot products, without a [B, Q, N, pixels] tensor."""
    x = logits.flatten(2).float()
    v, y = valid.transpose(1, 2), foreground.transpose(1, 2)
    bce = (F.softplus(-x) @ y + F.softplus(x) @ (v - y)) / v.sum(1, keepdim=True).clamp_min(1e-6)
    p = x.sigmoid()
    dice = 1 - (2 * (p @ y) + 1) / (p @ v + y.sum(1, keepdim=True) + 1)
    return bce + dice


def instance_loss(output, targets, labels, masks, counts):
    """Match each layer independently. The encoder contributes classes and boxes only."""
    layers = [output, *output["aux_outputs"]]
    decoded = [o for o in layers if "pred_masks" in o]
    encoder = [o for o in layers if "pred_masks" not in o]
    foreground, valid = _mask_targets(masks, output["pred_masks"].shape[-2:])
    cost = torch.cat([_mask_cost(o["pred_masks"], foreground, valid) for o in decoded], dim=1)
    det, matched = _detection(decoded + encoder, targets, labels, counts, cost)

    # Assignment is layer-major. Only matched decoder queries receive mask gradients.
    n = sum(min(count, o["pred_masks"].shape[1]) for o in decoded for count in counts)
    batch, query, gold = (index[:n] for index in matched)
    logits = torch.cat([o["pred_masks"].flatten(2) for o in decoded], dim=1)
    x = logits[batch, query].float()
    y, v = foreground[batch, gold], valid[batch, gold]
    area = v.sum(1)
    bce = F.binary_cross_entropy_with_logits(x, y / v.clamp_min(1e-6), weight=v, reduction="none")
    p = x.sigmoid()
    dice = 1 - (2 * (p * y).sum(1) + 1) / ((p * v).sum(1) + y.sum(1) + 1)
    loss = bce.sum(1) / area.clamp_min(1e-6) + dice
    return det, loss.sum() / (area > 0).sum().clamp_min(1)


def water_loss(logits, masks):
    logits = logits.float()
    valid = masks >= 0
    gt = masks.float().clamp_min(0)
    bce = F.binary_cross_entropy_with_logits(logits, gt, reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp_min(1)
    prob = logits.sigmoid() * valid
    dice = 1 - (2 * (prob * gt).sum((1, 2)) + 1) / ((prob + gt).sum((1, 2)) + 1)
    return bce + dice.sum() / valid.any((1, 2)).sum().clamp_min(1)
