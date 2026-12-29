"""Common DETR matching, box and water losses."""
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
def _match(logits, boxes, targets, labels, counts):
    """Transfer all layers' assignment costs in one CPU synchronization."""
    p = logits.sigmoid()
    pos = -.25 * (1 - p).square() * (p + 1e-8).log()
    neg = -.75 * p.square() * (1 - p + 1e-8).log()
    classes = (pos - neg).gather(2, labels.clamp_min(0)[:, None].expand(-1, p.shape[1], -1))
    cost = (2 * classes + 5 * torch.cdist(boxes, targets, p=1)
            - 2 * _giou(boxes[:, :, None], targets[:, None]))
    costs = cost.cpu().numpy()
    matched = []
    for i, (item, n) in enumerate(zip(costs, counts, strict=True)):
        query, gold = linear_sum_assignment(item[:, :n])
        matched.append(np.stack((np.full_like(query, i), query, gold)))
    return torch.as_tensor(np.concatenate(matched, axis=1), device=boxes.device).unbind()


def detection_loss(output, targets, labels, counts):
    layers = [output, *output["aux_outputs"]]
    logits = torch.cat([o["pred_logits"] for o in layers]).float()
    boxes = torch.cat([o["pred_boxes"] for o in layers]).float()
    targets = targets.repeat(len(layers), 1, 1)
    labels = labels.repeat(len(layers), 1)
    batch, query, gold = _match(logits, boxes, targets, labels, counts * len(layers))
    onehot = torch.zeros_like(logits)
    onehot[batch, query, labels[batch, gold]] = 1
    cls = sigmoid_focal_loss(logits, onehot, reduction="sum") / len(batch)
    pred, gt = boxes[batch, query], targets[batch, gold]
    return 2 * cls + 5 * (pred - gt).abs().sum(-1).mean() + 2 * (1 - _giou(pred, gt)).mean()


def water_loss(logits, masks):
    logits = logits.float()
    valid = masks >= 0
    gt = masks.float().clamp_min(0)
    bce = F.binary_cross_entropy_with_logits(logits, gt, reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp_min(1)
    prob = logits.sigmoid() * valid
    dice = 1 - (2 * (prob * gt).sum((1, 2)) + 1) / ((prob + gt).sum((1, 2)) + 1)
    return bce + dice.sum() / valid.any((1, 2)).sum().clamp_min(1)
