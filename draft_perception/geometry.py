"""RGB letterboxing and restoration to original pixels for waterline crops."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .model import WATER_ID


@dataclass
class Instances:
    """Scored queries in source-image coordinates, in their original query order."""
    boxes: np.ndarray      # K x 4, xyxy
    labels: np.ndarray     # K class IDs
    scores: np.ndarray     # K sigmoid probabilities
    masks: np.ndarray      # K x H x W, boolean
    query_ids: np.ndarray  # K original zero-based query indices

    def water_mask(self, score_thresh=0.3) -> np.ndarray:
        """Union water instances only, with an empty foreground when none pass."""
        keep = (self.labels == WATER_ID) & (self.scores >= score_thresh)
        return self.masks[keep].any(axis=0)


def preprocess_image(image_path: str | Path, image_hw):
    """Match the training canvas, including independent rounded horizontal and vertical scales."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise ValueError(f"Cannot decode {image_path}")
    h, w = bgr.shape[:2]
    height, width = image_hw
    ratio = min(width / w, height / h)
    rh, rw = max(1, round(h * ratio)), max(1, round(w * ratio))
    x, y = (width - rw) // 2, (height - rh) // 2
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    interpolation = cv2.INTER_AREA if rw < w or rh < h else cv2.INTER_LINEAR
    crop = cv2.resize(rgb, (rw, rh), interpolation=interpolation)
    canvas = torch.zeros(3, height, width, dtype=torch.float32)
    canvas[:, y:y+rh, x:x+rw] = torch.from_numpy(crop).permute(2, 0, 1).float().div_(255)
    return canvas, dict(original_hw=(h, w), image_hw=image_hw, resized_hw=(rh, rw),
                        offset_xy=(x, y), scale_xy=(rw/w, rh/h))


def restore_boxes(geo, boxes):
    """Return clipped source-image boxes and a boolean index into the input queries."""
    oh, ow = geo["original_hw"]
    h, w = geo["image_hw"]
    x, y = geo["offset_xy"]
    corners = np.asarray(boxes, dtype=np.float64).reshape(-1, 2)
    original = ((corners * (w, h) - (x, y)) / geo["scale_xy"]).reshape(-1, 4)
    original = np.clip(original, 0, [ow, oh, ow, oh])
    keep = (original[:, 2:] > original[:, :2]).all(1)
    return original[keep], keep


def _restore_mask(geo, logits):
    oh, ow = geo["original_hw"]
    rh, rw = geo["resized_hw"]
    h, w = geo["image_hw"]
    x, y = geo["offset_xy"]
    # Upsample before unpadding. An offset can be a fraction of a mask cell.
    if logits.shape != (h, w):
        logits = cv2.resize(logits, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(logits[y:y+rh, x:x+rw], (ow, oh), interpolation=cv2.INTER_LINEAR) > 0


def restore(geo, boxes, labels, scores, mask_logits):
    """Restore legacy character boxes and a single dense water prediction."""
    original, keep = restore_boxes(geo, boxes)
    return original, labels[keep], scores[keep], _restore_mask(geo, mask_logits)


def restore_instances(geo, boxes, labels, scores, mask_logits, score_thresh) -> Instances:
    """Restore each retained query independently. Never crop its mask to its box."""
    if not 0 <= score_thresh <= 1:
        raise ValueError("Expected a score threshold in [0, 1]")
    n = len(scores)
    if (boxes.shape != (n, 4) or labels.shape != (n,) or scores.shape != (n,)
            or mask_logits.ndim != 3 or len(mask_logits) != n):
        raise ValueError("Expected one xyxy box, class, score and 2D mask per query")
    original, valid = restore_boxes(geo, boxes)
    keep = scores[valid] >= score_thresh
    ids = np.flatnonzero(valid)[keep]
    masks = np.empty((len(ids), *geo["original_hw"]), dtype=bool)
    for i, query in enumerate(ids):
        masks[i] = _restore_mask(geo, mask_logits[query].astype(np.float32, copy=False))
    return Instances(original[keep], labels[ids], scores[ids], masks, ids)
