"""RGB letterboxing and restoration to original pixels for waterline crops."""
from pathlib import Path

import cv2
import numpy as np
import torch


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


def restore(geo, boxes, labels, scores, mask_logits):
    """Convert normalized xyxy boxes and canvas logits to original boxes and a binary water mask."""
    oh, ow = geo["original_hw"]
    rh, rw = geo["resized_hw"]
    h, w = geo["image_hw"]
    x, y = geo["offset_xy"]
    corners = np.asarray(boxes, dtype=np.float64).reshape(-1, 2)
    original = ((corners * (w, h) - (x, y)) / geo["scale_xy"]).reshape(-1, 4)
    original = np.clip(original, 0, [ow, oh, ow, oh])
    keep = (original[:, 2:] > original[:, :2]).all(1)
    mask = cv2.resize(mask_logits[y:y+rh, x:x+rw], (ow, oh), interpolation=cv2.INTER_LINEAR) > 0
    return original[keep], labels[keep], scores[keep], mask
