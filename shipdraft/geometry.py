"""RGB letterboxing and restoration to original pixels for waterline crops."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .vision import IMAGE_HW, WATER_ID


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


def letterbox_geometry(original_hw, image_hw=IMAGE_HW,
                       *, translate: bool = False, resize_fraction: float = 1.) -> dict:
    """Map continuous original pixel coordinates to the padded canvas.

    The two actual rounded resize factors, rather than one ideal scale, are
    essential for an exact inverse. A training translation moves the complete
    image only within existing padding, preserving every target and all RGB.
    """
    if len(original_hw) != 2 or any(int(value) != value or value <= 0 for value in original_hw):
        raise ValueError("original_hw must contain positive image dimensions")
    height, width = map(int, original_hw)
    canvas_h, canvas_w = image_hw
    if not 0 < resize_fraction <= 1:
        raise ValueError("Resize fraction must lie in (0,1]")
    scale = min(canvas_w / width, canvas_h / height) * resize_fraction
    resize_w = max(1, min(canvas_w, round(width * scale)))
    resize_h = max(1, min(canvas_h, round(height * scale)))
    left, top = (canvas_w - resize_w) // 2, (canvas_h - resize_h) // 2
    if translate:
        for axis in (0, 1):
            extent, resized, offset = ((canvas_w, resize_w, left) if axis == 0
                                        else (canvas_h, resize_h, top))
            amplitude = max(1, round(extent * 0.02))
            low, high = max(-offset, -amplitude), min(extent - resized - offset, amplitude)
            shift = int(torch.randint(low, high + 1, ()).item())
            if axis == 0:
                left += shift
            else:
                top += shift
    return {
        "original_hw": (height, width), "image_hw": (canvas_h, canvas_w),
        "resized_hw": (resize_h, resize_w),
        "scale_xy": (resize_w / width, resize_h / height),
        "offset_xy": (left, top),
        "valid_region_xyxy": (left / canvas_w, top / canvas_h,
                              (left + resize_w) / canvas_w, (top + resize_h) / canvas_h),
    }


def _color_augment(image: torch.Tensor) -> torch.Tensor:
    low, span = (.75, .5)
    brightness, contrast, saturation = (low + span * torch.rand(3)).tolist()
    luminance = (image * image.new_tensor((0.299, 0.587, 0.114))[:, None, None]).sum(0, keepdim=True)
    image = luminance + saturation * (image - luminance)
    image = luminance.mean() + contrast * (image - luminance.mean())
    image = (image * brightness).clamp_(0, 1)

    if torch.rand(()) < .08:
        image = (image * image.new_tensor((.299, .587, .114))[:, None, None]).sum(0, keepdim=True).expand_as(image).clone()
    if torch.rand(()) < .15 and min(image.shape[-2:]) >= 3:
        kernel = image.new_tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16
        image = torch.nn.functional.conv2d(
            torch.nn.functional.pad(image[None], (1, 1, 1, 1), mode="reflect"),
            kernel[None, None].expand(3, 1, 3, 3), groups=3)[0]
    if torch.rand(()) < .25:
        image = (image + .01 * torch.randn_like(image)).clamp_(0, 1)
    return image


def preprocess_image(image_path: str | Path, image_hw=IMAGE_HW, *, augment=False):
    """Use identical letterboxing for training and inference."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise ValueError(f"Cannot decode image: {image_path}")
    height, width = bgr.shape[:2]
    fraction = float(.8 + .2 * torch.rand(())) if augment else 1.
    geometry = letterbox_geometry((height, width), image_hw, translate=augment, resize_fraction=fraction)
    resize_h, resize_w = geometry["resized_hw"]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    interpolation = cv2.INTER_AREA if resize_w < width or resize_h < height else cv2.INTER_LINEAR
    rgb = cv2.resize(rgb, (resize_w, resize_h), interpolation=interpolation)
    crop = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().div_(255)
    if augment:
        crop = _color_augment(crop)
    canvas_h, canvas_w = geometry["image_hw"]
    left, top = geometry["offset_xy"]
    image = torch.zeros((3, canvas_h, canvas_w), dtype=torch.float32)
    image[:, top:top + resize_h, left:left + resize_w] = crop
    return image, geometry


def transform_boxes(boxes, geometry):
    """Convert original pixel xyxy boxes to normalized canvas cxcywh."""
    h, w = geometry["image_hw"]
    corners = np.asarray(boxes, dtype=np.float64).reshape(-1, 2, 2)
    corners = (corners * geometry["scale_xy"] + geometry["offset_xy"]) / (w, h)
    return np.concatenate(((corners[:, 0] + corners[:, 1]) / 2, corners[:, 1] - corners[:, 0]), -1)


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
