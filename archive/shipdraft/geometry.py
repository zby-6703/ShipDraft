"""RGB letterbox and exact prediction-space coordinate conversion."""
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch

CHAR_CLASSES = ("0", "1", "2", "3", "4", "5", "6", "8")
INPUT_HW = (640, 320)


def validate_image_hw(image_hw: Sequence[int]) -> tuple[int, int]:
    if (len(image_hw) != 2 or any(isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 32 or value % 32 for value in image_hw)):
        raise ValueError("image_hw must be (height, width), each a positive multiple of 32")
    return int(image_hw[0]), int(image_hw[1])


def letterbox_geometry(original_hw: Sequence[int], image_hw: Sequence[int] = INPUT_HW,
                       *, translate: bool = False, resize_fraction: float = 1.) -> dict:
    """Map continuous original pixel coordinates to the padded canvas.

    The two actual rounded resize factors, rather than one ideal scale, are
    essential for an exact inverse. A training translation moves the complete
    image only within existing padding, preserving every target and all RGB.
    """
    if len(original_hw) != 2 or any(int(value) != value or value <= 0 for value in original_hw):
        raise ValueError("original_hw must contain positive image dimensions")
    height, width = map(int, original_hw)
    canvas_h, canvas_w = validate_image_hw(image_hw)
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


def transform_points(points: np.ndarray | torch.Tensor, geometry: dict):
    """Original [x,y] pixels -> normalized canvas points; preserves tensor device."""
    canvas_h, canvas_w = geometry["image_hw"]
    if isinstance(points, torch.Tensor):
        value = points if points.is_floating_point() else points.float()
        scale = value.new_tensor(geometry["scale_xy"])
        offset = value.new_tensor(geometry["offset_xy"])
        extent = value.new_tensor((canvas_w, canvas_h))
    else:
        value = np.asarray(points, dtype=np.float64)
        scale, offset = np.asarray(geometry["scale_xy"]), np.asarray(geometry["offset_xy"])
        extent = np.asarray((canvas_w, canvas_h))
    if value.shape[-1:] != (2,):
        raise ValueError("Points must have shape [...,2]")
    return (value * scale + offset) / extent


def inverse_points(points01: np.ndarray | torch.Tensor, geometry: dict):
    """Normalized canvas points -> original [x,y] pixels, without clipping.

    Outside-image predictions remain outside the image so evaluation can
    measure the actual error instead of hiding it through clipping.
    """
    canvas_h, canvas_w = geometry["image_hw"]
    if isinstance(points01, torch.Tensor):
        value = points01 if points01.is_floating_point() else points01.float()
        scale = value.new_tensor(geometry["scale_xy"])
        offset = value.new_tensor(geometry["offset_xy"])
        extent = value.new_tensor((canvas_w, canvas_h))
    else:
        value = np.asarray(points01, dtype=np.float64)
        scale, offset = np.asarray(geometry["scale_xy"]), np.asarray(geometry["offset_xy"])
        extent = np.asarray((canvas_w, canvas_h))
    if value.shape[-1:] != (2,):
        raise ValueError("Points must have shape [...,2]")
    return (value * extent - offset) / scale


def _color_augment(image: torch.Tensor, profile="legacy") -> torch.Tensor:
    low, span = (.9, .2) if profile == "legacy" else (.75, .5)
    brightness, contrast, saturation = (low + span * torch.rand(3)).tolist()
    luminance = (image * image.new_tensor((0.299, 0.587, 0.114))[:, None, None]).sum(0, keepdim=True)
    image = luminance + saturation * (image - luminance)
    image = luminance.mean() + contrast * (image - luminance.mean())
    image = (image * brightness).clamp_(0, 1)
    if profile == "robust":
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


def preprocess_image(image_path: str | Path, image_hw: Sequence[int] = INPUT_HW,
                     *, augment: bool = False, augmentation_profile="legacy") -> tuple[torch.Tensor, dict]:
    """Decode only the image, with the same geometry available at deployment."""
    image_path = Path(image_path)
    if augmentation_profile not in ("legacy", "robust"):
        raise ValueError("Unknown augmentation profile")
    bgr = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot decode image: {image_path}")
    height, width = bgr.shape[:2]
    fraction = float(.8 + .2 * torch.rand(())) if augment and augmentation_profile == "robust" else 1.
    geometry = letterbox_geometry((height, width), image_hw, translate=augment, resize_fraction=fraction)
    resize_h, resize_w = geometry["resized_hw"]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    interpolation = cv2.INTER_AREA if resize_w < width or resize_h < height else cv2.INTER_LINEAR
    rgb = cv2.resize(rgb, (resize_w, resize_h), interpolation=interpolation)
    crop = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().div_(255)
    if augment:
        crop = _color_augment(crop, augmentation_profile)
    canvas_h, canvas_w = geometry["image_hw"]
    left, top = geometry["offset_xy"]
    image = torch.zeros((3, canvas_h, canvas_w), dtype=torch.float32)
    image[:, top:top + resize_h, left:left + resize_w] = crop
    return image, geometry


def transform_boxes(boxes, geometry):
    corners = transform_points(np.asarray(boxes, dtype=np.float64).reshape(-1, 2, 2), geometry)
    return np.concatenate(((corners[:, 0] + corners[:, 1]) / 2, corners[:, 1] - corners[:, 0]), -1)


def _geometry_tensor(reference, geometries):
    # Keep the original Python ratio conversion for aspect, and transfer inverse
    # geometry in FP64 once for the complete batch. None of these values is GT.
    metadata = []
    ratios = []
    for geometry in geometries:
        height, width = geometry["image_hw"]
        original_height, original_width = geometry["original_hw"]
        metadata.append([width, height, *geometry["offset_xy"],
                         *geometry["scale_xy"], original_width, original_height])
        ratios.append(original_width / original_height)
    return reference.new_tensor(metadata, dtype=torch.float64), ratios


def _original_points(points, geometry):
    value = points.double()
    shape = (len(geometry),) + (1,) * (value.ndim - 2) + (2,)
    canvas = geometry[:, :2].reshape(shape)
    offset = geometry[:, 2:4].reshape(shape)
    scale = geometry[:, 4:6].reshape(shape)
    original_size = geometry[:, 6:8].reshape(shape)
    # Preserve each archived arithmetic operation and its ordering; do not
    # collapse scale/original_size or replace this with FP32 coordinates.
    value = (value * canvas - offset) / scale
    return (value / original_size).float()


def _original_boxes(boxes, geometry):
    corners = torch.stack((boxes[..., :2].double() - boxes[..., 2:].double() / 2,
                           boxes[..., :2].double() + boxes[..., 2:].double() / 2), -2)
    return _original_points(corners, geometry).flatten(-2)


def prediction_packet(prediction, features, geometries):
    """Exact-field replacement for frozen_visual_scale_bridge.prediction_packet.

    All outputs remain tensors with their original shapes/dtypes. In particular
    has_water_evidence is computed before the compatibility fallback, and
    fallback selects the maximum-confidence native water query only when every
    native water geometry is invalid. No GPU tensor is converted to Python.
    """
    batch = prediction["char_logits"].shape[0]
    if batch != len(geometries) or batch != features.shape[0] or batch == 0:
        raise ValueError("A nonempty, equally sized RGB prediction/geometry batch is required")
    geometry, ratios = _geometry_tensor(prediction["char_points"], geometries)
    raw = prediction["char_logits"].sigmoid()
    probability = raw / raw.sum(-1, keepdim=True).clamp_min(1e-8)
    confidence = raw.amax(-1)
    points = _original_points(prediction["char_points"], geometry)
    boxes = _original_boxes(prediction["char_boxes"], geometry)
    valid = ((points >= 0) & (points <= 1)).all(-1) & ((boxes[..., 2:] - boxes[..., :2]) > 0).all(-1)
    confidence = confidence * valid
    aspect = confidence.new_tensor(ratios).log() / 4
    water_points = _original_points(prediction["water_points"], geometry)
    water_boxes = _original_boxes(prediction["water_boxes"], geometry)
    # The ten-element sigmoid has architecture-specific scalar/vector tails on
    # CPU. Preserve its archived per-image kernel shape for bit-exact packets;
    # this launches no scalar reads and leaves geometry/fallback fully batched.
    water_confidence = torch.stack([prediction["water_logits"][b].sigmoid().flatten()
                                    for b in range(batch)])
    if water_confidence.shape[1] != 10:
        raise ValueError("The archived v2 contract has exactly ten water queries")
    good = (((water_points >= 0) & (water_points <= 1)).all(-1) &
            ((water_boxes[..., 2:] - water_boxes[..., :2]) > 0).all(-1))
    evidence = (good & (water_confidence >= .05)).any(-1)
    fallback = torch.arange(10, device=water_confidence.device)[None] == water_confidence.argmax(-1)[:, None]
    good = good | ((~good.any(-1))[:, None] & fallback)
    water_weight = water_confidence * good
    water = confidence.new_zeros(batch, 10, 91)
    water[..., 82:88] = torch.cat((water_points,
                                  (water_boxes[..., :2] + water_boxes[..., 2:]) / 2,
                                  water_boxes[..., 2:] - water_boxes[..., :2]), -1)
    water[..., 89] = 1.
    water[..., 90] = aspect[:, None]
    return {"input": {"probabilities": probability, "confidence": confidence,
                       "points": points, "boxes": boxes},
            "visual_features": features[:, :90], "water": water,
            "water_padding": ~good, "water_weight": water_weight, "aspect": aspect,
            "has_water_evidence": evidence.to(device=features.device),
            "baseline_m": prediction.get("draft_m")}
