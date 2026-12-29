"""Local character evidence for the draft reader. The last class is background."""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shipdraft.runtime import ROOT
from shipdraft.vision import CLASS_NAMES

WEIGHTS = ROOT / "checkpoints/archive/reading_v9_glyph.pt"
BACKGROUND = len(CLASS_NAMES)


def patch(gray, box):
    """Keep extra context for jitter. Box edges are continuous image coordinates."""
    x, y, right, bottom = box
    w, h = right - x, bottom - y
    if w <= 0 or h <= 0:
        raise ValueError("Empty character")
    # The central 32x32 pixels correspond to one box.
    affine = np.array([[w/32, 0, x - 7.5*w/32 - .5], [0, h/32, y - 7.5*h/32 - .5]])
    return cv2.warpAffine(gray, affine, (48, 48), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def network():
    layers = []
    channels = 1
    for width in (24, 48, 96):
        for _ in range(2):
            layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                           nn.BatchNorm2d(width), nn.SiLU()])
            channels = width
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers, nn.Flatten(), nn.Dropout(.2), nn.Linear(96*4*4, BACKGROUND + 1))


def inputs(patches, *, augment=False):
    x = patches[:, None].float()
    if augment:
        n = len(x)
        # Independent scale, skew and position noise in normalized box coordinates.
        affine = torch.rand(n, 2, 3, device=x.device) * .4 - .2
        affine[:, 0, 0] += 1
        affine[:, 1, 1] += 1
        grid = F.affine_grid(affine * (2/3), (n, 1, 32, 32), align_corners=False)
        x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
        blur = torch.rand(n, 1, 1, 1, device=x.device)
        x = x.lerp(F.avg_pool2d(x, 5, stride=1, padding=2, count_include_pad=False), blur)
    else:
        x = x[:, :, 8:40, 8:40]
    std, mean = torch.std_mean(x, dim=(2, 3), keepdim=True)
    x = (x - mean) / std.clamp_min(4.)
    if augment:
        x += torch.randn_like(x) * torch.rand(n, 1, 1, 1, device=x.device) * .25
    return x.clamp(-3, 3)


def load_model(path: Path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(saved["classes"]) != CLASS_NAMES:
        raise ValueError("Wrong glyph classes")
    model = network()
    model.load_state_dict(saved["model"])
    return model.to(device).eval()


@torch.inference_mode()
def classify(model, gray, boxes):
    """Return all class probabilities, including the probability of an empty region."""
    if not len(boxes):
        return np.empty((0, BACKGROUND + 1), dtype=np.float32)
    patches = np.stack([patch(gray, b) for b in boxes])
    x = torch.from_numpy(patches).to(next(model.parameters()).device)
    return model(inputs(x)).softmax(-1).cpu().numpy()
