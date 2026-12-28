"""Read the exported ShipDraft crops, aligned labels and original RGB views."""
from pathlib import Path
from hashlib import file_digest

import cv2
import numpy as np
import torch

from .geometry import CHAR_CLASSES, preprocess_image, transform_boxes, transform_points


def polygon_mask(polygon, geometry):
    height, width = geometry["image_hw"]
    left, top = geometry["offset_xy"]
    resized_h, resized_w = geometry["resized_hw"]
    pixels = transform_points(polygon, geometry) * [width, height] - [left, top]
    region = np.zeros((resized_h, resized_w), dtype=np.uint8)
    cv2.fillPoly(region, [np.rint(pixels * 16).astype(np.int32)], 1, shift=4)
    mask = np.full((height, width), -1, dtype=np.int8)
    mask[top:top+resized_h, left:left+resized_w] = region
    return torch.from_numpy(mask)


class Scenes:
    def __init__(self, data, split):
        self.root = Path(data)
        self.split = split
        self.samples = torch.load(self.root/f"{split}.pt", map_location="cpu", weights_only=True)
        self.images = [self.root/"images"/row["image"] for row in self.samples]

    def __len__(self):
        return len(self.samples)

    def verify_images(self):
        for file, row in zip(self.images, self.samples, strict=True):
            with file.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != row["image_sha256"]:
                    raise ValueError(f"Changed image: {file}")

    def get(self, index, view=0):
        row = self.samples[index]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(6100000 + view*10000 + index)
            image, geo = preprocess_image(self.images[index], augment=view > 0)
        chars = [char for char in row["chars"] if char["label"] in CHAR_CLASSES]
        target = dict(geometry=geo, char_labels=torch.tensor([CHAR_CLASSES.index(char["label"]) for char in chars]),
                      char_points=torch.tensor(transform_points(np.array([c["point_xy"] for c in chars]), geo),
                                               dtype=torch.float32),
                      char_boxes=torch.tensor(transform_boxes([c["bbox_xyxy"] for c in chars], geo), dtype=torch.float32),
                      mask=polygon_mask(np.array(row["water_polygon"]), geo))
        return image, target, row

    def batch(self, indices, device, views=None):
        if views is None:
            views = [0] * len(indices)
        rows = [self.get(int(i), int(v)) for i, v in zip(indices, views, strict=True)]
        return torch.stack([r[0] for r in rows]).to(device), [r[1] for r in rows], [r[2] for r in rows]
