"""Paired LabelMe images and annotations for public training and held-out tests."""
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .geometry import preprocess_image, transform_boxes
from .runtime import DATA
from .vision import CLASS_NAMES, INSTANCE_QUERIES, WATER_ID

FOLDERS = {"train": "MLT-VDR/train", "val": "MLT-VDR/val", "test": "MLT-VDR/test", "field": "PLC/test"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def read_labelme(image: Path):
    """Read original pixel coordinates, validating the image pair before use."""
    path = image.with_suffix(".json")
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    pixels = cv2.imread(str(image))
    if pixels is None or doc["imagePath"] != image.name:
        raise ValueError(f"Invalid image pair for {path}")
    h, w = pixels.shape[:2]
    if (doc["imageHeight"], doc["imageWidth"]) != (h, w):
        raise ValueError(f"Image dimensions disagree with {path}")
    depth = doc["draft depth"]
    if depth is not None and (type(depth) not in (float, int) or not math.isfinite(depth)):
        raise ValueError(f"Expected a numeric or null draft depth in {path}")

    boxes, labels, polygon = [], [], None
    for shape in doc["shapes"]:
        label, kind = shape["label"], shape["shape_type"]
        points = np.asarray(shape["points"], dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError(f"Invalid coordinates in {path}")
        points = np.clip(points, 0, (w, h))
        if kind == "rectangle" and label in CLASS_NAMES and len(points) == 2:
            lo, hi = points.min(0), points.max(0)
            if not (hi > lo).all():
                raise ValueError(f"Empty character box in {path}")
            labels.append(CLASS_NAMES.index(label))
            boxes.append([*lo.tolist(), *hi.tolist()])
        elif label == "water" and kind == "polygon" and len(points) >= 3 and polygon is None:
            polygon = points.tolist()
        else:
            raise ValueError(f"Unexpected {kind} for {label!r} in {path}")
    return dict(name=image.name, hw=[h, w], pixels=hashlib.sha256(pixels).hexdigest(),
                boxes=boxes, labels=labels, polygon=polygon, truth=depth,
                source_split=doc.get("source_split"))


def split_folder(root, group):
    """The reviewed PLC pairs live directly in PLC/. Keep legacy PLC/test/ readable."""
    folder = Path(root) / FOLDERS[group]
    if group == "field" and folder.parent.is_dir():
        if any(p.suffix.lower() in IMAGE_EXTENSIONS for p in folder.parent.iterdir()):
            if folder.is_dir() and any(p.suffix.lower() in IMAGE_EXTENSIONS for p in folder.iterdir()):
                raise ValueError("Found images in both PLC/ and PLC/test/")
            return folder.parent
    return folder


def load_split(root, group):
    folder = split_folder(root, group)
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    stems = {p.stem for p in images}
    if not images or len(stems) != len(images) or stems != {p.stem for p in folder.glob("*.json")}:
        raise ValueError(f"Expected one image and one same-stem JSON per sample in {folder}")
    rows = []
    for path in images:
        if group != "field" and "pl_" in path.name.lower():
            raise ValueError(f"Private image in the public dataset: {path}")
        row = read_labelme(path)
        if group == "train" and (not row["boxes"] or len(row["boxes"]) + int(row["polygon"] is not None) > INSTANCE_QUERIES):
            raise ValueError(f"Missing character boxes or too many instances in {path}")
        rows.append(row)
    if group == "field":
        order = {"train": 0, "val": 1, "test": 2}
        rows.sort(key=lambda r: order.get(r["source_split"], 3))
    return rows


def scan(root=DATA, *, include_tests=False):
    """Keep every public sample. The visual training manifest contains no depth targets."""
    groups = ("test", "val", "train", "field") if include_tests else ("val", "train")
    splits, seen, duplicates = {}, {}, []
    for group in groups:
        splits[group] = load_split(root, group)
        for row in splits[group]:
            if group in ("train", "val"):
                row["truth"] = None
            key = (*row["hw"], row["pixels"])
            if key in seen:
                if group == "field":
                    raise ValueError(f"Overlapping field image: {seen[key]} and {row['name']}")
                duplicates.append(dict(name=row["name"], split=group, duplicate_of=seen[key]))
            else:
                seen[key] = f"{group}/{row['name']}"
    return dict(splits=splits, duplicates=duplicates)


def annotations(row):
    boxes = np.asarray(row["boxes"], dtype=float) if row["boxes"] else None
    labels = np.asarray(row["labels"], dtype=np.int64) if row["labels"] else None
    polygon = np.asarray(row["polygon"], dtype=float) if row["polygon"] is not None else None
    return boxes, labels, polygon


def polygon_mask(polygon, geo):
    """Rasterize within the resized region, keeping padded pixels out of the loss."""
    height, width = geo["image_hw"]
    left, top = geo["offset_xy"]
    rh, rw = geo["resized_hw"]
    region = np.zeros((rh, rw), dtype=np.uint8)
    pixels = polygon * geo["scale_xy"]
    cv2.fillPoly(region, [np.rint(pixels * 16).astype(np.int32)], 1, shift=4)
    mask = np.full((height, width), -1, dtype=np.int8)
    mask[top:top+rh, left:left+rw] = region
    return mask


def original_targets(row):
    boxes, labels, polygon = annotations(row)
    mask = None
    if polygon is not None:
        mask = np.zeros(row["hw"], dtype=np.uint8)
        cv2.fillPoly(mask, [np.rint(polygon * 16).astype(np.int32)], 1, shift=4)
    return boxes, labels, mask


def _instance_targets(boxes, labels, polygon, geo):
    """Fill each character rectangle independently, even when rectangles overlap."""
    height, width = geo["image_hw"]
    left, top = geo["offset_xy"]
    rh, rw = geo["resized_hw"]
    count = len(labels) + int(polygon is not None)
    masks = np.full((count, height, width), -1, dtype=np.int8)
    region = masks[:, top:top + rh, left:left + rw]
    region.fill(0)
    # The annotation corners are in unpadded original pixels. Cover the full
    # continuous rectangle with half-open integer slices in the resized crop.
    start = np.floor(boxes[:, :2] * geo["scale_xy"]).astype(int)
    end = np.ceil(boxes[:, 2:] * geo["scale_xy"]).astype(int)
    for i, ((x1, y1), (x2, y2)) in enumerate(zip(start, end)):
        region[i, y1:y2, x1:x2] = 1

    targets = transform_boxes(boxes, geo)
    if polygon is not None:
        masks[-1] = polygon_mask(polygon, geo)
        x, y, w, h = cv2.boundingRect((masks[-1] == 1).astype(np.uint8))
        if not w or not h:
            raise ValueError("Empty water polygon after resizing")
        water_box = [(x + w / 2) / width, (y + h / 2) / height, w / width, h / height]
        targets = np.vstack((targets, water_box))
        labels = np.append(labels, WATER_ID)
    return torch.as_tensor(targets, dtype=torch.float32), torch.from_numpy(labels), torch.from_numpy(masks)


class Crops(torch.utils.data.Dataset):
    def __init__(self, root, manifest, group):
        self.folder = split_folder(root, group)
        self.m_as_zero = group == "field" and self.folder == Path(root) / "PLC"
        self.rows = manifest["splits"][group]
        self.train = group == "train"
        if self.train:
            self.targets = [annotations(r) for r in self.rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        index, view = item if self.train else (item, 0)
        path = self.folder / self.rows[index]["name"]
        if not self.train:
            image, geo = preprocess_image(path)
            return image, geo, index
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(view)
            image, geo = preprocess_image(path, augment=bool(view))
        return image, *_instance_targets(*self.targets[index], geo)


def training_batch(items):
    images, boxes, labels, masks = zip(*items)
    return (torch.stack(images), pad_sequence(boxes, batch_first=True),
            pad_sequence(labels, batch_first=True, padding_value=-1),
            pad_sequence(masks, batch_first=True, padding_value=-1),
            [len(item) for item in boxes])


def order_for(count, seed, epoch):
    """Reproduce the same sample and augmentation order across resumed runs."""
    rng = np.random.default_rng(seed * 10000 + epoch)
    indices = rng.permutation(count)
    views = rng.integers(1, 2**31, count) * (rng.random(count) < 2/3)
    return list(zip(indices.tolist(), views.tolist(), strict=True))
