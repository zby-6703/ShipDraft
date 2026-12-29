"""Keep the original public splits and isolate the eight-character field test."""
import csv
import hashlib
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from archive.shipdraft.data import polygon_mask
from archive.shipdraft.geometry import preprocess_image, transform_boxes
from draft_perception import CLASS_NAMES as PUBLIC, IMAGE_HW as HW
from draft_perception.geometry import preprocess_image as inference_image

# Unmodified YOLO IDs. Keep the metre symbol distinct from a printed zero.
ALL = PUBLIC + ("5",)


def _pixels(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image.shape[:2], hashlib.sha256(image).hexdigest()


def _texts(root, split, path):
    def read(kind):
        p = root / kind / split / (path.stem + ".txt")
        return p.read_text(encoding="utf-8-sig").strip() if p.exists() else ""
    return read("detect_labels"), read("segment_labels")


def _depths(root, split):
    with (root / f"{split}_draft_values.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {r["filename"]: float(r["true_depth"]) if r["true_depth"].strip() else None for r in rows}
    if len(rows) != len(result) or any(v is not None and not math.isfinite(v) for v in result.values()):
        raise ValueError(f"Invalid or duplicate readings in {split}")
    return result


def scan(public: Path, hybrid: Path | None = None):
    """Audit public duplicates without changing membership. Never include the all/ mirror."""
    seen, duplicates, excluded = {}, [], []
    groups = ("test", "val", "train", "field") if hybrid else ("val", "train")
    splits = {group: [] for group in groups}
    # Scan every public image before checking field images, even those later excluded.
    for group in groups:
        field = group == "field"
        root = hybrid if field else public
        for split in (("train", "val", "test") if field else (group,)):
            depths = _depths(hybrid, split) if group in ("field", "test") else None
            for path in sorted((root / "images" / split).iterdir()):
                if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                private = "pl_" in path.name.lower()
                if field and not private:
                    continue
                if not field and private:
                    raise ValueError(f"Unexpected field image in public source: {path}")
                hw, key = _pixels(path)
                first = seen.get((hw, key))
                if first is not None:
                    if field:
                        raise ValueError(f"Overlapping field image: {first} and {path}")
                    duplicates.append(dict(name=path.name, split=split, duplicate_of=first))
                else:
                    seen[hw, key] = f"{group}/{path.name}"
                if group == "test" and _pixels(hybrid / "images" / split / path.name) != (hw, key):
                    raise ValueError(f"Cannot attach local reading to different pixels: {path}")
                det, seg = _texts(root, split, path)
                row = dict(name=path.name, split=split, hw=list(hw), pixels=key, detection=det, segment=seg,
                           truth=depths[path.name] if depths is not None else None)
                if group == "train" and not det:
                    raise ValueError(f"No detection supervision in {path}")
                _, labels, _ = annotations(row, len(ALL if field else PUBLIC))
                if field and labels is not None and ALL.index("5") in labels:
                    excluded.append(dict(name=path.name, reason="contains_digit_5"))
                    continue
                splits[group].append(row)
        if not splits[group]:
            raise ValueError(f"No images for {group}")
    return dict(splits=splits, duplicates=duplicates, excluded=excluded)


def annotations(row, classes=len(ALL)):
    h, w = row["hw"]
    labels, boxes = [], []
    for line in row["detection"].splitlines():
        c, x, y, bw, bh = map(float, line.split())
        if not c.is_integer() or not 0 <= c < classes:
            raise ValueError(f"Invalid class in {row['name']}")
        if not all(math.isfinite(v) for v in (x, y, bw, bh)):
            raise ValueError(f"Invalid box in {row['name']}")
        labels.append(int(c))
        boxes.append([(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h])
    if boxes:
        boxes = np.clip(boxes, 0, (w, h, w, h))
        if not (boxes[:, 2:] > boxes[:, :2]).all() or len(boxes) > 100:
            raise ValueError(f"Invalid boxes in {row['name']}")
        labels = np.array(labels)
    else:
        boxes = labels = None
    polygon = None
    if row["segment"]:
        c, *coords = map(float, row["segment"].split())
        polygon = np.asarray(coords).reshape(-1, 2)
        if c != 0 or len(polygon) < 3 or not np.isfinite(polygon).all() or "\n" in row["segment"]:
            raise ValueError(f"Expected one water polygon in {row['name']}")
        polygon = polygon.clip(0, 1) * (w, h)
    return boxes, labels, polygon


def original_targets(row):
    boxes, labels, polygon = annotations(row)
    mask = None
    if polygon is not None:
        mask = np.zeros(row["hw"], dtype=np.uint8)
        cv2.fillPoly(mask, [np.rint(polygon * 16).astype(np.int32)], 1, shift=4)
    return boxes, labels, mask


class Crops(torch.utils.data.Dataset):
    def __init__(self, public, hybrid, manifest, group):
        self.root = hybrid if group == "field" else public
        self.rows = manifest["splits"][group]
        self.train = group == "train"
        if self.train:
            if any("pl_" in r["name"].lower() or r["split"] != "train" for r in self.rows):
                raise ValueError("Only public training images allowed")
            self.targets = [annotations(r, len(PUBLIC)) for r in self.rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        index, view = item if self.train else (item, 0)
        row = self.rows[index]
        path = self.root / "images" / row["split"] / row["name"]
        if not self.train:
            image, geo = inference_image(path, HW)
            return image, geo, index
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(view)
            image, geo = preprocess_image(path, HW, augment=bool(view), augmentation_profile="robust")
        boxes, labels, polygon = self.targets[index]
        mask = (polygon_mask(polygon, geo) if polygon is not None else
                torch.full(HW, -1, dtype=torch.int8))
        boxes = torch.tensor(transform_boxes(boxes, geo), dtype=torch.float32)
        return image, boxes, torch.from_numpy(labels), mask


def training_batch(items):
    images, boxes, labels, masks = zip(*items)
    return (torch.stack(images), pad_sequence(boxes, batch_first=True),
            pad_sequence(labels, batch_first=True, padding_value=-1),
            torch.stack(masks), [len(item) for item in boxes])
