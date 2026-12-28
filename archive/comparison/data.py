"""One image manifest and one deterministic view schedule for all five networks."""
import csv
import hashlib
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from archive.shipdraft.data import polygon_mask
from archive.shipdraft.geometry import CHAR_CLASSES, INPUT_HW, preprocess_image, transform_boxes, transform_points

YOLO = ("0", "1", "2", "3", "4", "6", "8", "M", "5")


def scan(root):
    """Keep evaluation splits intact. Never train on repeated pixels or partial labels."""
    seen, splits, excluded = {}, {}, []
    for split in ("test", "val", "train"):
        with (root / f"{split}_draft_values.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        depths = {r["filename"]: float(r["true_depth"]) if r["true_depth"].strip() else None for r in rows}
        files = sorted(p for p in (root / "images" / split).iterdir() if p.suffix.lower() in (".jpg", ".png"))
        if len(rows) != len(depths) or set(depths) != {p.name for p in files}:
            raise ValueError(f"CSV and image names do not match uniquely in {split}")
        splits[split] = []
        for path in files:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Cannot read {path}")
            h, w = image.shape[:2]
            key = hashlib.sha256(image).hexdigest()
            depth = depths[path.name]
            if depth is not None and not math.isfinite(depth):
                raise ValueError(f"Invalid depth for {path}")
            row = dict(name=path.name, hw=(h, w), pixels=key, truth=depth)
            if split == "train":
                det, seg = [(root / kind / split / f"{path.stem}.txt").read_text(encoding="utf-8-sig").strip()
                            for kind in ("detect_labels", "segment_labels")]
                if key in seen or depth is None or not det or not seg:
                    excluded.append(dict(name=path.name, reason="duplicate" if key in seen else "partial",
                                         duplicate_of=seen.get(key)))
                    continue
                row.update(detection=det, segment=seg)
            elif key in seen:
                raise ValueError(f"Overlapping evaluation images: {seen[key]} and {path}")
            seen[key] = f"{split}/{path.name}"
            splits[split].append(row)
    return dict(splits=splits, excluded=excluded,
                excluded_counts=dict(Counter(row["reason"] for row in excluded)))


def annotations(row):
    h, w = row["hw"]
    boxes, glyphs = [], []
    for line in row["detection"].splitlines():
        category, x, y, bw, bh = map(float, line.split())
        if not category.is_integer() or not 0 <= category < len(YOLO):
            raise ValueError(f"Invalid class in {row['name']}")
        glyphs.append(YOLO[int(category)])
        boxes.append([(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h])
    boxes = np.clip(boxes, 0, (w, h, w, h))
    if not (boxes[:, 2:] > boxes[:, :2]).all() or len(boxes) > 90:
        raise ValueError(f"Invalid boxes in {row['name']}")
    if len(row["segment"].splitlines()) != 1:
        raise ValueError(f"Expected one water polygon in {row['name']}")
    category, *coords = map(float, row["segment"].split())
    polygon = np.array(coords).reshape(-1, 2)
    if category != 0 or len(polygon) < 3 or not np.isfinite(polygon).all():
        raise ValueError(f"Invalid polygon in {row['name']}")
    # A right-hand M denotes zero tenths. The archived readers use eight numeric glyphs.
    labels = torch.tensor([CHAR_CLASSES.index("0" if c == "M" else c) for c in glyphs])
    return boxes, glyphs, labels, polygon.clip(0, 1) * (w, h)


def paired_rows(boxes, glyphs):
    """Recover unambiguous training pairs using only annotated boxes and glyphs."""
    centers = (boxes[:, :2] + boxes[:, 2:]) * .5
    heights = boxes[:, 3] - boxes[:, 1]
    candidates = []
    for i, a in enumerate(glyphs):
        if a not in "0123456":
            continue
        for j, b in enumerate(glyphs):
            if b not in "M02468":
                continue
            dx, dy = centers[j] - centers[i]
            height = (heights[i] + heights[j]) / 2
            units = int(a) * 10 + (0 if b == "M" else int(b))
            if .15 < dx / height < 2.5 and abs(dy) < .55 * height and 2 <= units <= 60:
                candidates.append(((abs(dy) + .1 * abs(dx - height)) / height, i, j, units))
    used, pairs = set(), []
    for _, i, j, units in sorted(candidates):
        if i not in used and j not in used:
            used.update((i, j))
            pairs.append((i, j, units))
    return sorted(pairs, key=lambda p: centers[p[1], 1])


def ship_targets(row, boxes, labels, pairs):
    """PointDraft supervision uses original normalized coordinates, before letterboxing."""
    h, w = row["hw"]
    normalized = torch.tensor(boxes / (w, h, w, h), dtype=torch.float32)
    points = torch.stack((normalized[:, [0, 2]].mean(1), normalized[:, 3]), 1)
    roles = torch.tensor([[i, j] for i, j, _ in pairs], dtype=torch.long).reshape(-1, 2)
    classes = torch.tensor([u // 2 - 1 for _, _, u in pairs], dtype=torch.long)
    grouped = normalized[roles]
    combined = torch.cat((grouped[:, :, :2].amin(1), grouped[:, :, 2:].amax(1)), 1)
    unused = torch.ones(len(boxes), dtype=torch.bool)
    unused[roles.flatten()] = False
    target = dict(classes=classes, role_query=roles, role_boxes=grouped, boxes=combined,
                  geometry_weight=torch.ones(len(pairs)), identifiable=torch.ones(len(pairs), dtype=torch.bool),
                  query_labels=labels, ignored_boxes=normalized[unused])
    return dict(truth=row["truth"], reading_valid=True, aspect=math.log(w/h)/4, target=target,
                input=dict(confidence=torch.ones(len(boxes)), boxes=normalized, points=points))


def sdr_targets(boxes, pairs, geometry, mask, truth):
    from archive.Comparison_Experiment_03.model import water_crossing
    h = geometry["image_hw"][0]
    points = transform_points(np.column_stack((boxes[:, [0, 2]].mean(1), boxes[:, 3])), geometry)
    marks = np.array([[*points[j], (u % 10) // 2, u // 10,
                       (boxes[j, 3]-boxes[j, 1])*geometry["scale_xy"][1]/h]
                      for _, j, u in pairs], dtype=np.float32).reshape(-1, 5)
    crossing = water_crossing(marks[:, :2], (0., 0., 1., 1.), mask.numpy())
    return dict(geometry=dict(region=geometry["valid_region_xyxy"]), marks=marks,
                crossing=crossing, draft_m=truth, water_mask=mask)


class Crops(torch.utils.data.Dataset):
    def __init__(self, root, manifest, split, model):
        self.folder = Path(root) / "images" / split
        self.rows = manifest["splits"][split]
        self.training = split == "train"
        self.model = model
        if self.training:
            self.targets = []
            for row in self.rows:
                boxes, glyphs, labels, polygon = annotations(row)
                pairs = paired_rows(boxes, glyphs) if model in ("shipdraft", "sdrnet") else []
                sample = ship_targets(row, boxes, labels, pairs) if model == "shipdraft" else None
                self.targets.append((boxes, labels, polygon, pairs, sample))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        index, view = item if self.training else (item, 0)
        row = self.rows[index]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(view)
            image, geo = preprocess_image(self.folder / row["name"], INPUT_HW, augment=bool(view))
        if not self.training:
            return image, geo, index
        boxes, labels, polygon, pairs, sample = self.targets[index]
        mask = polygon_mask(polygon, geo)
        if self.model == "sdrnet":
            return image, sdr_targets(boxes, pairs, geo, mask, row["truth"]), None
        target = dict(geometry=geo, mask=mask, char_labels=labels,
                      char_boxes=torch.tensor(transform_boxes(boxes, geo), dtype=torch.float32))
        if sample is not None:
            points = np.column_stack((boxes[:, [0, 2]].mean(1), boxes[:, 3]))
            target["char_points"] = torch.tensor(transform_points(points, geo), dtype=torch.float32)
        return image, target, sample


def collate(items):
    images, targets, samples = zip(*items, strict=True)
    return torch.stack(images), targets, samples


def order_for(count, seed, epoch):
    rng = np.random.default_rng(seed * 10000 + epoch)
    indices = rng.permutation(count)
    views = rng.integers(1, 2**31, count) * (rng.random(count) < 2/3)
    return list(zip(indices.tolist(), views.tolist(), strict=True))
