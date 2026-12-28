"""Historical SDRNet network, dataset, geometric reader and training objectives.

Construct SDRNet or use python archive/Comparison_Experiment_03/train.py --help.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18
from torchvision.ops import roi_align

from ..common import core, data, read_json

IMAGE_HW = core.IMAGE_HW

MARKS = ("0", "2", "4", "6", "8")
ROI_HW = (48, 32)


def conv(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU())


def resize(x, size):
    return F.interpolate(x, size, mode="bilinear", align_corners=False)


def hr_stage(features, transitions, blocks):
    return blocks([operation(features[-1]) if not isinstance(operation, nn.Identity) else features[i]
                   for i, operation in enumerate(transitions)])


def rois(windows, height, width):
    indices = torch.arange(len(windows), device=windows.device, dtype=windows.dtype)[:, None]
    return torch.cat((indices, windows * windows.new_tensor((width, height, width, height))), dim=1)


class SDRNet(nn.Module):
    def __init__(self, vision_init=None, ocr_init=None):
        super().__init__()
        import timm
        hrnet = timm.create_model("hrnet_w18_small")
        if vision_init is not None:
            hrnet.load_state_dict(torch.load(vision_init, map_location="cpu", weights_only=True))
        self.stem = nn.Sequential(hrnet.conv1, hrnet.bn1, hrnet.act1, hrnet.conv2, hrnet.bn2,
                                  hrnet.act2, hrnet.layer1)
        self.transition1, self.stage2 = hrnet.transition1, hrnet.stage2
        self.transition2, self.stage3 = hrnet.transition2, hrnet.stage3
        self.transition3, self.stage4 = hrnet.transition3, hrnet.stage4
        self.fuse = conv(16 + 32 + 64, 48)
        self.heat_low = nn.Conv2d(48, len(MARKS) * 2, 1)
        self.heat_refine = nn.Sequential(nn.ConvTranspose2d(48, 48, 4, 2, 1), conv(48, 48), conv(48, 48))
        self.heat_high = nn.Conv2d(48, len(MARKS) * 2, 1)
        for head in (self.heat_low, self.heat_high):
            with torch.no_grad():
                head.bias[:len(MARKS)].fill_(-2.)
        self.mask_fuse = conv(16 + 32 + 64 + 128, 32)
        self.mask_coarse = nn.Conv2d(32, 1, 1)
        self.mask_points = nn.Sequential(nn.Conv1d(33, 32, 1), nn.ReLU(), nn.Conv1d(32, 1, 1))
        ocr = resnet18()
        if ocr_init is not None:
            ocr.load_state_dict(torch.load(ocr_init, map_location="cpu", weights_only=True))
        self.text_encoder = nn.Sequential(ocr.conv1, ocr.bn1, ocr.relu, ocr.maxpool, ocr.layer1, ocr.layer2)
        self.text_position = nn.Parameter(torch.zeros(1, 128, 8, 12))
        self.text_attention = nn.Conv2d(128, 1, 1)
        self.text_classifier = nn.Linear(128, 21)
        widths = (5, 256, 256, 256, 256, 256)
        self.residual = nn.Sequential(*(module for a, b in zip(widths[:-1], widths[1:], strict=True)
                                        for module in (nn.Linear(a, b), nn.LayerNorm(b), nn.ReLU())),
                                      nn.Linear(256, 1), nn.Sigmoid())

    def shared(self, images):
        x = self.stem(images)
        level2 = self.stage2([transition(x) for transition in self.transition1])
        return hr_stage(level2, self.transition2, self.stage3)

    def heatmaps(self, features):
        size = features[0].shape[-2:]
        fused = self.fuse(torch.cat((features[0], *(resize(x, size) for x in features[1:])), dim=1))
        return self.heat_low(fused), self.heat_high(self.heat_refine(fused))

    def mask_features(self, features):
        high = hr_stage(features, self.transition3, self.stage4)
        size = high[0].shape[-2:]
        return self.mask_fuse(torch.cat((high[0], *(resize(x, size) for x in high[1:])), dim=1))

    def segment(self, features, windows, *, truth=None):
        cropped = roi_align(features, rois(windows, *features.shape[-2:]), ROI_HW,
                            spatial_scale=1., sampling_ratio=2, aligned=True)
        coarse = self.mask_coarse(F.adaptive_avg_pool2d(cropped, (6, 4)))
        dense = resize(coarse, ROI_HW)
        if truth is not None:
            target = roi_align(truth[:, None], rois(windows, *truth.shape[-2:]), ROI_HW,
                               spatial_scale=1., sampling_ratio=1, aligned=True)
        else:
            target = None
        logits = dense.flatten(2)
        uncertainty = -logits[:, 0].abs()
        if target is not None:
            uncertainty = uncertainty.masked_fill(target[:, 0].flatten(1) < 0, -torch.inf)
        indices = uncertainty.topk(ROI_HW[0] * ROI_HW[1] // 3, dim=1).indices[:, None]
        fine = cropped.flatten(2).gather(2, indices.expand(-1, cropped.shape[1], -1))
        rough = logits.gather(2, indices)
        refined = self.mask_points(torch.cat((fine, rough), dim=1))
        output = logits.scatter(2, indices, refined).reshape_as(dense)
        return output, target, dense

    def recognize(self, images, boxes, owners):
        h, w = images.shape[-2:]
        patches = roi_align(images, torch.cat((owners[:, None].to(boxes),
                                             boxes * boxes.new_tensor((w, h, w, h))), dim=1),
                            (32, 48), spatial_scale=1., sampling_ratio=2, aligned=True)
        f = self.text_encoder(patches)
        f = f + resize(self.text_position, f.shape[-2:])
        weights = self.text_attention(f).flatten(2).softmax(-1)
        return self.text_classifier((f.flatten(2) * weights).sum(-1))

    def read(self, images, regions):
        features = self.shared(images)
        lo, hi = self.heatmaps(features)
        maps = .5 * (resize(lo, hi.shape[-2:]) + hi)
        marks = decode_marks(maps, regions)
        windows = images.new_tensor([roi_window(row[:, :2], region)
                                     for row, region in zip(marks, regions, strict=True)])
        wet, _, _ = self.segment(self.mask_features(features), windows)
        wet = wet[:, 0].sigmoid().cpu().numpy()
        boxes, owners, anchors = [], [], []
        geometry = []
        for i, (row, region, window, mask) in enumerate(zip(marks, regions, windows.cpu().tolist(), wet, strict=True)):
            point = water_crossing(row[:, :2], window, mask)
            g = distances(row[:, :2], point)
            geometry.append(g)
            if g is None:
                continue
            _, projected, _, step = g
            for j, (x, y, label, confidence) in enumerate(row):
                if label == 0:
                    boxes.append(ocr_box(x, y, .5 * step, region))
                    owners.append(i)
                    anchors.append((projected[j], confidence))
        summary = [dict(draft_m=None, status="geometry_missing" if g is None else "integer_missing")
                   for g in geometry]
        if boxes:
            text = self.recognize(images, images.new_tensor(boxes), torch.tensor(owners, device=images.device))
            text_conf, integer = text.softmax(-1).max(-1)
            support = {}
            for owner, anchor, num, confidence in zip(owners, anchors, integer.tolist(), text_conf.tolist(), strict=True):
                d, projection, nearest, step = geometry[owner]
                approx = (projection[nearest] - anchor[0]) / step
                nearest_class = int(marks[owner][nearest, 2])
                steps = -nearest_class + 5 * round((approx + nearest_class) / 5)
                level = num - .2 * steps
                joint = confidence * anchor[1] / (1 + abs(steps - approx))
                if owner not in support or joint > support[owner][1]:
                    support[owner] = (level, joint)
            differences = .2 * self.residual(images.new_tensor([geometry[i][0] for i in support])).flatten()
            for i, delta in zip(support, differences.tolist(), strict=True):
                summary[i] = dict(draft_m=support[i][0] - delta, status="ok")
        return summary, marks, wet, windows.cpu().numpy()


def roi_window(points, region):
    left, top, right, bottom = region
    if len(points):
        x, y = points[np.argmax(points[:, 1])]
        delta_x = .38 * (right - left)
        delta_y = .37 * (bottom - top)
        return [max(left, x - delta_x), max(top, y - delta_y), min(right, x + delta_x), min(bottom, y + delta_y)]
    return list(region)


def ocr_box(x, y, height, region):
    left, top, right, bottom = region
    # The width and height use the pixel aspect ratio of the input canvas.
    dx = height * IMAGE_HW[0] / IMAGE_HW[1]
    return [max(left, x - 2 * dx), max(top, y - .8 * height),
            min(right, max(left + .001, x + .1 * dx)), min(bottom, max(top + .001, y + .3 * height))]


def decode_marks(logits, regions, threshold=.20):
    heatmaps, tags = logits.split(len(MARKS), dim=1)
    heatmaps = heatmaps.sigmoid()
    heatmaps = heatmaps * (heatmaps == F.max_pool2d(heatmaps, 9, 1, 4))
    h, w = heatmaps.shape[-2:]
    scores, cells = heatmaps.flatten(2).topk(24, dim=-1)
    embedding = tags.flatten(2).gather(-1, cells)
    x, y = (cells % w + .5) / w, (cells // w + .5) / h
    labels = torch.arange(len(MARKS), device=logits.device)[None, :, None].expand_as(scores)
    packed = torch.stack((x, y, labels, scores, embedding), dim=-1).cpu().numpy().reshape(len(heatmaps), -1, 5)
    outputs = []
    for rows, (left, top, right, bottom) in zip(packed, regions, strict=True):
        x, y, _, scores, embedding = rows.T
        valid = (scores >= threshold) & (x >= left) & (x <= right) & (y >= top) & (y <= bottom)
        rows = rows[valid]
        if len(rows):
            anchor = rows[np.argmax(rows[:, 3])]
            rows = rows[np.abs(rows[:, 4] - anchor[4]) <= 1.]
            filtered = []
            for row in sorted(rows, key=lambda r: -r[3]):
                if all(abs(row[1] - p[1]) > .008 for p in filtered):
                    filtered.append(row)
            rows = np.array(sorted(filtered[:20], key=lambda r: r[1]))
        outputs.append(rows[:, :4])
    return outputs


def fit_axis(points):
    if len(points) < 2:
        return None
    y = points[:, 1]
    if np.ptp(y) < .01:
        return None
    slope, intercept = np.polynomial.polynomial.polyfit(y, points[:, 0], 1)[::-1]
    return float(slope), float(intercept)


def water_crossing(points, window, mask):
    axis = fit_axis(points)
    if axis is None:
        return None
    l, t, r, b = window
    h, w = mask.shape
    y = t + (np.arange(h) + .5) / h * (b - t)
    x = axis[0] * y + axis[1]
    col = np.floor((x - l) * w / max(r - l, 1e-6)).astype(int)
    wet = (col >= 0) & (col < w) & (mask[np.arange(h), col.clip(0, w - 1)] >= .5)
    crossings = np.flatnonzero(~wet[:-1] & wet[1:] & np.r_[wet[2:], False])
    if len(crossings):
        j = crossings[np.argmin(abs(y[crossings] - points[:, 1].max()))]
        return [float(x[j + 1]), float(.5 * (y[j] + y[j + 1]))]
    return None


def distances(points, crossing):
    axis = fit_axis(points)
    if axis is None or crossing is None:
        return None
    # Project in image pixels, normalized by image height.
    aspect = IMAGE_HW[1] / IMAGE_HW[0]
    direction = np.array((aspect * axis[0], 1.))
    projection = ((points - crossing) * (aspect, 1.)) @ direction / np.linalg.norm(direction)
    gaps = np.diff(np.sort(projection))
    gaps = gaps[gaps > .008]
    dry = np.flatnonzero(projection <= 0.)
    if not len(dry) or not len(gaps):
        return None
    step = float(np.median(gaps))
    nearest = dry[np.argmax(projection[dry])]
    close = np.sort(-projection[dry])[:5] / step
    # Supply a fixed vector when fewer than five dry marks are in the crop.
    close = np.r_[close, close[-1] + np.arange(1, 6 - len(close))]
    return close.clip(0, 16).astype(np.float32), projection, nearest, step


class SDRScenes(data.Scenes):
    def __init__(self, data, split):
        super().__init__(data, split)
        self.marks = []
        for row in self.entries:
            raw = read_json(self.images / row["annotation"])
            marks = []
            for scale in raw.get("scales", ()):
                meter = scale.get("value_tenths")
                if not scale.get("value_valid") or not scale.get("geometry_valid") or meter is None:
                    continue
                label = str(int(meter) % 10)
                if label not in MARKS:
                    continue
                chars = [raw["characters"][j] for j in scale["source_character_indices"]]
                right = [char for char in chars if char["label"] == label or (label == "0" and char["label"] == "M")]
                if right:
                    char = max(right, key=lambda c: c["point_xy"][0])
                    x, y = char["point_xy"]
                    box = char["bbox_xyxy"]
                    marks.append((x, y, MARKS.index(label), int(meter) // 10, box[3] - box[1]))
            water = raw.get("water") or {}
            crossing = water.get("axis_intersection_xy") if water.get("axis_intersection_visible") else None
            self.marks.append((np.asarray(marks, dtype=np.float32).reshape(-1, 5), crossing))

    def get(self, index, view=0):
        image, target = super().get(index, view)
        marks, crossing = self.marks[index]
        geometry = target["geometry"]

        def normalized(xy):
            return (np.asarray(xy) * geometry["scale"] + geometry["offset"]) / IMAGE_HW[::-1]

        marks = marks.copy()
        marks[:, :2] = normalized(marks[:, :2])
        marks[:, 4] *= geometry["scale"][1] / IMAGE_HW[0]
        target["marks"] = marks
        target["crossing"] = normalized(crossing) if crossing is not None else None
        return image, target


def keypoint_loss(outputs, targets):
    loss = outputs[0].new_zeros(())
    for result in outputs:
        heat, tags = result.split(len(MARKS), dim=1)
        h, w = heat.shape[-2:]
        reference = np.zeros(tuple(heat.shape), dtype=np.float32)
        embedded = []
        for i, target in enumerate(targets):
            centers = []
            for x, y, label, _, _ in target["marks"]:
                cx, cy, label = min(w - 1, max(0, int(x * w))), min(h - 1, max(0, int(y * h))), int(label)
                left, right, top, bottom = max(0, cx - 5), min(w, cx + 6), max(0, cy - 5), min(h, cy + 6)
                offset_y, offset_x = np.ogrid[top - cy:bottom - cy, left - cx:right - cx]
                area = reference[i, label, top:bottom, left:right]
                np.maximum(area, np.exp(-(offset_y ** 2 + offset_x ** 2) / 4.5), out=area)
                centers.append(tags[i, label, cy, cx])
            if centers:
                embedded.append(torch.stack(centers).var(unbiased=False))
        truth = torch.from_numpy(reference).to(heat)
        loss = loss + ((heat.sigmoid() - truth).square() * (1 + 100 * truth)).mean()
        if embedded:
            loss = loss + .001 * torch.stack(embedded).mean()
    return loss


def segmentation_loss(prediction, reference):
    valid = reference >= 0
    loss = F.binary_cross_entropy_with_logits(prediction, reference.clamp(0, 1), reduction="none")
    return (loss * valid).sum() / valid.sum().clamp_min(1)


def geometry_batch(targets):
    readings, values = [], []
    for target in targets:
        truth = target["draft_m"]
        g = distances(target["marks"][:, :2], target["crossing"])
        if g is not None and truth is not None:
            readings.append(g[0])
            values.append(((-round(truth * 10000)) % 2000) / 2000.)
    return np.asarray(readings, dtype=np.float32).reshape(-1, 5), values
