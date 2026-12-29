"""COCO box and instance-mask AP, water overlap and waterline errors at source resolution."""
import contextlib
import io
from collections import Counter

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from draft_perception import INSTANCE_NAMES, WATER_ID


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _mean_ap(precision):
    # COCO marks categories without ground truth with -1.
    valid = precision[precision >= 0]
    return float(valid.mean()) if valid.size else None


def _coco_eval(images, names, truth, pred, task, max_detections=100):
    def dataset(records):
        coco = COCO()
        coco.dataset = dict(info={}, images=images, annotations=records,
                            categories=[dict(id=i, name=name) for i, name in enumerate(names)])
        coco.createIndex()
        return coco

    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(dataset(truth), dataset(pred), task)
        ev.params.areaRng = ev.params.areaRng[:1]
        ev.params.maxDets = sorted({100, max_detections})
        ev.evaluate()
        ev.accumulate()
    return ev


class InstanceMetrics:
    """Evaluate individual masks against filled character boxes and annotated water polygons."""

    def __init__(self):
        self.images, self.truth, self.pred = [], [], []

    def _append(self, dest, mask, label, score=None):
        rle = mask_utils.encode(np.asfortranarray(mask, dtype=np.uint8))
        item = dict(id=len(dest) + 1, image_id=len(self.images), category_id=int(label),
                    segmentation=rle, area=int(mask_utils.area(rle)), iscrowd=0)
        if score is not None:
            item["score"] = float(score)
        dest.append(item)

    def add(self, boxes, labels, water, instances):
        h, w = instances.masks.shape[-2:]
        self.images.append(dict(id=len(self.images) + 1, height=h, width=w))
        if boxes is not None:
            for box, label in zip(boxes, labels, strict=True):
                x1, y1 = np.floor(box[:2]).astype(int)
                x2, y2 = np.ceil(box[2:]).astype(int)
                mask = np.zeros((h, w), dtype=np.uint8)
                mask[y1:y2, x1:x2] = 1
                self._append(self.truth, mask, label)
        if water is not None:
            self._append(self.truth, water, WATER_ID)
        for mask, label, score in zip(instances.masks, instances.labels, instances.scores, strict=True):
            # Missing annotations must not turn a correct prediction into a false positive.
            if (water if label == WATER_ID else boxes) is not None:
                self._append(self.pred, mask, label, score)

    def compute(self):
        ev = _coco_eval(self.images, INSTANCE_NAMES, self.truth, self.pred, "segm")
        precision = ev.eval["precision"][:, :, :, 0, 0]
        return dict(mask_ap=_mean_ap(precision), mask_ap50=_mean_ap(precision[0]),
                    character_rect_mask_ap=_mean_ap(precision[:, :, :WATER_ID]),
                    water_mask_ap=_mean_ap(precision[:, :, WATER_ID]))


class Metrics:
    """Accumulate each task on its own annotated images, including labeled negatives."""

    def __init__(self, class_names):
        self.names = tuple(map(str, class_names))
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("Expected unique character names")
        self.images, self.truth, self.pred = [], [], []
        self.max_detections = 100
        self.water_images = self.intersection = self.water_pixels = 0
        self.shared_columns = self.gt_columns = 0
        self.line_errors = []

    def _append(self, dest, boxes, labels, scores=None):
        xywh = np.array(boxes, dtype=float, copy=True).reshape(-1, 4)
        xywh[:, 2:] -= xywh[:, :2]
        if not np.isfinite(xywh).all() or (xywh[:, 2:] < 0).any():
            raise ValueError("Expected finite xyxy boxes")
        labels = np.asarray(labels).reshape(-1)
        if not np.isin(labels, np.arange(len(self.names))).all():
            raise ValueError("Character label outside class_names")
        if scores is not None:
            scores = np.asarray(scores).reshape(-1)
            if len(scores) != len(xywh) or not np.isfinite(scores).all():
                raise ValueError("Expected one finite score per box")
        for i, (box, category) in enumerate(zip(xywh.tolist(), labels, strict=True)):
            item = dict(id=len(dest) + 1, image_id=len(self.images), category_id=int(category),
                        bbox=box, area=box[2] * box[3], iscrowd=0)
            if scores is not None:
                item["score"] = float(scores[i])
            dest.append(item)

    def add(self, gt_boxes, gt_labels, gt_mask, boxes, labels, scores, mask):
        """Pass unfiltered xyxy predictions. Use None for each missing annotation task."""
        if (gt_boxes is None) != (gt_labels is None):
            raise ValueError("Ground truth boxes and labels must be supplied together")
        if gt_boxes is not None:
            self.images.append(dict(id=len(self.images) + 1))
            self._append(self.truth, gt_boxes, gt_labels)
            self._append(self.pred, boxes, labels, scores)
            self.max_detections = max(self.max_detections, len(boxes))
        if gt_mask is None:
            return
        gt = np.asarray(gt_mask, dtype=bool)
        pred = np.asarray(mask, dtype=bool)
        if gt.ndim != 2 or gt.shape != pred.shape:
            raise ValueError("Water masks must have matching H x W dimensions")
        self.water_images += 1
        self.intersection += np.count_nonzero(gt & pred)
        self.water_pixels += np.count_nonzero(gt) + np.count_nonzero(pred)

        # Mean top-edge distance per image on jointly visible columns, then across images.
        visible = gt.any(axis=0)
        shared = visible & pred.any(axis=0)
        self.gt_columns += np.count_nonzero(visible)
        self.shared_columns += np.count_nonzero(shared)
        if shared.any():
            delta = gt.argmax(axis=0) - pred.argmax(axis=0)
            self.line_errors.append(float(np.abs(delta[shared]).mean()))

    def compute(self):
        ev = _coco_eval(self.images, self.names, self.truth, self.pred, "bbox", self.max_detections)
        # IoU x recall x category, all areas, maximum 100 predictions per category.
        precision = ev.eval["precision"][:, :, :, 0, 0]
        support = Counter(row["category_id"] for row in self.truth)
        per_class = {name: dict(support=support[i], ap=_mean_ap(precision[:, :, i]),
                                ap50=_mean_ap(precision[0, :, i]))
                     for i, name in enumerate(self.names)}

        # Reuse COCO's score-ordered one-to-one matching at IoU 0.50 across all classes.
        tp = fp = 0
        for row in ev.evalImgs:
            if row is None:
                continue
            keep = (np.asarray(row["dtScores"]) >= .3) & ~row["dtIgnore"][0]
            matches = row["dtMatches"][0, keep]
            tp += np.count_nonzero(matches)
            fp += np.count_nonzero(matches == 0)
        return dict(
            detection_images=len(self.images), gt_boxes=len(self.truth),
            ap=_mean_ap(precision), ap50=_mean_ap(precision[0]), per_class=per_class,
            tp=tp, fp=fp, fn=len(self.truth) - tp,
            precision=_ratio(tp, tp + fp), recall=_ratio(tp, len(self.truth)),
            water_images=self.water_images,
            water_iou=_ratio(self.intersection, self.water_pixels - self.intersection),
            water_dice=_ratio(2 * self.intersection, self.water_pixels),
            waterline_images=len(self.line_errors),
            waterline_mae_px=_ratio(sum(self.line_errors), len(self.line_errors)),
            waterline_column_coverage=_ratio(self.shared_columns, self.gt_columns),
        )
