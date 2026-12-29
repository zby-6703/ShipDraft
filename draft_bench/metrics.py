"""COCO character detection and foreground water metrics in original image coordinates."""
import contextlib
import io
from collections import Counter

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _mean_ap(precision):
    # COCO marks categories without ground truth with -1.
    valid = precision[precision >= 0]
    return float(valid.mean()) if valid.size else None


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

    def _coco(self, records):
        coco = COCO()
        coco.dataset = dict(info={}, images=self.images, annotations=records,
                            categories=[dict(id=i, name=name) for i, name in enumerate(self.names)])
        coco.createIndex()
        return coco

    def compute(self):
        with contextlib.redirect_stdout(io.StringIO()):
            ev = COCOeval(self._coco(self.truth), self._coco(self.pred), "bbox")
            ev.params.areaRng = ev.params.areaRng[:1]  # all areas
            ev.params.maxDets = sorted({100, self.max_detections})
            ev.evaluate()
            ev.accumulate()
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
