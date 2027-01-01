"""Evaluate a structure-constrained reader on one split at a time."""
import numpy as np

from .algorithm import StructureConstrainedVesselDraftDepthEstimation


class Reader:
    estimator_type = StructureConstrainedVesselDraftDepthEstimation

    def __init__(self, class_names, min_confidence=.3):
        self.estimator = self.estimator_type(
            class_names=list(class_names), water_class_id=1, min_confidence=min_confidence,
        )
        self.rows = []

    def add(self, name, truth, boxes, labels, scores, mask):
        """Run on original-scale xyxy boxes and a binary foreground mask. Truth is in m."""
        boxes = np.asarray(boxes).reshape(-1, 4)
        keep = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
        result = self.estimator.estimate_with_details(
            boxes[keep], np.asarray(labels)[keep], np.asarray(scores)[keep], np.asarray(mask, dtype=bool),
        )
        raw_y = float(result.debug_info.get("waterline_y_raw", result.waterline_y))
        raw_depth = float(result.depth) if result.depth is not None and np.isfinite(result.depth) else None
        # The legacy regression can return a number for a missing waterline (-1).
        if raw_y < 0:
            status = "no_water_at_scale"
        elif raw_depth is None:
            status = result.debug_info.get("msg", "no_depth")
        else:
            status = "ok"
        depth = raw_depth if status == "ok" else None
        truth = float(truth) if truth is not None else None
        if truth is not None and not np.isfinite(truth):
            raise ValueError(f"Invalid reference for {name}")
        error = abs(depth - truth) * 100 if truth is not None and depth is not None else None
        self.rows.append(dict(name=str(name), truth_m=truth, draft_m=depth, error_cm=error,
                              status=status, waterline_y_raw=raw_y, raw_draft_m=raw_depth))
        return result

    def compute(self):
        """Error quantiles use successful reads. Rates use all images with a reference."""
        valid = sum(r["truth_m"] is not None for r in self.rows)
        unreferenced = sum(r["truth_m"] is None and r["draft_m"] is not None for r in self.rows)
        errors = np.array([r["error_cm"] for r in self.rows if r["error_cm"] is not None])
        measured = len(errors)
        # Prevent cancellation in e.g. (2.05 - 2.00) from turning a tie into a hit.
        at_threshold = errors.round(10)
        return dict(
            images=len(self.rows), valid=valid, measured=measured, missing=valid - measured,
            unreferenced_outputs=unreferenced, coverage=measured / valid if valid else None,
            mae_cm=float(errors.mean()) if measured else None,
            rmse_cm=float(np.sqrt(np.mean(errors ** 2))) if measured else None,
            median_cm=float(np.median(errors)) if measured else None,
            p95_cm=float(np.percentile(errors, 95)) if measured else None,
            lt5_rate=np.count_nonzero(at_threshold < 5) / valid if valid else None,
            lt10_rate=np.count_nonzero(at_threshold < 10) / valid if valid else None,
            gt20_rate=np.count_nonzero(at_threshold > 20) / valid if valid else None,
        )
