"""Replay shipdraft.evaluate outputs with one observation source replaced at a time."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from archive.reading_v7.algorithm import GridPatternMatcher
from shipdraft.data import original_targets
from archive.reading_v7 import Reader
from shipdraft.runtime import read_json, write_json
from shipdraft.vision import CLASS_NAMES, WATER_ID

VARIANTS = ("baseline", "water", "left", "labels", "marks", "both")


class ObservedGrid(GridPatternMatcher):
    """Expose the columns actually scored by the matcher, before reflection filtering."""

    def __init__(self):
        super().__init__()
        self.columns = []
        self.scores = []
        self.first_m = self.margin = None
        self.ties = 0

    def _sliding_window_match(self, rows):
        start, best = super()._sliding_window_match(rows)
        self.columns = [self._classify_left_right(row.boxes) for row in rows]
        self.first_m = self.template.sequence[start]["value"]
        # Run the same scoring code on each possible window in isolation.
        window = GridPatternMatcher()
        scores = []
        for i in range(max(1, len(self.template.sequence) - len(rows) + 1)):
            window.template.sequence = self.template.sequence[i:i + len(rows)]
            scores.append(window._sliding_window_match(rows)[1])
        self.scores = scores
        if len(scores) > 1:
            self.margin = best - sorted(scores)[-2]
        self.ties = scores.count(best)
        return start, best

    def describe(self):
        return " ".join("".join(b.cls_name if b else "_" for b in pair) for pair in self.columns)


def correct_labels(pred, targets, grid, confidence, min_iou):
    """Match eligible queries to reference boxes once, ignoring class. Keep locations and scores."""
    boxes, labels, scores = pred
    truth, classes = targets
    indices = np.flatnonzero(scores >= confidence)
    b = boxes[indices]

    def area(size):
        return np.maximum(size, 0).prod(axis=-1)

    intersection = area(np.minimum(b[:, None, 2:], truth[:, 2:]) -
                        np.maximum(b[:, None, :2], truth[:, :2]))
    union = area(b[:, 2:] - b[:, :2])[:, None] + area(truth[:, 2:] - truth[:, :2]) - intersection
    iou = intersection / union
    rows, cols = linear_sum_assignment(np.where(iou >= min_iou, iou, 0), maximize=True)
    left = {(l.x1, l.y1, l.x2, l.y2) for l, _ in grid.columns if l}
    left_only, all_labels = labels.copy(), labels.copy()
    changes = []
    for row, col in zip(rows, cols, strict=True):
        idx = indices[row]
        if iou[row, col] < min_iou or labels[idx] == classes[col]:
            continue
        all_labels[idx] = classes[col]
        if tuple(boxes[idx]) in left:
            left_only[idx] = classes[col]
            changes.append(f"{CLASS_NAMES[labels[idx]]}>{CLASS_NAMES[classes[col]]}")
    return (boxes, left_only, scores), (boxes, all_labels, scores), " ".join(changes)


def replay(sample, marks, mask, grid=None):
    if marks is None or mask is None:
        return dict(status="unavailable", draft_m=None, error_cm=None, waterline_y_raw=None)
    reader = Reader(CLASS_NAMES)
    if grid is not None:
        reader.estimator.matcher = grid
    reader.add(sample["name"], sample["truth"], *marks, mask)
    return reader.rows[0]


def first_hit_rank(sample, marks, mask, grid):
    """For a failed top choice, can reranking alone reach <10 cm? Keep the reader's rejection rule."""
    order = sorted(range(len(grid.scores)), key=grid.scores.__getitem__, reverse=True)
    for rank, start in enumerate(order[1:], 2):
        candidate = GridPatternMatcher()
        candidate.template.sequence = grid.template.sequence[start:start + len(grid.columns)]
        result = replay(sample, marks, mask, candidate)
        if result["status"] == "Matching failed":
            break  # All later windows score at most this much.
        if result["error_cm"] is not None and round(result["error_cm"], 10) < 10:
            return rank
    return None


def diagnose(sample, pred, saved, min_iou):
    marks = pred["boxes"], pred["labels"], pred["scores"]
    mask = pred["mask"]
    grid = ObservedGrid()
    base = replay(sample, marks, mask, grid)
    for key, value in base.items():
        if value != saved[key] and not (isinstance(value, float) and saved[key] is not None
                                       and np.isclose(value, saved[key], rtol=0, atol=1e-8)):
            raise ValueError(f"Cannot reproduce {sample['name']} {key}: {value} vs {saved[key]}")
    boxes, labels, water = original_targets(sample)
    annotated = left = corrected = None
    changes = ""
    if boxes is not None:
        annotated = boxes, labels, np.ones(len(labels))
        confidence = Reader(CLASS_NAMES).estimator.min_confidence
        left, corrected, changes = correct_labels(marks, (boxes, labels), grid, confidence, min_iou)
    ref_grid = ObservedGrid()
    runs = dict(baseline=base, water=replay(sample, marks, water), left=replay(sample, left, mask),
                labels=replay(sample, corrected, mask), marks=replay(sample, annotated, mask, ref_grid),
                both=replay(sample, annotated, water))
    y, ref_y = base["waterline_y_raw"], runs["water"]["waterline_y_raw"]
    dy = y - ref_y if ref_y is not None and min(y, ref_y) >= 0 else None
    ids = np.flatnonzero(pred["instance_labels"] == WATER_ID)
    ws = pred["instance_scores"][ids]
    alternative = rank = None
    if base["status"] == "no_water_at_scale" and len(ids):
        strongest = pred["instance_masks"][ids[ws.argmax()]]
        alternative = replay(sample, marks, strongest)["error_cm"]
    if base["error_cm"] is not None and round(base["error_cm"], 10) > 20:
        rank = first_hit_rank(sample, marks, mask, grid)
    row = dict(name=sample["name"], truth_m=sample["truth"], height=sample["hw"][0], width=sample["hw"][1],
               pred_y_px=y, ref_mask_y_px=ref_y, delta_y_px=dy, max_water_score=float(ws.max(initial=0)),
               pred_water_fraction=float(mask.mean()), ref_water_fraction=float(water.mean()) if water is not None else None,
               observed_rows=sum(bool(l or r) for l, r in grid.columns),
               left_rows=sum(l is not None for l, _ in grid.columns), first_m=grid.first_m,
               best_ties=grid.ties, score_margin=grid.margin, first_hit_rank=rank,
               fallback_water_error_cm=alternative, columns=grid.describe(),
               reference_columns=ref_grid.describe(), left_corrections=changes)
    for variant, result in runs.items():
        for key in ("status", "draft_m", "error_cm"):
            row[f"{variant}_{key}"] = result[key]
    return row


def summarize(rows):
    valid = [r for r in rows if r["truth_m"] is not None]
    measured = [r for r in valid if r["baseline_error_cm"] is not None]
    paired = [r for r in measured if all(r[f"{v}_error_cm"] is not None for v in VARIANTS)]
    report = dict(images=len(rows), valid=len(valid), measured=len(measured),
                  failures=dict(Counter(r["baseline_status"] for r in valid if r["baseline_status"] != "ok")))
    for name, subset in (("measured", measured), ("paired", paired)):
        err = np.array([r["baseline_error_cm"] for r in subset])
        tail = err.round(10) > 20
        report[name + "_gt20"] = dict(count=int(tail.sum()),
                                      abs_error_share=float(err[tail].sum()/err.sum()) if err.sum() else None)
    paired_tail = [r for r in paired if round(r["baseline_error_cm"], 10) > 20]
    for key, subset in (("paired", paired), ("paired_gt20", paired_tail)):
        metrics = {}
        for variant in VARIANTS:
            err = np.array([r[f"{variant}_error_cm"] for r in subset])
            metrics[variant] = dict(n=len(err), mae_cm=float(err.mean()) if len(err) else None,
                                    median_cm=float(np.median(err)) if len(err) else None,
                                    lt10=int((err.round(10) < 10).sum()), gt20=int((err.round(10) > 20).sum()))
        report[key + "_metrics"] = metrics
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-iou", type=float, default=.3)
    args = parser.parse_args()
    if not 0 < args.min_iou <= 1:
        parser.error("--min-iou must be in (0, 1]")
    samples = read_json(args.evaluation / "manifest.json")["splits"]
    summary = read_json(args.evaluation / "summary.json")
    report = dict(checkpoint_sha256=summary["checkpoint_sha256"], min_iou=args.min_iou)
    args.output.mkdir(parents=True, exist_ok=True)
    for group in ("test", "field"):
        folder = args.evaluation / group
        saved = read_json(folder / "readings.json")
        rows = []
        for sample, baseline in zip(samples[group], saved, strict=True):
            with np.load(folder / (sample["name"] + ".npz")) as pred:
                rows.append(diagnose(sample, pred, baseline, args.min_iou))
        report[group] = summarize(rows)
        rows.sort(key=lambda r: r["baseline_error_cm"] if r["baseline_error_cm"] is not None else -1, reverse=True)
        with (args.output / f"{group}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        print(group, report[group]["paired_metrics"])
    write_json(args.output / "diagnosis.json", report)


if __name__ == "__main__":
    main()
