"""Read a metric draft scale by aligning observed rows to descending 20 cm ticks."""
from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import median
from typing import NamedTuple

import numpy as np


# Tick 15 = 3M, tick 14 = 28. A single metre digit spans ticks 1 through 49.
TICKS = np.arange(1, 50)
METRES, PHASE = divmod(TICKS, 5)
STEPS = (TICKS[None, :] - TICKS[:, None]).astype(float)  # previous tick minus current tick
STEPS[STEPS <= 0] = np.inf
RIGHT = "M2468"


def mark(tick):
    metres, phase = divmod(tick, 5)
    return str(metres) + RIGHT[phase]


class Glyph(NamedTuple):
    char: str
    score: float
    x: float
    y: float
    w: float
    h: float


class Row(NamedTuple):
    y: float
    h: float
    first: Glyph
    second: Glyph | None


@dataclass
class ScaleReading:
    value: float
    y_center: float
    is_inferred: bool
    raw_char: str | None
    corrected: str


@dataclass
class DepthEstimationResult:
    depth: float | None
    waterline_y: float
    waterline_xy: tuple[float, float] | None
    scales: list[ScaleReading]
    method: str
    success: bool
    debug_info: dict


def extract_waterline(seg_mask, water_class_id=1, x_range=None):
    """Median top edge across occupied columns of the scale strip."""
    mask = np.asarray(seg_mask)
    if mask.ndim != 2 or not mask.size:
        return -1.
    if x_range is not None:
        left, right = x_range
        mask = mask[:, max(0, int(left)):max(0, int(right))]
    water = mask == water_class_id
    visible = water.any(axis=0)
    if not visible.any():
        return -1.
    return float(np.median(water.argmax(axis=0)[visible]))


def _rows(strong, weak):
    """Each row has two slots. Repeated detections of a slot cannot add votes."""
    groups = []
    for b in sorted(strong, key=lambda g: (g.y, g.x)):
        if not groups or b.y - groups[-1][0].y > (b.h + groups[-1][0].h) / 4:
            groups.append([])
        groups[-1].append(b)

    unused = set(weak)
    for group in groups:
        a = max(group, key=lambda g: g.score)
        # Only an adjacent character may complete the row. A weak one supplies
        # digit evidence but never establishes a row or changes its geometry.
        def separation(b):
            return 2 * abs(b.x - a.x) / (b.w + a.w)

        other = max((b for b in group if separation(b) >= .5), key=lambda g: g.score, default=None)
        if other:
            y, h = (a.y + other.y) / 2, (a.h + other.h) / 2
        else:
            y, h = a.y, a.h
            other = max((b for b in unused if abs(b.y - y) < .4 * h and .5 <= separation(b) <= 1.7),
                        key=lambda g: (g.score, -abs(g.y - y), g.x, g.char), default=None)
            if other:
                unused.remove(other)
        if other and other.x < a.x:
            a, other = other, a
        yield Row(y, h, a, other)


def _evidence(row):
    """One vote per visible slot, with an unknown column for an isolated glyph."""
    a, b = row.first, row.second
    left = METRES == (int(a.char) if a.char != "M" else -1)
    right = PHASE == RIGHT.find((b or a).char.replace("0", "M"))
    if b is None:
        return (left | right) * a.score
    # A coherent pair also supports the full mark, favouring an integer whose
    # companion independently agrees with the sequence's phase.
    l_score, r_score = left * a.score, right * b.score
    return l_score + r_score + l_score * r_score


def decode(rows):
    """Maximize character agreement minus spacing error over all descending paths."""
    if not 1 <= len(rows) <= len(TICKS):
        return None
    gaps = [b.y - a.y for a, b in zip(rows, rows[1:])]
    heights = [sqrt(a.h * b.h) for a, b in zip(rows, rows[1:])]
    # Use actual row distances near the gap. Heights can shrink with partial
    # detections even at constant pitch, so only use them to identify neighbours.
    unit = [d if .8 <= d / h <= 2 else None for d, h in zip(gaps, heights)]
    score = _evidence(rows[0])
    back = []
    for i, gap in enumerate(gaps):
        nearby = [d for d in unit[max(0, i-2):i+3] if d is not None]
        pitch = median(nearby) if nearby else 1.5 * heights[i]
        # One interval of spacing error costs one fully supported row.
        links = score - 3 * (STEPS - gap / pitch) ** 2
        score = links.max(axis=1) + _evidence(rows[i+1])
        back.append(links)
    # Check for ties at every step, including distinct paths ending at one tick.
    path = []
    while True:
        best = int(score.argmax())
        if not isfinite(score[best]) or np.count_nonzero(score >= score[best] - 1e-9) != 1:
            return None
        path.append(best + 1)
        if not back:
            return path[::-1]
        score = back.pop()[best]


def _reconstruct(rows, ticks):
    """Fill only bracketed gaps. Inferred rows never vote or enter regression."""
    scales = []
    for i, (row, tick) in enumerate(zip(rows, ticks)):
        if i:
            n = ticks[i-1] - tick
            step = (row.y - rows[i-1].y) / n
            for j in range(1, n):
                k = ticks[i-1] - j
                scales.append(ScaleReading(k / 5, rows[i-1].y + j * step, True, None, mark(k)))
        raw = row.first.char + (row.second.char if row.second else "")
        scales.append(ScaleReading(tick / 5, row.y, False, raw, mark(tick)))
    return scales


def _depth(rows, ticks, water):
    """Fit local ticks against vertical pixels near the waterline."""
    rows, ticks = rows[-5:], ticks[-5:]
    n = len(rows)
    # Shift the glyph centre towards the physical baseline of the mark.
    line = water - .3 * sum(r.h for r in rows) / n
    if n == 1:
        return (ticks[0] - (line - rows[0].y) / (1.3 * rows[0].h)) / 5
    y = sum(r.y for r in rows) / n
    slope = sum((r.y - y) * k for r, k in zip(rows, ticks)) / sum((r.y - y)**2 for r in rows)
    return (sum(ticks) / n + slope * (line - y)) / 5


class StructureConstrainedVesselDraftDepthEstimation:
    DEFAULT_CLASS_NAMES = tuple("0123468M5")

    def __init__(self, class_names=None, water_class_id=1, min_confidence=.3):
        if not 0 <= min_confidence <= 1:
            raise ValueError("Expected a confidence threshold in [0, 1]")
        self.class_names = self.DEFAULT_CLASS_NAMES if class_names is None else tuple(class_names)
        self.water_class_id = water_class_id
        self.min_confidence = min_confidence

    def estimate(self, det_boxes, det_labels, det_scores, seg_mask):
        return self.estimate_with_details(det_boxes, det_labels, det_scores, seg_mask).depth

    def estimate_with_details(self, det_boxes, det_labels, det_scores, seg_mask):
        strong, weak = [], []
        for box, label, score in zip(det_boxes, det_labels, det_scores, strict=True):
            if not min(.05, self.min_confidence) <= score <= 1 or not 0 <= label < len(self.class_names):
                continue
            char = str(self.class_names[int(label)])
            if len(char) != 1 or char not in "0123456789M":
                continue
            x1, y1, x2, y2 = map(float, box)
            if not isfinite(x1+y1+x2+y2) or x2 <= x1 or y2 <= y1:
                continue
            glyph = Glyph(char, float(score), (x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1)
            (strong if score >= self.min_confidence else weak).append(glyph)

        span = (min(g.x - g.w for g in strong), max(g.x + g.w for g in strong)) if strong else None
        water = extract_waterline(seg_mask, self.water_class_id, span)
        xy = ((span[0] + span[1]) / 2, water) if span and water >= 0 else None

        def fail(reason):
            return DepthEstimationResult(None, water, xy, [], "ticks", False, {"msg": reason})

        if water < 0:
            return fail("no_water_at_scale")
        if not strong:
            return fail("No boxes")
        rows = [r for r in _rows(strong, weak) if r.y < water]
        if not rows:
            return fail("All scales filtered")
        ticks = decode(rows)
        if ticks is None:
            return fail("ambiguous_scale")
        scales = _reconstruct(rows, ticks)
        depth = max(0., _depth(rows, ticks, water))
        return DepthEstimationResult(depth, water, xy, scales, "ticks", True, {"ticks": ticks})


def quick_estimate_depth(boxes, labels, scores, seg_mask, class_names=None, min_confidence=.3):
    estimator = StructureConstrainedVesselDraftDepthEstimation(class_names, min_confidence=min_confidence)
    return estimator.estimate(boxes, labels, scores, seg_mask)


def batch_estimate_depth(batch_data, class_names=None, min_confidence=.3):
    estimator = StructureConstrainedVesselDraftDepthEstimation(class_names, min_confidence=min_confidence)
    return [estimator.estimate_with_details(d["boxes"], d["labels"], d["scores"], d["seg_mask"])
            for d in batch_data]
