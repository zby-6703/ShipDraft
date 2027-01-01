"""Jointly recover row numbers and glyphs of a metric draft scale."""
import numpy as np

from archive.reading_v7.algorithm import GridPatternMatcher, GridRow, TEMPLATE_MAX_DEPTH, TEMPLATE_MIN_DEPTH
from archive.reading_v7 import Reader


RIGHT = "M2468"
MIN_TICK = round(TEMPLATE_MIN_DEPTH * len(RIGHT))
MAX_TICK = round(TEMPLATE_MAX_DEPTH * len(RIGHT))


def mark(tick):
    metres, phase = divmod(tick, len(RIGHT))
    return str(metres) + RIGHT[phase]


def offsets(gaps, span):
    """Every strictly increasing grid obtainable by rounding gaps at one common pitch."""
    if not len(gaps):
        yield (0,)
        return
    # t = glyph heights / row pitch. At t*g = n+1/2, gap g gains one tick.
    # Sweep the exact breakpoints for 0 < t <= 1 (non-overlapping glyphs).
    events = {}
    for i, gap in enumerate(gaps):
        for n in range(span + 1):
            if n + .5 > gap:
                break
            events.setdefault((n + .5) / gap, []).append(i)
    jumps = np.zeros(len(gaps), dtype=int)
    times = sorted(events)
    for i, t in enumerate(times):
        jumps[events[t]] += 1
        if jumps.sum() > span:
            break
        # Adjacent floats leave no representable interior pitch between events.
        if i + 1 < len(times) and np.nextafter(t, np.inf) == times[i+1]:
            continue
        if jumps.min() > 0:
            yield (0, *jumps.cumsum().tolist())


def decode(observed, gaps, min_tick=MIN_TICK, max_tick=MAX_TICK):
    """All minimum-edit paths. '_' is a missing digit, one glyph has unknown column."""
    if not 1 <= min_tick <= max_tick < 10 * len(RIGHT):
        raise ValueError("Expected a positive scale with one metre digit")
    if len(observed) != len(gaps) + 1 or any(not np.isfinite(g) or g <= 0 for g in gaps):
        raise ValueError("Expected a positive gap between consecutive observations")
    # Left digits specify intervals of ticks, right digits specify residues mod 5.
    alphabet = [mark(tick) for tick in range(max_tick + 1)]
    costs = []
    for row in observed:
        if len(row) == 1:
            costs.append([int(row not in word) for word in alphabet])
        else:
            left, right = row
            costs.append([int(left != "_" and left != a) + int(right != "_" and right != b)
                          for a, b in alphabet])
    grids = [np.arange(min_tick + delta[-1], max_tick + 1)[:, None] - delta
             for delta in offsets(gaps, max_tick - min_tick)]
    if not grids:
        return [], None, None
    paths = np.concatenate(grids)
    edits = np.array(costs)[np.arange(len(observed)), paths].sum(axis=1)
    best = int(edits.min())
    margin = int(np.partition(edits, 1)[1]) - best if len(edits) > 1 else None
    return paths[edits == best].tolist(), best, margin


def consensus(ticks):
    columns = zip(*(mark(k) for k in ticks), strict=True)
    return "".join(c[0] if len(set(c)) == 1 else "?" for c in columns)


class ScaleMatcher(GridPatternMatcher):
    """Only insert missing rows shared by all optima. Only read a unique path."""

    def __init__(self):
        super().__init__()
        self._reset()

    def _reset(self):
        self.axis_info = None
        self.grid = []
        self.observed = []
        self.paths = []
        self.consensus = []
        self.edits = None
        self.margin = None

    def process(self, boxes):
        self._reset()
        kept = self._nms(boxes)
        if not kept:
            return [], {"error": "No boxes"}
        self.axis_info = self._detect_axis(kept)
        self._project_all_boxes(kept)
        groups = self._cluster_boxes_by_projection(kept)
        for group in groups:
            group.sort(key=lambda b: b._proj_normal)
        z = np.array([np.mean([b._proj_main for b in group]) for group in groups])
        h = np.array([np.mean([b.height for b in group]) for group in groups])
        gaps = np.diff(z) / np.sqrt(h[:-1] * h[1:])
        rows = [g[0].cls_name + (g[-1].cls_name if len(g) > 1 else "") for g in groups]
        self.paths, self.edits, self.margin = decode(rows, gaps)
        if not self.paths:
            return [], {"error": "No feasible scale"}
        for i, (group, digits) in enumerate(zip(groups, rows, strict=True)):
            if i:
                jumps = {p[i-1] - p[i] for p in self.paths}
                if len(jumps) == 1:
                    n = jumps.pop()
                    for j in range(1, n):
                        pos = z[i-1] + (z[i] - z[i-1]) * j / n
                        self.grid.append(GridRow(len(self.grid), proj_coord=pos))
                        self.observed.append("__")
                        self.consensus.append(consensus(p[i-1] - j for p in self.paths))
            self.grid.append(GridRow(len(self.grid), group, proj_coord=z[i]))
            self.observed.append(digits)
            self.consensus.append(consensus(p[i] for p in self.paths))
        if len(self.paths) != 1:
            return [], {"error": "Ambiguous scale"}
        path = self.paths[0]
        # Keep the reference regression's pitch conventions.
        step = np.mean((np.diff(z) / -np.diff(path))[-3:]) if len(path) > 1 else 1.8 * h[0]
        index = MAX_TICK - path[0]
        return self._reconstruct_results(self.grid, index, step, 0.), {"row_step": float(step)}


def predict(boxes, labels, scores, mask, class_names):
    """Use the reference reader for box filtering, waterline and depth regression."""
    reader = Reader(class_names)
    matcher = ScaleMatcher()
    reader.estimator.matcher = matcher
    reader.add("", None, boxes, labels, scores, mask)
    result = reader.rows[0]
    if result["status"] == "Matching failed":
        result["status"] = "ambiguous_scale" if matcher.paths else "no_feasible_scale"
    xyxy = [[[b.x1, b.y1, b.x2, b.y2] for b in row.boxes] for row in matcher.grid]
    result.update(observed=matcher.observed, boxes=xyxy, consensus=matcher.consensus, tick_paths=matcher.paths,
                  substitutions=matcher.edits, margin=matcher.margin)
    return result
