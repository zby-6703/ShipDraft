"""Experimental joint digit and scale decoding. State 0 is the highest mark (6M)."""
import numpy as np

from archive.reading_v7.algorithm import DetBox, GridPatternMatcher, GridRow
from archive.reading_v7 import Reader
from shipdraft.vision import CLASS_NAMES

STAGES = ("v8.1", "v8.2", "v8.3")


def decode(unary, transitions):
    """Best path per terminal value. Transitions have shape (edges, previous, current)."""
    score = unary[0].copy()
    back = []
    for emission, cost in zip(unary[1:], transitions, strict=True):
        links = score[:, None] - cost
        back.append(links.argmax(0))
        score = links.max(0) + emission
    last = np.argsort(-score, kind="stable")
    last = last[np.isfinite(score[last])]
    trace = [last]
    for predecessor in reversed(back):
        trace.append(predecessor[trace[-1]])
    return score[last], np.stack(trace[::-1], axis=1)


def gap_costs(rows, states, fixed):
    """Adjacent observations may span multiple physical intervals, never zero or backwards."""
    jump = np.arange(states)[None, :] - np.arange(states)[:, None]
    if fixed:
        gaps = np.diff([r.row_idx for r in rows])
        return np.where(jump == gaps[:, None, None], 0., np.inf)
    distances = np.diff([r.proj_coord for r in rows])
    heights = np.array([sum(b.height for b in r.boxes) / len(r.boxes) for r in rows])
    sizes = (heights[:-1] + heights[1:]) / 2
    ratios = distances / sizes
    # Estimate pitch from other near-unit gaps. Never use d / proposed_jump as its own prior.
    steps = []
    for i, size in enumerate(sizes):
        nearby = [distances[j] for j in range(max(0, i-3), min(len(sizes), i+4))
                  if j != i and .85 <= ratios[j] <= 1.75]
        steps.append(np.median(nearby) if nearby else 1.25 * size)
    possible = np.arange(1, states)
    residual = np.abs(np.log(distances[:, None] / (np.asarray(steps)[:, None] * possible))) / .2
    # Independent pitch noise accumulates as sqrt(n) pixels, so relative noise falls as 1/sqrt(n).
    residual *= np.sqrt(possible)
    huber = np.where(residual <= 1., .5 * residual**2, residual - .5)
    costs = .65 * huber + .12 * (possible - 1)
    matrix = np.full((len(distances), states, states), np.inf)
    forward = jump > 0
    matrix[:, forward] = costs[:, jump[forward] - 1]
    return matrix


class JointMatcher(GridPatternMatcher):
    def __init__(self, stage, probabilities, weak_boxes=(), weak_probabilities=()):
        super().__init__()
        self.stage = stage
        self.probabilities = probabilities
        self.weak = weak_boxes
        self.weak_probabilities = weak_probabilities
        self.rows = []
        self.paths = []
        self.support = []
        self.weak_pairs = 0
        # '5' is in the physical template but has no detector channel. Give it zero support.
        lookup = {c: i for i, c in enumerate(CLASS_NAMES)}
        self.targets = np.array([[lookup.get(t[k], len(lookup)) for t in self.template.sequence]
                                 for k in ("int_char", "dec_char")])

    def _companion(self, box):
        """Only supply column evidence. Weak detections never move the grid, axis or waterline."""
        options = []
        for other, p in zip(self.weak, self.weak_probabilities, strict=True):
            dx = (other._proj_normal - box._proj_normal) / ((box.width + other.width) / 2)
            dy = abs(other._proj_main - box._proj_main) / ((box.height + other.height) / 2)
            if .55 <= abs(dx) <= 1.55 and dy < .4 and .5 <= other.height / box.height <= 2:
                # A weak query may vote only for the closest physical row.
                nearest = min(self.rows, key=lambda row: abs(row.proj_coord - other._proj_main))
                if not any(b is box for b in nearest.boxes):
                    continue
                weight = np.exp(-.5 * (((abs(dx) - .9) / .3)**2 + (dy / .25)**2))
                options.append((other.conf * weight, dx, p * weight))
        return max(options, key=lambda t: t[0]) if options else None

    def _row_scores(self, boxes):
        """Maximize over column assignments for each candidate level separately."""
        scores = {id(b): p for b, p in zip(boxes, self.probabilities, strict=True)}
        columns = [self._classify_left_right(r.boxes) for r in self.rows]
        pairs = [(l._proj_normal, r._proj_normal) for l, r in columns if l and r]
        centers = np.median(pairs, axis=0) if pairs else None
        if self.weak:
            self._project_all_boxes(self.weak)

        def evidence(p, col):
            # Bounded match reward: even a very wrong glyph can be an outlier.
            return np.append(p, 0.)[self.targets[col]]

        values = []
        for l, r in columns:
            if l and r:
                left = evidence(scores[id(l)], 0)
                values.append(left + evidence(scores[id(r)], 1))
                self.support.append(left)
                continue
            b = l or r
            p = scores[id(b)]
            left, right = evidence(p, 0), evidence(p, 1)
            penalties = (0., 0.)
            if centers is not None:
                penalties = .4 * np.minimum(1., np.abs(b._proj_normal - centers) / b.width)
            as_left, as_right = left - penalties[0], right - penalties[1]
            companion = self._companion(b)
            weak_left = np.zeros_like(left)
            if companion:
                self.weak_pairs += 1
                _, dx, extra = companion
                if dx > 0:
                    as_left += evidence(extra, 1)
                else:
                    weak_left = evidence(extra, 0)
                    as_right += weak_left
            values.append(np.maximum(as_left, as_right))
            self.support.append(np.where(as_left > as_right, left, weak_left))
        return np.stack(values)

    def process(self, boxes):
        kept = self._nms(boxes)
        self.axis_info = self._detect_axis(kept)
        self._project_all_boxes(kept)
        fixed = self.stage == "v8.1"
        if fixed:
            grid, _, _ = self._build_grid_matrix(kept)
            self.rows = [r for r in grid if r.boxes]
        else:
            for idx, group in enumerate(self._cluster_boxes_by_projection(kept)):
                pos = sum(b._proj_main for b in group) / len(group)
                self.rows.append(GridRow(idx, sorted(group, key=lambda b: b._proj_normal), proj_coord=pos))
        unary = self._row_scores(boxes)
        self.scores, self.paths = decode(unary, gap_costs(self.rows, unary.shape[1], fixed))
        if not len(self.paths):
            return [], {"error": "No feasible decreasing sequence"}
        scales, step = self.reconstruct(self.paths[0])
        return scales, dict(row_step=step, best_match_score=float(self.scores[0]))

    def reconstruct(self, path):
        """Interpolate only after decoding. Match the original step and single-row conventions."""
        grid, steps = [], []
        for i, (row, state) in enumerate(zip(self.rows, path, strict=True)):
            if i:
                count = int(state - path[i-1])
                start = self.rows[i-1].proj_coord
                step = (row.proj_coord - start) / count
                steps.append(step)
                for j in range(1, count):
                    grid.append(GridRow(len(grid), proj_coord=start + j * step))
            grid.append(GridRow(len(grid), row.boxes, proj_coord=row.proj_coord))
        pitch = np.mean(steps[-3:]) if steps else 1.8 * np.mean([b.height for b in grid[0].boxes])
        return self._reconstruct_results(grid, int(path[0]), pitch, 0.), float(pitch)

    def compute_waterline_intersection(self, waterline_y):
        # Reuse the estimator's exact compensated waterline for all alternatives.
        self.line_y = waterline_y
        self.line_proj, xy = super().compute_waterline_intersection(waterline_y)
        return self.line_proj, xy

    def diagnostics(self, estimator, depth):
        info = dict(observed_rows=len(self.rows), weak_pairs=self.weak_pairs)
        if len(self.paths):
            info["levels_m"] = [self.template.sequence[k]["value"] for k in self.paths[0]]
        if depth is None or self.stage != "v8.3":
            return info
        anchor = max((float(s[k]) for s, k, r in zip(self.support, self.paths[0], self.rows, strict=True)
                      if self.line_y <= 0 or np.mean([b.y_center for b in r.boxes]) < self.line_y),
                     default=0.)
        alternatives = []
        for score, path in zip(self.scores[1:], self.paths[1:], strict=True):
            scales, pitch = self.reconstruct(path)
            valid = [s for s in scales if self.line_y <= 0 or s.y_center < self.line_y]
            other = estimator._regress_depth(valid, self.line_proj, pitch)
            if other is None or abs(other - depth) < .2 - 1e-9:
                continue
            gap = float((self.scores[0] - score) / np.sqrt(len(self.rows)))
            alternatives.append(dict(depth_m=other, gap=gap, start_m=scales[0].value))
            if len(alternatives) == 3:
                break
        reasons = []
        if anchor < estimator.min_confidence:
            reasons.append("weak_integer")
        if alternatives and alternatives[0]["gap"] < .1:
            reasons.append("competing_depth")
        info.update(anchor=anchor, alternatives=alternatives, flags=reasons)
        return info


class JointReader(Reader):
    """Same measurement API for all ablations. Reference depth is only used by Reader.add."""
    def __init__(self, stage):
        super().__init__(CLASS_NAMES)
        if stage not in STAGES:
            raise ValueError(stage)
        self.stage = stage

    def add_scores(self, name, truth, boxes, probabilities, mask):
        boxes = np.asarray(boxes).reshape(-1, 4)
        p = np.asarray(probabilities)
        if p.shape != (len(boxes), len(CLASS_NAMES)) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError("Expected one probability in [0, 1] per box and character")
        valid = (boxes[:, 2:] > boxes[:, :2]).all(1)
        labels, conf = p.argmax(1), p.max(1)
        strong = valid & (conf >= self.estimator.min_confidence)
        weak = valid & ~strong & (conf >= .05) & (self.stage == "v8.3")
        extras = [DetBox(CLASS_NAMES[i], *map(float, b), float(s))
                  for i, b, s in zip(labels[weak], boxes[weak], conf[weak], strict=True)]
        matcher = JointMatcher(self.stage, p[strong], extras, p[weak])
        self.estimator.matcher = matcher
        self.add(name, truth, boxes, labels, conf, mask)
        row = self.rows[-1]
        row.update(matcher.diagnostics(self.estimator, row["draft_m"]))
