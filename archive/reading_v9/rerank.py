"""Rescore V8.3 paths without changing detections, projection or waterline."""
import numpy as np

from archive.reading_v8.matcher import JointReader
from shipdraft.vision import CLASS_NAMES
from .glyph import BACKGROUND, classify

STAGES = ("v9.1", "v9.2", "v9.3", "v9.3_soft", "v9.4")


def views(box, normal, offsets):
    bounds = np.array([box.x1, box.y1, box.x2, box.y2])
    return [bounds + np.tile(normal * box.width * d, 2) for d in offsets]


def collect(matcher, model, gray):
    """One batch. Only look outside a detected box when its row has a missing column."""
    crops, requests = [], []
    for i, row in enumerate(matcher.rows):
        if matcher.line_y > 0 and np.mean([b.y_center for b in row.boxes]) >= matcher.line_y:
            continue
        left, right = matcher._classify_left_right(row.boxes)
        if left and right:
            requests.append((i, "left", left))
            crops.extend(views(left, matcher.axis_info.normal, (-.08, 0., .08)))
        else:
            box = left or right
            # Check both hypotheses when the observed glyph is legal on either side.
            for kind, valid, offsets in (("missing_left", "M2468", (-.75, -.85, -.95)),
                                         ("missing_right", "012346", (.8, .9, 1.))):
                if box.cls_name not in valid:
                    continue
                regions = views(box, matcher.axis_info.normal, offsets)
                x, y, r, b = regions[1]
                if 0 <= (x+r)/2 < gray.shape[1] and 0 <= (y+b)/2 < gray.shape[0]:
                    requests.append((i, kind, box))
                    crops.extend(regions)
    predictions = classify(model, gray, crops).reshape(len(requests), 3, BACKGROUND + 1)
    return [(i, kind, box, p.mean(0)) for (i, kind, box), p in zip(requests, predictions, strict=True)]


def rescore(matcher, observations):
    """Guard established integer positions, then add at most one local vote per row."""
    guard = np.zeros_like(matcher.scores)
    observed = np.zeros_like(guard)
    verified = np.zeros_like(guard)
    neighbors = np.zeros_like(matcher.paths, dtype=float)
    for i, kind, box, p in observations:
        states = matcher.paths[:, i]
        left, right = matcher.targets[:, states]
        label = CLASS_NAMES.index(box.cls_name)
        if kind == "left":
            # Remove secondary evidence only for a paired, legal integer. Preserve
            # the original top score and all evidence on uncertain column assignments.
            secondary = np.where((left != label) & (box.cls_name in "012346"), matcher.support[i][states], 0.)
            guard -= secondary
            # A majority of local probability mass is needed for a positive vote.
            # The sentinel for '5' is also the background index; it must never vote.
            evidence = np.where(left < BACKGROUND, np.maximum(2*p[left] - 1, 0.), 0.)
            observed += evidence
            # A patch alone has a limited vote. Restore the detector's secondary
            # score for this specific digit only if the local classifier agrees.
            verified += np.minimum(evidence, .8) + np.where(evidence > 0, secondary, 0.)
        else:
            target, known = (left, right) if kind == "missing_left" else (right, left)
            # A virtual position needs stronger evidence, plus agreement of both
            # characters with the same physical level. Never sum competing roles.
            vote = np.where((known == label) & (target < BACKGROUND) & (p[target] >= .75),
                            2*p[target] - 1, 0.)
            neighbors[:, i] = np.maximum(neighbors[:, i], vote)
    guarded = matcher.scores + guard
    inferred = neighbors.sum(1)
    return {"v9.1": guarded, "v9.2": guarded + observed, "v9.3": guarded + observed + inferred,
            "v9.3_soft": matcher.scores + observed + inferred, "v9.4": guarded + verified + inferred}


def choose(estimator, original, scores):
    matcher = estimator.matcher
    i = int(scores.argmax())
    selected = matcher.paths[i]
    depth = original
    if i:
        scales, pitch = matcher.reconstruct(selected)
        valid = [s for s in scales if matcher.line_y <= 0 or s.y_center < matcher.line_y]
        depth = estimator._regress_depth(valid, matcher.line_proj, pitch)
        if depth is None or not np.isfinite(depth):
            raise ValueError("Candidate has no usable scales")
    return dict(draft_m=float(depth), rank=i+1, levels_m=[matcher.template.sequence[k]["value"] for k in selected],
                gain=float(scores[i] - scores[0]))


def predict(model, gray, boxes, probabilities, mask):
    """No filename, annotation or ground truth enters the candidate selector."""
    reader = JointReader("v8.3")
    reader.add_scores("", None, boxes, probabilities, mask)
    source = reader.rows[0]
    if source["draft_m"] is None:
        return source, {k: dict(draft_m=None, rank=None, levels_m=[], gain=None) for k in STAGES}, []
    matcher = reader.estimator.matcher
    observations = collect(matcher, model, gray)
    outputs = {k: choose(reader.estimator, source["draft_m"], scores)
               for k, scores in rescore(matcher, observations).items()}
    trace = [dict(row=i, kind=kind, detected=box.cls_name, confidence=box.conf,
                  glyph=(*CLASS_NAMES, "background")[p.argmax()], probability=float(p.max()))
             for i, kind, box, p in observations]
    return source, outputs, trace
