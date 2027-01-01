"""Offline row alignment, counterfactuals and integer-shift evidence for the tick reader."""
import argparse
from collections import Counter
from dataclasses import asdict
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from shipdraft.algorithm import Glyph, _depth, _evidence, _rows, decode
from shipdraft.data import load_split, original_targets
from shipdraft.reading import Reader
from shipdraft.runtime import DATA, configure, read_json, sha256, write_json
from shipdraft.vision import CLASS_NAMES, WATER_ID


def checked_inputs(path, source):
    with np.load(path, allow_pickle=False) as d:
        p, boxes, mask, ids = (d[k] for k in ("probabilities", "boxes", "mask", "query_ids"))
    inputs = boxes, p.argmax(1), p.max(1), mask
    if source:
        with np.load(source, allow_pickle=False) as old:
            for k, arr in zip(("boxes", "labels", "scores", "mask"), inputs, strict=True):
                if not np.array_equal(arr, old[k]):
                    raise ValueError(f"Different {k} for {path}")
            if not np.array_equal(ids, old["query_ids"][old["instance_labels"] != WATER_ID]):
                raise ValueError(f"Different query order for {path}")
    return inputs, p


def observations(boxes, labels, scores):
    """Recover the exact glyphs used in the default reader, including weak companions."""
    strong, weak, ids = [], [], {}
    for i, (box, label, score) in enumerate(zip(boxes, labels, scores, strict=True)):
        if not .05 <= score <= 1 or not 0 <= label < len(CLASS_NAMES):
            continue
        x, y, u, v = map(float, box)
        if not isfinite(x+y+u+v) or x >= u or y >= v:
            continue
        glyph = Glyph(CLASS_NAMES[label], float(score), (x+u)/2, (y+v)/2, u-x, v-y)
        ids[id(glyph)] = i
        (strong if score >= .3 else weak).append(glyph)
    return list(_rows(strong, weak)), ids


def align(rows, targets):
    """One-to-one matching by vertical centre only. Exclude ambiguous reference singletons."""
    refs = [j for j, t in enumerate(targets) if t.second is not None]
    if not rows or not refs:
        return {}
    cost = np.array([[abs(r.y-targets[j].y) / max(r.h, targets[j].h) for j in refs] for r in rows])
    # Maximize number of plausible pairs before minimizing total displacement.
    idx = linear_sum_assignment(np.where(cost <= .5, cost, len(rows)+1))
    return {int(i): refs[j] for i, j in zip(*idx, strict=True) if cost[i, j] <= .5}


def word(row):
    return row.first.char + (row.second.char if row.second else "")


def reference_tick(row):
    if row is None or row.second is None or row.second.char not in "M02468" or row.first.char == "M":
        return None
    return 5 * int(row.first.char) + int(row.second.char.replace("M", "0")) // 2


def replace_columns(rows, targets, alignment, columns):
    """Oracle substitution. Keep grouping, scores, other characters and coordinates fixed."""
    out = list(rows)
    for i, j in alignment.items():
        if rows[i].second is None:
            continue
        a, b = rows[i], targets[j]
        for key in columns:
            src, ref = getattr(a, key), getattr(b, key)
            if abs(src.x - ref.x) <= .75 * max(src.w, ref.w):
                a = a._replace(**{key: src._replace(char=ref.char)})
        out[i] = a
    return out


def translations(rows, ticks):
    """Every legal whole-metre translation leaves all transition costs unchanged."""
    scores = np.array([_evidence(r) for r in rows])
    answer = []
    for shift in range(-((min(ticks)-1)//5), (49-max(ticks))//5 + 1):
        indices = np.array(ticks) + shift * 5 - 1
        votes = scores[np.arange(len(rows)), indices]
        answer.append(dict(shift_m=shift, score=float(votes.sum()), votes=votes.tolist()))
    return sorted(answer, key=lambda d: -d["score"])


def integer_offset(decoded):
    """Signed predicted minus reference metres, only for uniform whole-metre differences."""
    offsets = {r["tick"] - r["target_tick"] for r in decoded if r["target_tick"] is not None}
    if len(offsets) == 1:
        steps = offsets.pop()
        if steps % 5 == 0:
            return steps // 5
    return None


def diagnostic(sample, inputs, baseline):
    boxes, labels, scores, water = inputs
    gt_boxes, gt_labels, gt_water = original_targets(sample)
    rows, ids = observations(boxes, labels, scores)
    line = baseline["waterline_y_raw"]
    rows = [r for r in rows if r.y < line]
    ticks = decode(rows)
    if [t/5 for t in ticks] != [s["value"] for s in baseline["scales"] if not s["is_inferred"]]:
        raise ValueError("Trace differs from baseline")
    targets, _ = observations(gt_boxes, gt_labels, np.ones(len(gt_labels)))
    aligned = align(rows, targets)
    decoded = []
    for i, (row, k) in enumerate(zip(rows, ticks, strict=True)):
        j = aligned.get(i)
        ref = reference_tick(targets[j]) if j is not None else None
        decoded.append(dict(y=row.y, height=row.h, tick=k, observed=word(row), target_row=j, target_tick=ref,
                            indices=[ids[id(g)] for g in row[2:] if g], scores=[g.score for g in row[2:] if g]))
    reader = Reader(CLASS_NAMES)

    def replay(b, l, s, w):
        reader.add(sample["name"], None, b, l, s, w)
        return reader.rows[-1]

    def fix(*cols):
        changed = replace_columns(rows, targets, aligned, cols)
        path = decode(changed)
        return max(0., _depth(changed, path, line)) if path else None

    wet = replay(boxes, labels, scores, gt_water) if gt_water is not None else {}
    marks = gt_boxes, gt_labels, np.ones(len(gt_labels))
    depths = dict(left=fix("first"), right=fix("second"), both=fix("first", "second"),
                  water=wet.get("draft_m"), marks=replay(*marks, water)["draft_m"],
                  all=replay(*marks, gt_water)["draft_m"] if wet else None)
    truth = sample["truth"]
    errors = {k: abs(d-truth)*100 if d is not None else None for k, d in depths.items()}
    return dict(name=sample["name"], truth_m=truth, draft_m=baseline["draft_m"], error_cm=baseline["error_cm"],
                unclipped_m=_depth(rows, ticks, line), line_y=line, target_y=wet.get("waterline_y_raw"),
                integer_offset_m=integer_offset(decoded),
                observed=decoded, target=[dict(y=t.y, word=word(t)) for t in targets],
                translations=translations(rows, ticks), oracle_m=depths, oracle_error_cm=errors)


def anchor_evidence(case, probabilities):
    """Use the reference translation only here, never to choose a new reading."""
    offset = case["integer_offset_m"]
    if not offset or not any(t["shift_m"] == -offset for t in case["translations"]):
        return
    ranks = []
    for row in case["observed"]:
        if len(row["indices"]) != 2:
            continue
        digit = str(row["tick"] // 5 - offset)
        if digit not in CLASS_NAMES:
            continue
        if probabilities is not None:
            q = probabilities[row["indices"][0]]
            ranks.append(1 + int(np.count_nonzero(q > q[CLASS_NAMES.index(digit)])))
        elif row["observed"][0] == digit:
            ranks.append(1)
    case["best_left_rank"] = min(ranks, default=None)


def run(cache, reference, data, group, scores=None):
    manifest = read_json(cache / "manifest.json")
    report = read_json(reference / "summary.json")
    if report["manifest_sha256"] != sha256(cache / "manifest.json"):
        raise ValueError("Cache and reference do not share a manifest")
    samples = manifest["splits"][group]
    if load_split(data, group) != samples:
        raise ValueError("Current annotations or pixels differ from cached inputs")
    if scores:
        meta = read_json(scores / group / "manifest.json")
        if meta["checkpoint"] != report["checkpoint_sha256"] or tuple(meta["classes"]) != CLASS_NAMES:
            raise ValueError("Incompatible character scores")
    baseline = read_json(reference / group / "readings.json")
    reader = Reader(CLASS_NAMES)
    failures = []
    for sample, ref in zip(samples, baseline, strict=True):
        name = sample["name"]
        source = cache / group / (name + ".npz")
        with np.load(source, allow_pickle=False) as d:
            inputs = tuple(d[k] for k in ("boxes", "labels", "scores", "mask"))
        result = reader.add(name, sample["truth"], *inputs)
        if dict(reader.rows[-1], scales=[asdict(s) for s in result.scales]) != ref:
            raise ValueError(f"Cannot reproduce {name}")
        if ref["error_cm"] is not None and round(ref["error_cm"], 10) > 20:
            case = diagnostic(sample, inputs, ref)
            p = checked_inputs(scores / group / source.name, source)[1] if scores else None
            anchor_evidence(case, p)
            failures.append(case)
    shifts = [case for case in failures if case["integer_offset_m"]]
    return dict(checked=reader.compute(), by_observed_rows=Counter(len(d["observed"]) for d in failures),
                integer_offsets=Counter(d["integer_offset_m"] for d in shifts),
                integer_error_cm=sum(d["error_cm"] for d in shifts),
                total_failure_error_cm=sum(d["error_cm"] for d in failures),
                all_classes=scores is not None,
                best_left_ranks=Counter(d.get("best_left_rank") for d in shifts),
                failures=failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--scores", type=Path, help="Optional per-class cache for alternative digit ranks")
    parser.add_argument("--group", choices=("test", "field"), default="field")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure(threads=3)
    report = run(args.cache, args.reference, args.data, args.group, args.scores)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "diagnosis.json", report)
    print(report["checked"], len(report["failures"]))


if __name__ == "__main__":
    main()
