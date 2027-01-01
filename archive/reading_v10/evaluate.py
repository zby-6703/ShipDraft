"""Replay frozen detections and compare depth, coverage and character corrections."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torchvision.ops import box_iou

from archive.reading_v8.evaluate import metrics
from archive.reading_v9.evaluate import changes, error_cm
from shipdraft.data import load_split
from archive.reading_v7 import Reader
from shipdraft.runtime import DATA, configure, read_json, sha256, write_json
from shipdraft.vision import CLASS_NAMES
from .matcher import RIGHT, predict
from .probe import BaselineMatcher


def ambiguity(paths):
    """Classify tied paths by which parts of the scale can still vary."""
    if len({tuple(np.diff(p)) for p in paths}) > 1:
        return "spacing"
    if len({p[0] % len(RIGHT) for p in paths}) > 1:
        return "phase"
    return "metres_only"


def baseline_pairs(inputs, reference):
    """Recover the exact box pairs used by the original scale matcher."""
    reader = Reader(CLASS_NAMES)
    matcher = BaselineMatcher()
    reader.estimator.matcher = matcher
    reader.add(reference["name"], reference["truth_m"], *inputs)
    if reader.rows[0] != reference:
        raise ValueError(f"Baseline replay mismatch for {reference['name']}")
    result = dict(boxes=[], observed=[], consensus=[])
    for row, word in zip(matcher.grid, matcher.consensus, strict=True):
        left, right = matcher._classify_left_right(row.boxes)
        if left and right:
            result["boxes"].append([[b.x1, b.y1, b.x2, b.y2] for b in (left, right)])
            result["observed"].append(left.cls_name + right.cls_name)
            result["consensus"].append(word)
    return result


def character_matches(result, sample):
    """Match independently per reader. Keys retain pair, column and annotation identity."""
    pairs = []
    for boxes, before, after in zip(result["boxes"], result["observed"], result["consensus"], strict=True):
        if len(boxes) >= 2:
            pair = tuple(boxes[0]), tuple(boxes[-1])
            pairs.extend((pair, col, before[col], after[col]) for col in (0, 1))
    matched = {}
    if not pairs or not sample["boxes"]:
        return len(pairs), matched
    boxes = torch.tensor([pair[col] for pair, col, *_ in pairs], dtype=torch.float64)
    iou = box_iou(boxes, torch.tensor(sample["boxes"], dtype=boxes.dtype)).numpy()
    indices = linear_sum_assignment(np.where(iou >= .5, iou, 0), maximize=True)
    for i, j in zip(*indices, strict=True):
        if iou[i, j] < .5:
            continue
        pair, col, before, after = pairs[i]
        matched[pair, col, j] = before, after, CLASS_NAMES[sample["labels"][j]]
    return len(pairs), matched


def outcomes(matches):
    counts = Counter(matched=0, wrong_before=0, fixed=0, damaged=0, undecided_wrong=0, undecided_correct=0)
    for before, after, expected in matches:
        counts["matched"] += 1
        counts["wrong_before"] += before != expected
        if after == "?":
            counts["undecided_wrong" if before != expected else "undecided_correct"] += 1
        else:
            counts["fixed"] += before != expected == after
            counts["damaged"] += before == expected != after
    return counts


def character_counts(result, sample):
    eligible, matched = character_matches(result, sample)
    return dict(eligible=eligible, **outcomes(matched.values()))


def compare(data, v8, v9, split, output):
    folder = v8 / "cache" / split
    manifest = read_json(folder / "manifest.json")
    if tuple(manifest["classes"]) != CLASS_NAMES or manifest["split"] != split:
        raise ValueError("Wrong class order or split")
    sources = {"baseline": v8 / "comparison", "v8.3": v8 / "comparison"}
    if v9:
        sources["v9.4"] = v9
    refs = {}
    for key, root in sources.items():
        if read_json(root / split / "summary.json")["checkpoint"] != manifest["checkpoint"]:
            raise ValueError(f"Checkpoint mismatch for {key}")
        refs[key] = read_json(root / split / (key + ".json"))
        if any(r["error_cm"] != error_cm(r["draft_m"], r["truth_m"]) for r in refs[key]):
            raise ValueError(f"Incorrect reference errors for {key}")

    rows, counts = [], Counter()
    common = {"baseline": Counter(), "v10": Counter()}
    for item, sample, original in zip(manifest["rows"], load_split(data, split), refs["baseline"], strict=True):
        name, truth = item["name"], item["truth"]
        if any(item[k] != sample[k] for k in ("pixels", "name", "truth")):
            raise ValueError(f"Mismatched annotation for {name}")
        with np.load(folder / (name + ".npz")) as cached:
            p = cached["probabilities"]
            inputs = cached["boxes"], p.argmax(1), p.max(1), cached["mask"]
        result = predict(*inputs, CLASS_NAMES)
        _, old = character_matches(baseline_pairs(inputs, original), sample)
        eligible, new = character_matches(result, sample)
        keys = old.keys() & new.keys()
        common["baseline"].update(outcomes(old[k] for k in keys))
        common["v10"].update(outcomes(new[k] for k in keys))
        result.update(name=name, truth_m=truth, error_cm=error_cm(result["draft_m"], truth),
                      characters=dict(eligible=eligible, **outcomes(new.values())))
        counts.update(result["characters"])
        rows.append(result)

    valid = [r for r in rows if r["truth_m"] is not None]
    summary = dict(checkpoint=manifest["checkpoint"], matcher_sha256=sha256(Path(__file__).with_name("matcher.py")),
                   all=metrics(rows), paired_characters=counts, common_characters=common, references={},
                   status=Counter(r["status"] for r in valid),
                   ambiguity=Counter(ambiguity(r["tick_paths"]) for r in valid if r["status"] == "ambiguous_scale"))
    for key, reference in refs.items():
        paired = changes(reference, rows)
        lost = [a for a, b in zip(reference, rows, strict=True)
                if a["error_cm"] is not None and b["error_cm"] is None]
        gained = [b for a, b in zip(reference, rows, strict=True)
                  if a["error_cm"] is None and b["error_cm"] is not None]
        summary["references"][key] = dict(all=metrics(reference), paired=paired,
                                          lost=metrics(lost), gained=metrics(gained))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "readings.json", rows)
    write_json(output / "summary.json", summary)
    print(split, summary["all"], summary["status"], counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--v8", type=Path, required=True, help="Root containing cache/ and comparison/")
    parser.add_argument("--v9", type=Path, help="Optional V9 output containing <split>/v9.4.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=("val", "test", "field"), default=["val"])
    args = parser.parse_args()
    configure(threads=3)
    for split in args.splits:
        compare(args.data, args.v8, args.v9, split, args.output / split)
