"""Compare whole-metre translations on frozen query scores without changing the default reader."""
import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from shipdraft.algorithm import _depth, mark
from shipdraft.reading import Reader
from shipdraft.runtime import configure, read_json, sha256, write_json
from shipdraft.vision import CLASS_NAMES
from .diagnose import checked_inputs, observations


def winner(votes):
    best = max(votes.values(), default=0)
    choices = [k for k, value in votes.items() if value >= best - 1e-6]
    return choices[0] if best > 1e-6 and len(choices) == 1 else 0


def shifts(rows, ticks, water, ids, probabilities):
    """Keep gaps and phases fixed. Return top-one, top-two and agreed shifts in metres."""
    if len(rows) < 2:
        return 0, 0, 0
    lower, upper = -((ticks[-1]-1)//5), (49-ticks[0])//5
    first, both = defaultdict(float), defaultdict(float)
    for row, tick in zip(rows, ticks, strict=True):
        a, b = row.first, row.second
        # A right-slot match adds the same constant to all translations.
        match = (b or a).char.replace("0", "M") == mark(tick)[1]
        if b is None and match:
            continue
        distance = water - row.y
        weight = distance / (distance + row.h)
        if match:
            weight *= 1 + b.score
        if a.char != "M":
            shift = int(a.char) - tick // 5
            if lower <= shift <= upper:
                first[shift] += weight * a.score
                both[shift] += weight * a.score
        if b is not None:
            scores = probabilities[ids[id(a)]]
            # Include ties for second place. An M on the left cannot name a metre.
            cutoff = np.partition(scores, -2)[-2]
            for char, score in zip(CLASS_NAMES, scores, strict=True):
                if char != "M" and char != a.char and score >= cutoff:
                    shift = int(char) - tick // 5
                    if lower <= shift <= upper:
                        both[shift] += weight * float(score)
    one, two = winner(first), winner(both)
    return one, two, one if one == two else 0


def summarize(reader, baseline):
    stats = reader.compute()
    pairs = [(a["error_cm"], b["error_cm"]) for a, b in zip(baseline.rows, reader.rows, strict=True)
             if a["error_cm"] is not None]
    x, y = np.array(pairs).reshape(-1, 2).round(10).T
    return dict(stats, lt5=int(sum(y < 5)), lt10=int(sum(y < 10)), gt20=int(sum(y > 20)),
                fixed=int(sum((x > 20) & (y <= 20))), new=int(sum((x <= 20) & (y > 20))),
                improved=int(sum(y < x)), worsened=int(sum(y > x)))


def compare(folder, checkpoint, cache, samples, saved, repeats):
    manifest = read_json(folder / "manifest.json")
    if (manifest["checkpoint"] != checkpoint or tuple(manifest["classes"]) != CLASS_NAMES
            or manifest["split"] != folder.name):
        raise ValueError(f"Incompatible score cache in {folder}")
    items, changes, timed = manifest["rows"], [], []
    if saved is not None and not len(items) == len(samples) == len(saved):
        raise ValueError("Incomplete cache")
    readers = {k: Reader(CLASS_NAMES) for k in ("baseline", "top1", "top2", "agreement")}
    baseline = readers["baseline"]
    for i, item in enumerate(items):
        name = item["name"]
        path = folder / (name + ".npz")
        inputs, p = checked_inputs(path, cache / path.name if cache else None)
        result = baseline.add(name, item["truth"], *inputs)
        base = baseline.rows[-1]
        if saved is not None:
            if (any(samples[i][k] != item[k] for k in item)
                    or dict(base, scales=[asdict(s) for s in result.scales]) != saved[i]):
                raise ValueError(f"Different reference for {name}")
        offsets = (0, 0, 0)
        if base["draft_m"] is not None:
            line = base["waterline_y_raw"]
            rows, ids = observations(*inputs[:3])
            rows = [r for r in rows if r.y < line]
            ticks = result.debug_info["ticks"]
            raw = _depth(rows, ticks, line)
            if max(0., raw) != base["draft_m"]:
                raise ValueError(f"Different row geometry for {name}")
            timed.append((rows, ticks, line, ids, p))
            offsets = shifts(*timed[-1])
        if any(offsets):
            changes.append(dict(base, top1=offsets[0], top2=offsets[1], agreement=offsets[2], unclipped_m=raw))
        for key, offset in zip(("top1", "top2", "agreement"), offsets, strict=True):
            record = base.copy()
            if offset:
                depth = max(0., raw + offset)
                error = abs(depth - item["truth"]) * 100 if item["truth"] is not None else None
                record.update(draft_m=depth, raw_draft_m=depth, error_cm=error)
            readers[key].rows.append(record)

    durations = []
    if timed:
        for _ in range(repeats):
            start = perf_counter_ns()
            for args in timed:
                shifts(*args)
            durations.append((perf_counter_ns() - start) / 1000 / len(timed))
    metrics = {k: summarize(v, baseline) for k, v in readers.items()}
    return dict(metrics=metrics, changes=changes, timed=len(timed), selector_us=durations,
                median_us=median(durations) if durations else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure(threads=3)
    ref = read_json(args.reference / "summary.json")
    if ref["manifest_sha256"] != sha256(args.cache / "manifest.json"):
        raise ValueError("Incompatible reference manifest")
    splits = read_json(args.cache / "manifest.json")["splits"]
    report = {}
    for group in ("val", "test", "field"):
        cache = args.cache / group if group != "val" else None
        saved = read_json(args.reference / group / "readings.json") if cache else None
        report[group] = compare(args.scores / group, ref["checkpoint_sha256"], cache,
                                splits.get(group), saved, repeats=7)
        print(group, report[group]["metrics"]["agreement"], report[group]["median_us"])
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "comparison.json", report)


if __name__ == "__main__":
    main()
