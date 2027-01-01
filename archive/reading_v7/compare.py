"""Time the archived grid and current tick readers on identical shipdraft.evaluate caches."""
import argparse
import csv
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from archive.reading_v7 import Reader as GridReader
from shipdraft.reading import Reader
from shipdraft.runtime import ROOT, configure, read_json, sha256, write_json
from shipdraft.vision import CLASS_NAMES


def paired(old, new):
    common, lost, gained = [], [], []
    for a, b in zip(old, new, strict=True):
        if (a["name"], a["truth_m"]) != (b["name"], b["truth_m"]):
            raise ValueError("Mismatched inputs")
        x, y = a["error_cm"], b["error_cm"]
        if x is not None and y is not None:
            common.append((x, y))
        elif x is not None:
            lost.append(x)
        elif y is not None:
            gained.append(y)
    x, y = np.array(common).reshape(-1, 2).T
    return dict(common=len(x), old_mae_cm=float(x.mean()) if len(x) else None,
                new_mae_cm=float(y.mean()) if len(y) else None,
                lost=len(lost), gained=len(gained),
                lost_mae_cm=float(np.mean(lost)) if lost else None,
                gained_mae_cm=float(np.mean(gained)) if gained else None,
                gt20_to_lt10=int(((x.round(10) > 20) & (y.round(10) < 10)).sum()),
                lt10_to_gt20=int(((x.round(10) < 10) & (y.round(10) > 20)).sum()))


def compare(folder, samples, output, repeats):
    saved = read_json(folder / "readings.json")
    inputs = []
    for sample, row in zip(samples, saved, strict=True):
        name = sample["name"]
        if (name, sample["truth"]) != (row["name"], row["truth_m"]):
            raise ValueError(f"Manifest mismatch for {name}")
        with np.load(folder / (name + ".npz"), allow_pickle=False) as data:
            inputs.append((name, sample["truth"], data["boxes"], data["labels"], data["scores"], data["mask"]))

    readers = [GridReader(CLASS_NAMES), Reader(CLASS_NAMES)]
    times = np.empty((2, repeats, len(inputs)))
    traces = []
    for rep in range(repeats + 1):  # first full pass is warmup
        for i, args in enumerate(inputs):
            first = (i + rep) % 2
            for index in (first, 1-first):
                reader = readers[index]
                start = perf_counter_ns()
                result = reader.add(*args)
                duration = perf_counter_ns() - start
                if rep:
                    times[index, rep-1, i] = duration / 1e6
                    if reader.rows.pop() != reader.rows[i]:
                        raise ValueError(f"Non-deterministic reading for {args[0]}")
                elif index == 0:
                    if reader.rows[i] != saved[i]:
                        raise ValueError(f"Cannot reproduce original reading for {args[0]}")
                else:
                    traces.append([asdict(s) for s in result.scales])

    output.mkdir()
    latency = np.median(times, axis=1)
    report = dict(paired=paired(readers[0].rows, readers[1].rows))
    for method, reader, ms in zip(("old", "new"), readers, latency, strict=True):
        errors = [round(r["error_cm"], 10) for r in reader.rows if r["error_cm"] is not None]
        report[method] = dict(reader.compute(), statuses=dict(Counter(r["status"] for r in reader.rows)),
                              lt5=sum(x < 5 for x in errors), lt10=sum(x < 10 for x in errors),
                              gt20=sum(x > 20 for x in errors), median_ms=float(np.median(ms)),
                              mean_ms=float(ms.mean()), p95_ms=float(np.percentile(ms, 95)))
    write_json(output / "readings.json", [dict(r, scales=s) for r, s in zip(readers[1].rows, traces, strict=True)])
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "truth_m", *[f"{m}_{k}" for m in ("old", "new")
                                              for k in ("status", "draft_m", "error_cm", "ms")],
                         "observed", "decoded"])
        for i, (a, b) in enumerate(zip(saved, readers[1].rows, strict=True)):
            writer.writerow([a["name"], a["truth_m"],
                             a["status"], a["draft_m"], a["error_cm"], latency[0, i],
                             b["status"], b["draft_m"], b["error_cm"], latency[1, i],
                             " ".join(s["raw_char"] or "__" for s in traces[i]),
                             " ".join(s["corrected"] for s in traces[i])])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Expected at least one timed pass")
    configure(threads=3)
    manifest = args.cache / "manifest.json"
    splits = read_json(manifest)["splits"]
    original = read_json(args.cache / "summary.json")
    args.output.mkdir(parents=True, exist_ok=False)
    files = ("archive/reading_v7/algorithm.py", "shipdraft/algorithm.py", "shipdraft/reading.py")
    report = dict(checkpoint_sha256=original["checkpoint_sha256"], manifest_sha256=sha256(manifest),
                  code_sha256={p: sha256(ROOT / p) for p in files}, repeats=args.repeats)
    for group in ("test", "field"):
        result = compare(args.cache / group, splits[group], args.output / group, args.repeats)
        if any(result["old"][k] != v for k, v in original[group]["reading"].items()):
            raise ValueError(f"Baseline metrics differ for {group}")
        report[group] = result
        print(group, result, flush=True)
    write_json(args.output / "summary.json", report)


if __name__ == "__main__":
    main()
