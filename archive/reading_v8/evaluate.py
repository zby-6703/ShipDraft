"""Compare the baseline, soft labels, global alignment and ambiguity flags on the same crops."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from archive.reading_v7 import Reader
from shipdraft.runtime import configure, read_json, sha256, write_json
from shipdraft.vision import CLASS_NAMES
from .matcher import JointReader, STAGES


def metrics(rows):
    reader = Reader(CLASS_NAMES)
    reader.rows = rows
    result = reader.compute()
    errors = [round(r["error_cm"], 10) for r in rows if r["error_cm"] is not None]
    result.update(lt5=sum(x < 5 for x in errors), lt10=sum(x < 10 for x in errors),
                  gt20=sum(x > 20 for x in errors), gt50=sum(x > 50 for x in errors))
    return result


def paired(reference, current):
    errors = []
    for a, b in zip(reference, current, strict=True):
        if (a["name"], a["truth_m"], a["waterline_y_raw"]) != (b["name"], b["truth_m"], b["waterline_y_raw"]):
            raise ValueError(f"Unpaired sample or waterline changed: {a['name']}")
        if a["error_cm"] is not None and b["error_cm"] is not None:
            errors.append([a["error_cm"], b["error_cm"]])
    if not errors:
        return dict(n=0)
    before, after = np.array(errors).T
    a, b = before.round(10), after.round(10)
    return dict(n=len(a), mae_before_cm=float(before.mean()), mae_after_cm=float(after.mean()),
                gt20_to_lt10=int(((a > 20) & (b < 10)).sum()), lt10_to_gt20=int(((a < 10) & (b > 20)).sum()),
                new_gt20=int(((a <= 20) & (b > 20)).sum()), resolved_gt20=int(((a > 20) & (b <= 20)).sum()),
                lost_lt5=int(((a < 5) & (b >= 5)).sum()), gained_lt5=int(((a >= 5) & (b < 5)).sum()))


def withhold_flagged(rows):
    """Policy simulation only. Keep the unmodified raw comparison for equal-coverage analysis."""
    return [dict(r, draft_m=None, error_cm=None, status="uncertain") if r.get("flags") else r for r in rows]


def compare(folder, output, repeats):
    manifest = read_json(folder / "manifest.json")
    if tuple(manifest["classes"]) != CLASS_NAMES or folder.name != manifest["split"]:
        raise ValueError("Wrong class order or split")
    output.mkdir(parents=True, exist_ok=False)
    readers = {"baseline": Reader(CLASS_NAMES), **{stage: JointReader(stage) for stage in STAGES},
               "v8.3_top1": JointReader("v8.3")}
    times = {stage: [] for stage in readers}
    for index, sample in enumerate(manifest["rows"]):
        name, truth = sample["name"], sample["truth"]
        with np.load(folder / (name + ".npz")) as data:
            boxes, p, mask = data["boxes"], data["probabilities"], data["mask"]
        # Matched control: same boxes, confidences and decoder, no secondary glyph scores.
        top1 = np.zeros_like(p)
        top1[np.arange(len(p)), p.argmax(1)] = p.max(1)
        # Rotate order. Timings cover only the CPU reader, excluding cache I/O.
        durations = {stage: [] for stage in readers}
        for rep in range(repeats):
            offset = (index + rep) % len(readers)
            stages = list(readers)
            for stage in stages[offset:] + stages[:offset]:
                reader = readers[stage]
                start = perf_counter()
                if stage == "baseline":
                    reader.add(name, truth, boxes, p.argmax(1), p.max(1), mask)
                else:
                    reader.add_scores(name, truth, boxes, top1 if stage == "v8.3_top1" else p, mask)
                durations[stage].append(1000 * (perf_counter() - start))
                if rep and reader.rows.pop() != reader.rows[-1]:
                    raise ValueError(f"Non-reproducible {stage} result for {name}")
        for stage, latencies in durations.items():
            times[stage].append(float(np.median(latencies)))

    results = {key: r.rows for key, r in readers.items()}
    results["withheld"] = withhold_flagged(results["v8.3"])
    short = [i for i, r in enumerate(results["v8.1"]) if 1 <= r["observed_rows"] <= 2]
    report = dict(checkpoint=manifest["checkpoint"], matcher_sha256=sha256(Path(__file__).with_name("matcher.py")),
                  repeats=repeats, stages={})
    for key, rows in results.items():
        item = dict(all=metrics(rows), short=metrics([rows[i] for i in short]),
                    paired=paired(results["baseline"], rows))
        if key in times:
            item.update(median_ms=float(np.median(times[key])), p95_ms=float(np.percentile(times[key], 95)))
        report["stages"][key] = item
        write_json(output / (key + ".json"), rows)
        print(folder.name, key, item["all"], flush=True)
    report["secondary_scores"] = paired(results["v8.3_top1"], results["v8.3"])
    report["flagged"] = metrics([r for r in results["v8.3"] if r.get("flags")])
    write_json(output / "summary.json", report)
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["name", "truth_m", "observed_rows", "waterline_y_raw",
                         *[f"{v}_{k}" for v in results for k in ("status", "draft_m", "error_cm")],
                         "weak_pairs", "integer_support", "flags", "alternative_m", "gap"])
        for i, r in enumerate(results["v8.3"]):
            alt = (r.get("alternatives") or [{}])[0]
            writer.writerow([r["name"], r["truth_m"], r["observed_rows"], r["waterline_y_raw"],
                             *[rows[i][k] for rows in results.values() for k in ("status", "draft_m", "error_cm")],
                             r["weak_pairs"], r.get("anchor"), " ".join(r.get("flags", [])),
                             alt.get("depth_m"), alt.get("gap")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=("val", "test", "field"), default=["val"])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    configure(threads=3)
    for split in args.splits:
        compare(args.cache / split, args.output / split, args.repeats)


if __name__ == "__main__":
    main()
