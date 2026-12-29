"""Paired original, V8 and V9 evaluation from fixed queries and original image pixels."""
import argparse
import csv
import hashlib
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from archive.reading_v8.evaluate import metrics, paired
from archive.reading_v8 import matcher
from shipdraft.data import FOLDERS
from shipdraft.runtime import DATA, configure, read_json, sha256, write_json
from shipdraft.vision import CLASS_NAMES
from .glyph import WEIGHTS, load_model
from .rerank import STAGES, predict

REFERENCES = ("baseline", "v8.3_top1", "v8.3")


def error_cm(depth, truth):
    return None if depth is None or truth is None else 100 * abs(truth - depth)


def changes(before, after):
    report = paired(before, after)
    if report["n"]:
        a, b = np.array([(x["error_cm"], y["error_cm"]) for x, y in zip(before, after, strict=True)
                         if x["error_cm"] is not None and y["error_cm"] is not None]).round(10).T
        report.update(improved=int((a > b).sum()), worse=int((a < b).sum()),
                      lost_lt5_to_gt20=int(((a < 5) & (b > 20)).sum()),
                      increase_gt100=int(((b - a) > 100).sum()))
    return report


def compare(model, images, root, split, output, weights, repeats):
    cache, reference = root / "cache" / split, root / "comparison" / split
    manifest = read_json(cache / "manifest.json")
    old = read_json(reference / "summary.json")
    if (tuple(manifest["classes"]) != CLASS_NAMES or manifest["split"] != split
            or old["checkpoint"] != manifest["checkpoint"] or old["matcher_sha256"] != sha256(matcher.__file__)):
        raise ValueError("Inconsistent V8 inputs or decoder")
    results = {k: read_json(reference / (k + ".json")) for k in REFERENCES}
    for rows in results.values():
        for sample, row in zip(manifest["rows"], rows, strict=True):
            if (row["name"] != sample["name"] or row["truth_m"] != sample["truth"]
                    or row["error_cm"] != error_cm(row["draft_m"], sample["truth"])):
                raise ValueError(f"Unpaired reference or inconsistent error for {sample['name']}")
    results.update({k: [] for k in STAGES})
    traces, times = [], []
    output.mkdir(parents=True, exist_ok=False)
    for sample, prior in zip(manifest["rows"], results["v8.3"], strict=True):
        name, truth = sample["name"], sample["truth"]
        path = images / name
        pixels = cv2.imread(str(path))
        if pixels is None or hashlib.sha256(pixels).hexdigest() != sample["pixels"]:
            raise ValueError(f"Image mismatch for {name}")
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        with np.load(cache / (name + ".npz")) as item:
            args = (model, gray, item["boxes"], item["probabilities"], item["mask"])
        elapsed = []
        for rep in range(repeats):
            start = perf_counter()
            current = predict(*args)
            elapsed.append(1000 * (perf_counter() - start))
            if rep and current != previous:
                raise ValueError(f"Unstable replay for {name}")
            previous = current
        times.append(float(np.median(elapsed)))
        source, outputs, trace = current
        if dict(source, name=name, truth_m=truth, error_cm=error_cm(source["draft_m"], truth)) != prior:
            raise ValueError(f"Unexpected V8 replay for {name}")
        traces.append(dict(name=name, observations=trace))
        for key, result in outputs.items():
            error = error_cm(result["draft_m"], truth)
            results[key].append(dict(name=name, truth_m=truth, status=source["status"], error_cm=error,
                                     waterline_y_raw=source["waterline_y_raw"], **result))
    report = dict(checkpoint=manifest["checkpoint"], glyph_sha256=sha256(weights), repeats=repeats,
                  code={p: sha256(Path(__file__).with_name(p)) for p in ("rerank.py", "glyph.py", "evaluate.py")},
                  combined_median_ms=float(np.median(times)), combined_p95_ms=float(np.percentile(times, 95)),
                  stages={})
    subset = [i for i, row in enumerate(results["v8.3"]) if 1 <= row["observed_rows"] <= 2]
    for key, rows in results.items():
        item = dict(all=metrics(rows), short=metrics([rows[i] for i in subset]),
                    paired={k: changes(results[k], rows) for k in REFERENCES})
        report["stages"][key] = item
        print(split, key, item["all"], flush=True)
        write_json(output / (key + ".json"), rows)
    write_json(output / "evidence.json", traces)
    write_json(output / "summary.json", report)
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["name", "truth_m", "baseline_status", "v8.3_top1_status", "v8.3_and_v9_status",
                         "waterline_y_raw", "observed_rows",
                         *[f"{k}_{col}" for k in results for col in ("draft_m", "error_cm")],
                         *[f"{k}_rank" for k in STAGES]])
        for i, row in enumerate(results["v8.3"]):
            writer.writerow([row["name"], row["truth_m"], *[results[k][i]["status"] for k in REFERENCES],
                             row["waterline_y_raw"], row["observed_rows"],
                             *[rs[i][c] for rs in results.values() for c in ("draft_m", "error_cm")],
                             *[results[k][i]["rank"] for k in STAGES]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v8", type=Path, required=True, help="Root containing cache/ and comparison/")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--splits", nargs="+", choices=("val", "test", "field", "extra"), default=["val"])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Expected positive repeats")
    configure(threads=3)
    model = load_model(args.weights, args.device)
    for split in args.splits:
        images = args.data / (FOLDERS[split] if split != "extra" else "images")
        compare(model, images, args.v8, split, args.output / split, args.weights, args.repeats)


if __name__ == "__main__":
    main()
