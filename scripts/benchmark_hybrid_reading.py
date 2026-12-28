"""Measure batch-one latency after all hybrid_reading checkpoints have been selected."""
import argparse
import csv
import gc
import hashlib
from pathlib import Path
import sys
from time import perf_counter_ns

import cv2
import numpy as np
import torch
from torchvision.ops import box_convert

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from archive.comparison.models import (LITERATURE, build, draft_inputs, predict, reference_modules,
                                       structure_reader, structured)
from archive.shipdraft.geometry import INPUT_HW, preprocess_image
from archive.shipdraft.runtime import configure, read_json, sha256, write_json


def forward(method, net, images, geo):
    """The native model entry point, starting with a tensor already on the GPU."""
    if method in LITERATURE:
        return net(images)
    if method == "draftformer_structure":
        return net(draft_inputs(images))
    if method == "shipdraft":
        return net(images, [geo])
    regions = [geo["valid_region_xyxy"]]
    if method == "shipdraft_structure":
        return net.visual(images, images.new_tensor(regions))[0]
    if method == "sdrnet":
        # This model uses geometry to choose its OCR input inside read().
        return net.read(images, regions)
    raise ValueError(method)


def pipeline(method, name, net, path, reader):
    """Start at the local image file and return one CPU draft value or a missing reading."""
    image, geo = preprocess_image(path)
    images = image[None].cuda()
    if name != "shipdraft":
        return predict(name, net, images, [geo], reader)[method][0]
    output = forward(method, net, images, geo)
    if method == "shipdraft":
        return output["draft_m"].item(), "ok"
    scores, labels = output["char_logits"][0].sigmoid().max(-1)
    h, w = INPUT_HW
    boxes = box_convert(output["char_boxes"][0], "cxcywh", "xyxy").cpu().numpy() * [w, h, w, h]
    return structured(reader, geo, boxes, labels.cpu().numpy(), scores.cpu().numpy(),
                      (output["mask_logits"][0] > 0).cpu().numpy())


def timed(callback, *args):
    torch.cuda.synchronize()
    start = perf_counter_ns()
    value = callback(*args)
    torch.cuda.synchronize()
    return (perf_counter_ns() - start) / 1e6, value


def latency(samples):
    return dict(mean_ms=float(np.mean(samples)), median_ms=float(np.median(samples)),
                p95_ms=float(np.percentile(samples, 95)), fps=1000. / float(np.mean(samples)))


@torch.inference_mode()
def measure(method, name, net, paths, warmup, repeats):
    reader = structure_reader()
    for i in range(warmup):
        pipeline(method, name, net, paths[i % len(paths)], reader)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for repeat in range(repeats):
        for path in paths:
            image, geo = preprocess_image(path)
            images = image[None].cuda()
            ms, raw = timed(forward, method, net, images, geo)
            del raw, images
            total, (depth, status) = timed(pipeline, method, name, net, path, reader)
            rows.append(dict(method=method, repeat=repeat+1, image=path.name, forward_ms=ms,
                             pipeline_ms=total, draft_m=depth, status=status))
    stats = dict(method=method, samples=len(rows),
                 peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    for stage in ("forward", "pipeline"):
        stage_data = latency([row[f"{stage}_ms"] for row in rows])
        stats.update({f"{stage}_{key}": val for key, val in stage_data.items()})
    return stats, rows


def save_csv(path, data):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Completed comparison directory")
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.warmup, args.repeats) < 1:
        parser.error("Warmup and repeats must be positive")
    plan = read_json(args.output / "plan.json")
    summary = read_json(args.output / "summary.json")
    configure(plan["seed"], threads=2)
    if set(plan["models"]).intersection((*LITERATURE, "sdrnet")):
        if not args.reference_root:
            parser.error("Provide the same reference checkout as for training")
        reference_modules(args.reference_root)
    paths = []
    for row in read_json(args.output / "manifest.json")["splits"]["test"]:
        path = args.data / "images" / "test" / row["name"]
        image = cv2.imread(str(path))
        if image is None or hashlib.sha256(image).hexdigest() != row["pixels"]:
            raise ValueError(f"Test image changed: {path}")
        paths.append(path)
    stats, samples, hashes = [], [], {}
    for name in plan["models"]:
        checkpoint = args.output / name / "best.pt"
        hashes[name] = sha256(checkpoint)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net = build(name).cuda().eval()
        net.load_state_dict(saved["model"])
        methods = read_json(args.output / name / "test.json")["predictions"].keys()
        for method in methods:
            if saved["name"] != name or saved["epoch"] != summary["best_epochs"][method]:
                raise ValueError(f"Checkpoint mismatch for {name}")
            result, rows = measure(method, name, net, paths, args.warmup, args.repeats)
            result["epoch"] = saved["epoch"]
            stats.append(result)
            samples.extend(rows)
            print(result, flush=True)
        del net, saved
        gc.collect()
        torch.cuda.empty_cache()
    save_csv(args.output / "speed.csv", stats)
    save_csv(args.output / "speed_per_image.csv", samples)
    write_json(args.output / "speed.json",
               dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                    precision="float32", batch=1, warmup=args.warmup, repeats=args.repeats, test_images=len(paths),
                    input_hw=INPUT_HW, checkpoints=hashes, metrics=stats))


if __name__ == "__main__":
    main()
