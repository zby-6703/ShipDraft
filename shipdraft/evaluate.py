"""Restore predictions to original pixels before scoring either task."""
import argparse
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_convert

from .data import Crops, original_targets, scan
from .geometry import restore_instances
from .runtime import DATA, DEFAULT_WEIGHTS, RUNS, configure, read_json, sha256, write_json
from .vision import CLASS_NAMES, WATER_ID, RFDETRSegNano
from .metrics import InstanceMetrics, Metrics
from .reading import Reader


def eval_batch(items):
    images, geometries, indices = zip(*items)
    return torch.stack(images), geometries, indices


def instance_observations(geo, boxes, labels, scores, mask_logits):
    """Preserve all character scores for AP and combine water masks for the reader."""
    instances = restore_instances(geo, boxes, labels, scores, mask_logits, score_thresh=0.)
    marks = instances.labels != WATER_ID
    result = instances.boxes[marks], instances.labels[marks], instances.scores[marks], instances.water_mask()
    return result, instances


def _m_as_zero(labels):
    """PLC uses 0 for both glyphs. Leave the reader's original predictions intact."""
    return np.where(labels == CLASS_NAMES.index("M"), CLASS_NAMES.index("0"), labels)


@torch.inference_mode()
def evaluate(net, loader, output=None):
    net.eval()
    metrics = Metrics(CLASS_NAMES)
    instance_metrics = InstanceMetrics()
    reader = Reader(CLASS_NAMES) if output else None
    if output:
        output.mkdir(parents=True, exist_ok=True)
    for images, geometries, indices in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(images.cuda(non_blocking=True))
        scores, labels = pred["pred_logits"].float().sigmoid().max(-1)
        boxes = box_convert(pred["pred_boxes"].float(), "cxcywh", "xyxy")
        masks = pred["pred_masks"]
        values = [t.cpu().numpy() for t in (boxes, labels, scores, masks.float())]
        for idx, geo, *item in zip(indices, geometries, *values, strict=True):
            row = loader.dataset.rows[idx]
            gt_boxes, gt_labels, gt_mask = original_targets(row)
            result, instances = instance_observations(geo, *item)
            boxes_i, labels_i, scores_i, mask = result
            scored_instances, scored_labels = instances, labels_i
            if loader.dataset.m_as_zero:
                if gt_labels is not None:
                    gt_labels = _m_as_zero(gt_labels)
                scored_instances = replace(instances, labels=_m_as_zero(instances.labels))
                scored_labels = _m_as_zero(labels_i)
            instance_metrics.add(gt_boxes, gt_labels, gt_mask, scored_instances)
            metrics.add(gt_boxes, gt_labels, gt_mask, boxes_i, scored_labels, scores_i, mask)
            if reader:
                details = reader.add(row["name"], row["truth"], *result)
                reader.rows[-1]["scales"] = [asdict(s) for s in details.scales]
                # Store exactly the observations used by the reader for later paired ablations.
                np.savez_compressed(output / (row["name"] + ".npz"), boxes=boxes_i, labels=labels_i,
                                    scores=scores_i, mask=mask, query_ids=instances.query_ids,
                                    instance_boxes=instances.boxes, instance_labels=instances.labels,
                                    instance_scores=instances.scores, instance_masks=instances.masks)
    report = metrics.compute()
    report.update(instance_metrics.compute())
    if loader.dataset.m_as_zero:
        report["character_aliases"] = {"M": "0"}
    if reader:
        report["reading"] = reader.compute()
        write_json(output / "readings.json", reader.rows)
        write_json(output / "metrics.json", report)
    return report


@torch.inference_mode()
def benchmark(net, image, repeats=100):
    """Sequential batch-one model latency on a device-resident validation crop."""
    net.eval()
    x = image[None].cuda()
    times = []
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for _ in range(20):
            net(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(repeats):
            start = time.perf_counter()
            net(x)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
    return dict(params=sum(p.numel() for p in net.parameters()), repeats=repeats,
                median_ms=float(np.median(times)), mean_ms=float(np.mean(times)),
                p95_ms=float(np.percentile(times, 95)), peak_mib=torch.cuda.max_memory_allocated()/2**20)


def test_checkpoint(weights, root, output, batch=16, workers=4, *, resume=False):
    """Run the frozen checkpoint on both test sets. No optimizer or initializer is required."""
    manifest = scan(root, include_tests=True)
    if output.exists() and any(output.iterdir()):
        if not resume or (output / "summary.json").exists() or not (output / "manifest.json").is_file():
            raise FileExistsError(f"Use a fresh evaluation directory: {output}")
        if read_json(output / "manifest.json") != manifest:
            raise ValueError("Test data changed since the interrupted evaluation")
    net = RFDETRSegNano.from_checkpoint(weights).cuda()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "manifest.json", manifest)
    val = Crops(root, manifest, "val")
    report = dict(checkpoint_sha256=sha256(weights), hw=net.hw, speed=benchmark(net, val[0][0]))
    for group in ("test", "field"):
        data = Crops(root, manifest, group)
        batches = DataLoader(data, batch_size=batch, collate_fn=eval_batch, num_workers=workers, pin_memory=True)
        result = evaluate(net, batches, output / group)
        report[group] = result
        print(group, "AP", result["ap"], "water IoU", result["water_iou"], result["reading"], flush=True)
    write_json(output / "summary.json", report)
    print("Saved", output / "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=RUNS / time.strftime("eval_%Y%m%d_%H%M%S"))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    configure(threads=3)
    test_checkpoint(args.weights, args.data, args.output, args.batch, args.workers)


if __name__ == "__main__":
    main()
