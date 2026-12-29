"""Restore predictions to original pixels before scoring either task."""
import time

import numpy as np
import torch
from torchvision.ops import box_convert

from archive.shipdraft.runtime import write_json
from draft_perception import WATER_ID
from draft_perception.geometry import restore, restore_instances

from .data import PUBLIC, original_targets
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


@torch.inference_mode()
def evaluate(net, loader, output=None):
    net.eval()
    metrics = Metrics(PUBLIC)
    instance_metrics = None
    reader = Reader(PUBLIC) if output else None
    if output:
        output.mkdir(parents=True, exist_ok=True)
    for images, geometries, indices in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(images.cuda(non_blocking=True))
        scores, labels = pred["pred_logits"].float().sigmoid().max(-1)
        boxes = box_convert(pred["pred_boxes"].float(), "cxcywh", "xyxy")
        instance_mode = "pred_masks" in pred
        if instance_mode and instance_metrics is None:
            instance_metrics = InstanceMetrics()
        masks = pred["pred_masks" if instance_mode else "mask_logits"]
        values = [t.cpu().numpy() for t in (boxes, labels, scores, masks.float())]
        for idx, geo, *item in zip(indices, geometries, *values, strict=True):
            row = loader.dataset.rows[idx]
            truth = original_targets(row)
            if instance_mode:
                result, instances = instance_observations(geo, *item)
                instance_metrics.add(*truth, instances)
            else:
                result = restore(geo, *item)
            metrics.add(*truth, *result)
            if reader:
                reader.add(row["name"], row["truth"], *result)
                # Store exactly the observations used by the reader for later paired ablations.
                boxes_i, labels_i, scores_i, mask = result
                extra = {}
                if instance_mode:
                    extra = dict(query_ids=instances.query_ids, instance_boxes=instances.boxes,
                                 instance_labels=instances.labels, instance_scores=instances.scores,
                                 instance_masks=instances.masks)
                np.savez_compressed(output / (row["name"] + ".npz"), boxes=boxes_i, labels=labels_i,
                                    scores=scores_i, mask=mask, **extra)
    report = metrics.compute()
    if instance_metrics:
        report.update(instance_metrics.compute())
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
