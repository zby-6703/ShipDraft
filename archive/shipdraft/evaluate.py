"""Inference, same-crop evaluation and batch-one latency for the paper systems."""
from collections.abc import Sequence
from pathlib import Path
import time

import numpy as np
import torch

from .data import Scenes
from .geometry import INPUT_HW, preprocess_image
from .metrics import rows_for, summarize
from .model import WEIGHTS, load_model
from .runtime import write_json

SYSTEMS = ("direct", "v5", "separate", "shared", "qu", "wang")


class ReadingSystem:
    def __init__(self, method, weights=WEIGHTS, device="cpu", checkpoint=None):
        self.method = method
        self.device = torch.device(device)
        weight = Path(weights) / f"{method}_best.pt" if checkpoint is None else Path(checkpoint)
        self.input_hw = INPUT_HW
        if method in ("v5", "direct"):
            self.model, self.epoch = load_model(method, weight, device)
        elif method in ("separate", "shared"):
            from .baselines.rules import load_rules

            self.model, self.epoch = load_rules(method, weight, device)
        elif method in ("qu", "wang"):
            from .baselines.literature import INPUT_HW as LITERATURE_HW, LiteratureModel

            self.input_hw = LITERATURE_HW
            self.model = LiteratureModel(method)
            saved = torch.load(weight, map_location="cpu", weights_only=True)
            self.model.load_state_dict(saved["model"], strict=True)
            self.model.to(device=device, memory_format=torch.channels_last).eval()
            self.epoch = saved["epoch"]
        else:
            raise ValueError(f"Unknown method: {method}")

    @torch.inference_mode()
    def read(self, paths: Sequence[Path]):
        views = [preprocess_image(path, self.input_hw) for path in paths]
        images = torch.stack([image for image, _ in views]).to(self.device)
        geometries = [geometry for _, geometry in views]
        if self.method in ("v5", "direct"):
            values = self.model(images, geometries)["draft_m"].tolist()
            if not np.isfinite(values).all():
                raise FloatingPointError("Nonfinite learned readings")
            return [(value, None, "ok") for value in values]
        if self.method in ("separate", "shared"):
            from .baselines.rules import rule_readings

            return rule_readings(self.method, self.model, images, geometries)

        from .baselines.literature import boxes_for
        from .baselines.observations import mask_boundary, original_boxes
        from .baselines.same_row import read

        levels, mask = self.model(images)
        detections = boxes_for(self.method, levels)
        rows = []
        for (coords, labels, scores), logits, geo in zip(detections, mask.float().cpu().numpy(), geometries, strict=True):
            reading, _ = read(self.method, original_boxes(coords, geo), labels.numpy(), scores.numpy(),
                              mask_boundary(logits, geo))
            rows.append(reading)
        return rows


def evaluate(systems, data, splits, batch_size, output):
    output.mkdir(parents=True, exist_ok=True)
    train_hashes = {s["image_sha256"] for s in Scenes(data, "train").samples}
    validation_hashes = {s["image_sha256"] for s in Scenes(data, "val").samples}
    report = {}
    for split in splits:
        scenes = Scenes(data, split)
        previous = train_hashes if split == "val" else train_hashes | validation_hashes
        records = {}
        for system in systems:
            readings = []
            for offset in range(0, len(scenes), batch_size):
                readings.extend(system.read(scenes.images[offset:offset+batch_size]))
            records[system.method] = rows_for(scenes.samples, readings, previous)
        title = "validation" if split == "val" else "historical_test"
        report[title] = summarize(records)
        write_json(output / f"{title}_predictions.json", records)
    return report


def measure(systems, paths):
    times = {system.method: [] for system in systems}

    def time_one(system, path):
        if system.device.type == "cuda":
            torch.cuda.synchronize(system.device)
        start = time.perf_counter()
        system.read([path])
        return 1000 * (time.perf_counter() - start)

    for path in paths[:24]:
        for system in systems:
            time_one(system, path)
    for order in (systems, systems[::-1]):
        for index, path in enumerate(paths):
            shift = index % len(order)
            for system in order[shift:] + order[:shift]:
                times[system.method].append(time_one(system, path))
    return {key: dict(mean_ms=float(np.mean(values)), p95_ms=float(np.percentile(values, 95)), per_image_ms=values)
            for key, values in times.items()}
