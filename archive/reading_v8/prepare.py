"""Collect aligned character scores from a frozen ShipDraft model, once per split."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_convert

from shipdraft.data import Crops, load_split
from shipdraft.evaluate import eval_batch, instance_observations
from shipdraft.runtime import DATA, DEFAULT_WEIGHTS, configure, sha256, write_json
from shipdraft.vision import CLASS_NAMES, RFDETRSegNano, WATER_ID


@torch.inference_mode()
def prepare(net, root, split, folder, fingerprint):
    folder.mkdir(parents=True, exist_ok=False)
    samples = load_split(root, split)
    data = Crops(root, {"splits": {split: samples}}, split)
    loader = DataLoader(data, batch_size=16, num_workers=4, collate_fn=eval_batch, pin_memory=True)
    for images, geometries, indices in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(images.cuda(non_blocking=True))
        probabilities = pred["pred_logits"].float().sigmoid()
        scores, labels = probabilities.max(-1)
        boxes = box_convert(pred["pred_boxes"].float(), "cxcywh", "xyxy")
        batch = [x.cpu().numpy() for x in (probabilities, boxes, labels, scores, pred["pred_masks"].float())]
        for idx, geo, probs, *item in zip(indices, geometries, *batch, strict=True):
            (marks, classes, conf, water), instances = instance_observations(geo, *item)
            ids = instances.query_ids[instances.labels != WATER_ID]
            chars = probs[ids, :WATER_ID]
            if not np.array_equal(chars.argmax(1), classes) or not np.array_equal(chars.max(1), conf):
                raise ValueError(f"Misaligned character predictions for {samples[idx]['name']}")
            np.savez_compressed(folder / (samples[idx]["name"] + ".npz"), boxes=marks,
                                probabilities=chars, mask=water, query_ids=ids)
    rows = [{k: sample[k] for k in ("name", "truth", "pixels")} for sample in samples]
    write_json(folder / "manifest.json", dict(checkpoint=fingerprint, classes=CLASS_NAMES,
                                            split=split, batch=16, precision="bf16", rows=rows))
    print(f"{split}: {len(rows)} images in {folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--splits", nargs="+", choices=("val", "test", "field"), default=["val"])
    args = parser.parse_args()
    configure(threads=3)
    net = RFDETRSegNano.from_checkpoint(args.weights).cuda().eval()
    fingerprint = sha256(args.weights)
    for split in args.splits:
        prepare(net, args.data, split, args.cache / split, fingerprint)


if __name__ == "__main__":
    main()
