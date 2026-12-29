"""Train a small auxiliary classifier from public character rectangles only."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from shipdraft.data import FOLDERS, scan
from shipdraft.runtime import DATA, SEED, configure, save_checkpoint, sha256, write_json
from shipdraft.vision import CLASS_NAMES
from .glyph import BACKGROUND, WEIGHTS, inputs, network, patch


def backgrounds(boxes, width):
    """Negative examples one column away from a glyph, away from labeled centers."""
    for x, y, r, b in boxes:
        w = r - x
        for dx in (-w, w):
            cx, cy = x + dx + w/2, (y + b)/2
            if 0 <= cx < width and not any(abs(cx - (l+u)/2) < .7*max(w, u-l)
                                           and abs(cy - (t+v)/2) < .7*max(b-y, v-t)
                                           for l, t, u, v in boxes):
                yield (x+dx, y, r+dx, b)


def dataset(root, group, rows, device):
    images, targets = [], []
    for row in rows:
        gray = cv2.imread(str(root / FOLDERS[group] / row["name"]), cv2.IMREAD_GRAYSCALE)
        for box, label in zip(row["boxes"], row["labels"], strict=True):
            images.append(patch(gray, box))
            targets.append(label)
        for box in backgrounds(row["boxes"], gray.shape[1]):
            images.append(patch(gray, box))
            targets.append(BACKGROUND)
    return torch.as_tensor(np.stack(images), device=device), torch.tensor(targets, device=device)


@torch.inference_mode()
def validate(model, images, labels):
    model.eval()
    predicted = torch.cat([model(inputs(x)).argmax(1) for x in images.split(256)])
    size = BACKGROUND + 1
    matrix = torch.bincount(labels*size + predicted, minlength=size**2).view(size, size).cpu().numpy()
    recall = matrix.diagonal() / matrix.sum(1).clip(min=1)
    return dict(macro_recall=float(recall.mean()), confusion=matrix.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.epochs < 1 or args.weights.exists():
        parser.error("Expected positive epochs and a new checkpoint path")
    configure(seed=args.seed, threads=3)
    args.output.mkdir(parents=True, exist_ok=False)
    args.weights.parent.mkdir(parents=True, exist_ok=True)
    splits = scan(args.data)["splits"]  # No tests or draft depths.
    val = splits["val"]
    seen = {row["pixels"] for row in val}
    train = []
    for row in splits["train"]:
        if row["pixels"] not in seen:
            train.append(row)
            seen.add(row["pixels"])
    device = "cuda"
    images, labels = dataset(args.data, "train", train, device)
    dev = dataset(args.data, "val", val, device)
    counts = labels.bincount(minlength=BACKGROUND + 1)
    plan = dict(seed=args.seed, epochs=args.epochs, classes=CLASS_NAMES, counts=counts.tolist(),
                splits={key: [r["pixels"] for r in rows] for key, rows in [("train", train), ("val", val)]})
    write_json(args.output / "plan.json", plan)
    model = network().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    weights = counts.float().clamp_min(1).rsqrt()[labels]
    best = -1.
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        indices = torch.multinomial(weights, len(labels), replacement=True)
        for i in indices.split(256):
            loss = F.cross_entropy(model(inputs(images[i], augment=True)), labels[i], label_smoothing=.03)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        stats = validate(model, *dev)
        history.append(dict(epoch=epoch, **stats))
        if stats["macro_recall"] > best:
            best = stats["macro_recall"]
            save_checkpoint(args.weights, dict(model=model.state_dict(), classes=CLASS_NAMES, epoch=epoch))
        print(epoch, "validation macro recall", round(stats["macro_recall"], 4), "best", round(best, 4), flush=True)
    write_json(args.output / "training.json", dict(history=history, sha256=sha256(args.weights)))


if __name__ == "__main__":
    main()
