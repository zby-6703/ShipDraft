"""Fine-tune the ShipDraft vision model on MLT-VDR only."""
import argparse
import gc
import math
import time
from importlib.metadata import version
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import Crops, order_for, scan, training_batch
from .evaluate import eval_batch, evaluate, test_checkpoint
from .losses import instance_loss
from .runtime import COCO, DATA, RUNS, configure, read_json, save_checkpoint, sha256, write_json
from .vision import IMAGE_HW, INSTANCE_DEPTH, INSTANCE_NAMES, INSTANCE_QUERIES, RFDETRSegNano


def loader(args, manifest, group):
    data = Crops(args.data, manifest, group)
    train = group == "train"
    # Keep the full-resolution instance masks in pageable host memory on WSL.
    return DataLoader(data, batch_size=args.batch, sampler=[] if train else None,
                      collate_fn=training_batch if train else eval_batch,
                      num_workers=args.workers, persistent_workers=args.workers > 0,
                      pin_memory=not train, generator=torch.Generator().manual_seed(args.seed))


def train(args, manifest):
    folder = args.output
    if (folder / "complete.json").exists():
        return
    net = RFDETRSegNano(args.weights).cuda()
    train_data = loader(args, manifest, "train")
    val_data = loader(args, manifest, "val")
    backbone = set(net.backbone.encoder.parameters())
    groups = [dict(params=[p for p in net.parameters() if (p in backbone) == is_backbone])
              for is_backbone in (True, False)]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=1e-4, fused=True)
    history = []
    best = -1.
    if (folder / "last.pt").exists():
        state = torch.load(folder / "last.pt", weights_only=True, map_location="cpu")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best = state["history"], state["best"]
        torch.random.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        del state
    steps = math.ceil(len(train_data.dataset) / args.batch)
    print(f"ShipDraft: {sum(p.numel() for p in net.parameters()):,} parameters, {steps} steps/epoch", flush=True)
    for epoch in range(len(history) + 1, args.epochs + 1):
        net.train()
        start = time.monotonic()
        train_data.sampler[:] = order_for(len(train_data.dataset), args.seed, epoch)
        totals = torch.zeros(2, device="cuda")
        for i, (images, boxes, labels, masks, counts) in enumerate(train_data):
            step = (epoch - 1) * steps + i
            progress = max(0, step - steps) / max(1, (args.epochs-1) * steps - 1)
            lr = args.lr * min((step + 1)/steps, 1.) * (.55 + .45 * math.cos(math.pi * progress))
            optimizer.param_groups[0]["lr"] = lr * .1
            optimizer.param_groups[1]["lr"] = lr
            images, boxes, labels, masks = (x.cuda(non_blocking=True) for x in (images, boxes, labels, masks))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(images)
            det, mask = instance_loss(pred, boxes, labels, masks, counts)
            (det + mask).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            totals += torch.stack((det.detach(), mask.detach())) * len(images)
        det, mask = (totals / len(train_data.dataset)).tolist()
        entry = dict(epoch=epoch, detection=det, lr=lr, train_seconds=time.monotonic()-start)
        entry["instance_mask"] = mask
        if epoch == 1 or epoch % 2 == 0 or epoch == args.epochs:
            val = evaluate(net, val_data)
            score = .5 * (val["ap"] + val["water_iou"])
            entry.update(val=val, score=score)
            if score > best:
                best = score
                save_checkpoint(folder / "best.pt", dict(model=net.state_dict(), epoch=epoch, score=score,
                                                        hw=net.hw, classes=INSTANCE_NAMES))
        history.append(entry)
        write_json(folder / "history.json", history)
        save_checkpoint(folder / "last.pt", dict(model=net.state_dict(), optimizer=optimizer.state_dict(),
                        hw=net.hw, classes=INSTANCE_NAMES, history=history, best=best,
                        cpu=torch.random.get_rng_state(), cuda=torch.cuda.get_rng_state()))
        msg = f"ShipDraft {epoch}/{args.epochs} det={det:.4f} instance_mask={mask:.4f} train={entry['train_seconds']:.1f}s"
        if "val" in entry:
            msg += f" val AP={val['ap']:.4f} AP50={val['ap50']:.4f} IoU={val['water_iou']:.4f} best={best:.4f}"
        print(msg, flush=True)
    selected = max((r for r in history if "score" in r), key=lambda r: r["score"])
    write_json(folder / "complete.json", selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--weights", type=Path, default=COCO, help="RF-DETR-Seg Nano COCO initializer")
    parser.add_argument("--output", type=Path, help="Run directory (default: runs/train_<timestamp>)")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=.0002)
    parser.add_argument("--seed", type=int, default=3408)
    parser.add_argument("--resume", action="store_true", help="Resume the run specified by --output")
    parser.add_argument("--evaluate", action="store_true", help="Test the selected checkpoint after training")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or args.workers < 0 or not 0 < args.lr < 1:
        parser.error("Check epochs, batch, workers, and lr")
    if args.resume:
        if args.output is None or not all((args.output / name).is_file() for name in ("plan.json", "manifest.json")):
            parser.error("--resume requires --output pointing to an existing training run")
        if (args.output / "history.json").exists() and not (args.output / "last.pt").is_file():
            parser.error("Cannot resume training without last.pt")
    else:
        args.output = args.output or RUNS / time.strftime("train_%Y%m%d_%H%M%S")
        if args.output.exists() and any(args.output.iterdir()):
            parser.error("Use a new output directory or --resume")
    configure(args.seed, threads=3)
    manifest = scan(args.data)
    plan = dict(epochs=args.epochs, batch=args.batch, lr=args.lr, seed=args.seed, hw=list(IMAGE_HW),
                classes=list(INSTANCE_NAMES), depth=INSTANCE_DEPTH, queries=INSTANCE_QUERIES,
                character_masks="filled_boxes", gpu=torch.cuda.get_device_name(),
                versions={k: version(k) for k in ("torch", "torchvision", "pycocotools")},
                weights=sha256(args.weights))
    if args.resume:
        if read_json(args.output / "plan.json") != plan or read_json(args.output / "manifest.json") != manifest:
            parser.error("Data or run settings changed. Use a new output directory.")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / "plan.json", plan)
        write_json(args.output / "manifest.json", manifest)
    print("Run", args.output, {k: len(rows) for k, rows in manifest["splits"].items()}, flush=True)
    train(args, manifest)
    if args.evaluate and not (args.output / "evaluation" / "summary.json").exists():
        gc.collect()
        torch.cuda.empty_cache()
        best = torch.load(args.output / "best.pt", weights_only=True, map_location="cpu")
        selected = read_json(args.output / "complete.json")
        if selected["epoch"] != best["epoch"] or selected["score"] != best["score"]:
            raise ValueError("Checkpoint does not match the validation selection")
        test_checkpoint(args.output / "best.pt", args.data, args.output / "evaluation",
                        args.batch, args.workers, resume=args.resume)


if __name__ == "__main__":
    main()
