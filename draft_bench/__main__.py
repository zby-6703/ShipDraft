"""Train RF-DETR-Seg Nano on public draft crops or reproduce the earlier baselines."""
import argparse
import gc
import math
import time
from importlib.metadata import version
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from archive.comparison.data import order_for
from archive.shipdraft.runtime import configure, read_json, save_checkpoint, sha256, write_json
from draft_perception import INSTANCE_DEPTH, INSTANCE_HW, INSTANCE_NAMES, INSTANCE_QUERIES, RFDETRSegNano, RFMultiTask

from .data import HW, PUBLIC, Crops, scan, training_batch
from .evaluate import benchmark, eval_batch, evaluate
from .losses import detection_loss, instance_loss, water_loss
from .rt import RTMultiTask

RF_COCO = "rf-detr-nano.pth"
MODELS = {
    "rf_seg": (RFDETRSegNano, "rf-detr-seg-nano.pt"),
    "rf_shared": (RFMultiTask, RF_COCO),
    "rf": (RFMultiTask, RF_COCO),
    "rt": (RTMultiTask, "rtv4_hgnetv2_s_coco.pth"),
}


def build(args, name, *, pretrained=True):
    configure(args.seed, threads=3)
    model, file = MODELS[name]
    weights = args.weights / file if pretrained or name == "rt" else None
    if name == "rf_seg":
        return model(weights=weights, depth=args.seg_depth, hw=args.seg_hw).cuda()
    options = {} if name == "rt" else {"shared_decoder": name == "rf_shared"}
    return model(len(PUBLIC), weights, hw=HW, **options).cuda()


def loader(args, manifest, group, name):
    data = Crops(args.public, args.hybrid, manifest, group, instances=name == "rf_seg", instance_hw=args.seg_hw)
    train = group == "train"
    # Prefetching batches of full-resolution instance masks can exhaust the
    # pinned host memory available on WSL. Keep those batches in pageable RAM.
    return DataLoader(data, batch_size=args.batch, sampler=[] if train else None,
                      collate_fn=training_batch if train else eval_batch,
                      num_workers=args.workers, persistent_workers=args.workers > 0,
                      pin_memory=not (train and data.instances), generator=torch.Generator().manual_seed(args.seed))


def train(args, name, manifest):
    folder = args.output / name
    folder.mkdir(exist_ok=True)
    if (folder / "complete.json").exists():
        return
    net = build(args, name)
    train_data = loader(args, manifest, "train", name)
    val_data = loader(args, manifest, "val", name)
    classes = INSTANCE_NAMES if name == "rf_seg" else PUBLIC
    mask_key = "instance_mask" if name == "rf_seg" else "water"
    # The P4 projector uses the head learning rate, as in the original Nano run.
    backbone = set((net.backbone if name == "rt" else net.backbone.encoder).parameters())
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
    print(f"{name}: {sum(p.numel() for p in net.parameters()):,} parameters, {steps} steps/epoch", flush=True)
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
            if name == "rf_seg":
                det, mask = instance_loss(pred, boxes, labels, masks, counts)
            else:
                det = detection_loss(pred, boxes, labels, counts)
                mask = water_loss(pred["mask_logits"], masks)
            (det + mask).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            totals += torch.stack((det.detach(), mask.detach())) * len(images)
        det, mask = (totals / len(train_data.dataset)).tolist()
        entry = dict(epoch=epoch, detection=det, lr=lr, train_seconds=time.monotonic()-start)
        entry[mask_key] = mask
        if epoch == 1 or epoch % 2 == 0 or epoch == args.epochs:
            val = evaluate(net, val_data)
            score = .5 * (val["ap"] + val["water_iou"])
            entry.update(val=val, score=score)
            if score > best:
                best = score
                save_checkpoint(folder / "best.pt", dict(model=net.state_dict(), epoch=epoch, score=score,
                                                        hw=net.hw, classes=classes))
        history.append(entry)
        write_json(folder / "history.json", history)
        save_checkpoint(folder / "last.pt", dict(model=net.state_dict(), optimizer=optimizer.state_dict(),
                        hw=net.hw, classes=classes, history=history, best=best,
                        cpu=torch.random.get_rng_state(), cuda=torch.cuda.get_rng_state()))
        msg = f"{name} {epoch}/{args.epochs} det={det:.4f} {mask_key}={mask:.4f} train={entry['train_seconds']:.1f}s"
        if "val" in entry:
            msg += f" val AP={val['ap']:.4f} AP50={val['ap50']:.4f} IoU={val['water_iou']:.4f} best={best:.4f}"
        print(msg, flush=True)
    selected = max((r for r in history if "score" in r), key=lambda r: r["score"])
    write_json(folder / "complete.json", selected)


def test(args, name, manifest):
    folder = args.output / name
    net = build(args, name, pretrained=False)
    state = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    net.load_state_dict(state["model"])
    selected = read_json(folder / "complete.json")
    if selected["epoch"] != state["epoch"] or selected["score"] != state["score"]:
        raise ValueError("Checkpoint does not match the validation selection")
    val = Crops(args.public, args.hybrid, manifest, "val", instances=name == "rf_seg", instance_hw=args.seg_hw)
    stats = benchmark(net, val[0][0])
    report = dict(epoch=state["epoch"], validation=selected["val"], speed=stats)
    print(name, stats, flush=True)
    for group in ("test", "field"):
        result = evaluate(net, loader(args, manifest, group, name), folder / group)
        print(name, group, result["ap"], result["water_iou"], result["reading"], flush=True)
        report[group] = result
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--hybrid", type=Path, help="Include the public and filtered field tests")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["rf_seg"],
                        help="rf_seg uses 60 interchangeable instance queries. Other names reproduce baselines.")
    parser.add_argument("--seg-depth", type=int, choices=(2, 4),
                        help="rf_seg decoder layers and mask blocks (default 2, or the saved depth on resume)")
    parser.add_argument("--seg-height", type=int, choices=(384, 512),
                        help="rf_seg input height, width is half the height (default 512, or saved size on resume)")
    parser.add_argument("--weights", type=Path, default=Path("checkpoints/pretrained"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=.0002)
    parser.add_argument("--seed", type=int, default=3408)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or args.workers < 0 or not 0 < args.lr < 1:
        parser.error("Check epochs, batch, workers, and lr")
    if (args.seg_depth is not None or args.seg_height is not None) and "rf_seg" not in args.models:
        parser.error("--seg-depth and --seg-height require rf_seg")
    args.output.mkdir(parents=True, exist_ok=True)
    previous = None
    if any(args.output.iterdir()):
        if not args.resume:
            parser.error("Use a new output directory or --resume")
        previous = read_json(args.output / "plan.json")
        if "rf_seg" in previous:
            # Runs before depth was configurable always used four layers.
            previous["rf_seg"].setdefault("depth", 4)
    saved = (previous or {}).get("rf_seg", {})
    args.seg_depth = args.seg_depth or saved.get("depth", INSTANCE_DEPTH)
    args.seg_hw = tuple(saved.get("hw", INSTANCE_HW))
    if args.seg_height is not None:
        args.seg_hw = (args.seg_height, args.seg_height // 2)
    configure(args.seed)
    manifest = scan(args.public, args.hybrid)
    print("Images", {k: len(rows) for k, rows in manifest["splits"].items()},
          "excluded", len(manifest["excluded"]), "public duplicates retained", len(manifest["duplicates"]))
    files = dict.fromkeys(MODELS[k][1] for k in args.models)
    plan = dict(models=args.models, epochs=args.epochs, batch=args.batch, lr=args.lr, seed=args.seed,
                hw=list(HW), classes=list(PUBLIC), gpu=torch.cuda.get_device_name(),
                versions={k: version(k) for k in ("torch", "torchvision", "pycocotools")},
                weights={file: sha256(args.weights / file) for file in files})
    if "rf_seg" in args.models:
        plan["rf_seg"] = dict(hw=list(args.seg_hw), classes=list(INSTANCE_NAMES),
                              depth=args.seg_depth, queries=INSTANCE_QUERIES, character_masks="filled_boxes")
        if len(args.models) == 1:
            plan.update(hw=list(args.seg_hw), classes=list(INSTANCE_NAMES))
    if previous is not None:
        previous["versions"].pop("rfdetr", None)  # Metadata recorded by the original comparison.
        if "models" not in previous:
            # Before rf_shared, each initialization file uniquely identified one model.
            legacy = {MODELS[k][1]: k for k in ("rt", "rf")}
            previous["models"] = [legacy.get(file) for file in previous["weights"]]
        if previous != plan or read_json(args.output / "manifest.json") != manifest:
            parser.error("Data or run settings changed. Use a new output directory.")
    else:
        write_json(args.output / "plan.json", plan)
        write_json(args.output / "manifest.json", manifest)
    for name in args.models:
        train(args, name, manifest)
        gc.collect()
        torch.cuda.empty_cache()
    if args.hybrid:
        # All selections are frozen before any model sees a test image.
        report = {name: test(args, name, manifest) for name in args.models}
        write_json(args.output / "summary.json", report)


if __name__ == "__main__":
    main()
