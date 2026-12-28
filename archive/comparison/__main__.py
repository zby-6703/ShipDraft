"""Train five networks and compare six readers on a shared hybrid_reading split."""
import argparse
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from archive.shipdraft.metrics import metrics, paired
from archive.shipdraft.runtime import configure, read_json, save_checkpoint, sha256, write_json
from .data import CHAR_CLASSES, INPUT_HW, Crops, collate, order_for, scan
from .models import CONFIG, LITERATURE, MODELS, ROOT, build, class_weights, predict, reference_modules
from .models import structure_reader, train_loss
from .pretrained import fingerprints, initialized_model


def loader(dataset, args, sampler=None):
    return DataLoader(dataset, sampler=sampler, batch_size=args.batch if dataset.training else min(args.batch, 8),
                      collate_fn=collate, num_workers=args.workers, persistent_workers=args.workers > 0)


def summarize(rows):
    stats = metrics(rows)
    errors = np.array([r["error_cm"] for r in rows if r["error_cm"] is not None])
    stats["rmse_cm"] = float(np.sqrt(np.mean(errors**2))) if errors.size else None
    return stats


def evaluate(name, net, batches):
    net.eval()
    reader = structure_reader()
    results = {}
    for images, geometries, indices in batches:
        batch = predict(name, net, images.cuda(), geometries, reader)
        for key, predictions in batch.items():
            for idx, (value, status) in zip(indices, predictions, strict=True):
                sample = batches.dataset.rows[idx]
                truth = sample["truth"]
                if value is not None:
                    value = float(value)
                    if not math.isfinite(value):
                        raise FloatingPointError(f"Invalid {key} prediction on {sample['name']}")
                error = None if truth is None or value is None else abs(value - truth) * 100
                results.setdefault(key, []).append(dict(name=sample["name"], reading_valid=truth is not None,
                                                        truth_m=truth, draft_m=value, error_cm=error, status=status))
    return {k: summarize(rows) for k, rows in results.items()}, results


def schedule(name, epochs):
    if name == "sdrnet":
        from archive.Comparison_Experiment_03.study import stages
        return stages(epochs)
    return ("joint",) * epochs


def learning_rate(phase, index, phases, base):
    step = index - phases.index(phase)
    duration = phases.count(phase)
    if step < 2:
        return base * (step + 1) / 2
    return base * (.03 + .97 * (1 + math.cos(math.pi * (step - 2) / max(duration - 2, 1))) / 2)


def training_epoch(net, name, phase, batches, opt, weights):
    if name == "sdrnet":
        from archive.Comparison_Experiment_03.study import group
        group(net, phase)
    else:
        net.train()
    cumulative, count, steps = 0., 0, 0
    for images, targets, samples in batches:
        opt.zero_grad(set_to_none=True)
        loss = train_loss(name, net, phase, images.cuda(), targets, samples, weights)
        if loss is None:
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        cumulative += float(loss.detach()) * len(images)
        count += len(images)
        steps += 1
    if not steps or not math.isfinite(cumulative):
        raise FloatingPointError(f"Invalid training epoch for {name}/{phase}")
    return cumulative / count, steps


def fit(args, manifest, name, plan):
    path = args.output / name
    path.mkdir(exist_ok=True)
    configure(args.seed, threads=2)
    train = Crops(args.data, manifest, "train", name)
    order = []
    batches = loader(train, args, order)
    val = loader(Crops(args.data, manifest, "val", name), args)
    weights = class_weights(name, train, "cuda")
    phases = schedule(name, args.epochs)
    best, history, previous = None, [], None
    last = path / "last.pt"
    if not last.exists() and plan["initialization"] == "pretrained":
        net, report = initialized_model(name, args.pretrained_dir, plan["pretrained_sha256"])
        write_json(path / "initialization.json", report)
        print(f"{name} pretrained={report['transferred_params']}/{report['total_params']} "
              f"files={list(report['files'])}", flush=True)
    else:
        net = build(name)
    net = net.cuda()
    if last.exists():
        if not args.resume:
            raise FileExistsError(last)
        previous = torch.load(last, map_location="cpu", weights_only=True)
        if previous["plan"] != plan or previous["name"] != name:
            raise ValueError("Incompatible checkpoint")
        net.load_state_dict(previous["model"])
        best, history = previous["best"], previous["history"]
        if best and best[1] == len(history):
            save_checkpoint(path / "best.pt", dict(model=net.state_dict(), epoch=best[1], name=name))
    print(f"{name} parameters={sum(p.numel() for p in net.parameters())} start={len(history)}", flush=True)
    opt = None
    for index in range(len(history), args.epochs):
        start = time.monotonic()
        phase, epoch = phases[index], index + 1
        configure(args.seed * 10000 + epoch, threads=2)
        order[:] = order_for(len(train), args.seed, epoch)
        lr = learning_rate(phase, index, phases, args.lr)
        if opt is None or phase != phases[index-1]:
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4, fused=True)
            if previous is not None and phase == phases[index-1]:
                opt.load_state_dict(previous["optimizer"])
            previous = None
        for group in opt.param_groups:
            group["lr"] = lr
        loss, steps = training_epoch(net, name, phase, batches, opt, weights)
        stats = {}
        if phase in ("joint", "residual"):
            stats, _ = evaluate(name, net, val)
            primary = stats["draftformer_structure" if name == "draftformer" else name]
            score = primary["penalized_mae_cm"] if primary["measured"] else math.inf
            if best is None or score < best[0]:
                best = (score, epoch)
        history.append(dict(epoch=epoch, phase=phase, lr=lr, loss=loss, steps=steps,
                            seconds=time.monotonic()-start, validation=stats))
        snapshot = dict(model=net.state_dict(), epoch=epoch, name=name)
        save_checkpoint(last, dict(**snapshot, optimizer=opt.state_dict(), plan=plan, best=best, history=history))
        if best and best[1] == epoch:
            save_checkpoint(path / "best.pt", snapshot)
        write_json(path / "history.json", history)
        print(f"{name} {epoch}/{args.epochs} {phase} loss={loss:.4f} {history[-1]['seconds']:.1f}s "
              f"val={[(k,v['measured'],v['mae_cm']) for k,v in stats.items()]} best={best}", flush=True)
    return best[1]


def test(args, manifest, name):
    path = args.output / name
    configure(args.seed, threads=2)
    saved = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    net = build(name).cuda()
    net.load_state_dict(saved["model"])
    stats, rows = evaluate(name, net, loader(Crops(args.data, manifest, "test", name), args))
    write_json(path / "test.json", dict(epoch=saved["epoch"], metrics=stats, predictions=rows))
    print(f"{name} test epoch={saved['epoch']} {stats}", flush=True)


def report(path, names):
    records, epochs = {}, {}
    for name in names:
        result = read_json(path / name / "test.json")
        for key, rows in result["predictions"].items():
            epochs[key], records[key] = result["epoch"], rows
    joint = [i for i, group in enumerate(zip(*records.values(), strict=True))
             if all(row["error_cm"] is not None for row in group)]
    summary = dict(best_epochs=epochs, test={k: summarize(v) for k, v in records.items()},
                   common={k: summarize([rows[i] for i in joint]) for k, rows in records.items()})
    if "shipdraft" in records:
        summary["structure_minus_native"] = paired(records["shipdraft_structure"], records["shipdraft"])
    write_json(path / "summary.json", summary)
    for filename, values in (("summary", summary["test"]), ("predictions", records)):
        with (path / f"{filename}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = None
            for key, data in values.items():
                for row in data if isinstance(data, list) else [data]:
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=["method", "epoch", *row])
                        writer.writeheader()
                    writer.writerow(dict(method=key, epoch=epochs[key], **row))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--reference-root", type=Path, help="Local ShipDraft-QueryResearch source checkout")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    p.add_argument("--seed", type=int, default=3408)
    p.add_argument("--epochs", type=int, default=120)
    init = p.add_mutually_exclusive_group()
    init.add_argument("--pretrained-dir", type=Path, default=ROOT / "checkpoints/pretrained",
                      help="Directory of generic COCO and ImageNet weights")
    init.add_argument("--from-scratch", action="store_true", help="Explicitly disable pretrained initialization")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--lr", type=float, default=.0003)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if "sdrnet" in args.models and args.epochs < 3:
        p.error("SDRNet requires at least three epochs")
    if min(args.epochs, args.batch, args.lr) <= 0 or len(set(args.models)) != len(args.models):
        p.error("Positive budget and unique model names required")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        p.error("Use a new output directory or --resume")
    args.output.mkdir(parents=True, exist_ok=True)
    configure(args.seed, threads=2)
    if set(args.models).intersection((*LITERATURE, "sdrnet")):
        if not args.reference_root:
            p.error("--reference-root is required for the three literature models")
        reference_modules(args.reference_root)
    pretrained = {} if args.from_scratch else fingerprints(args.pretrained_dir, args.models)
    manifest = scan(args.data)
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    sources = [CONFIG, CONFIG.parent / "Base-COCO-InstanceSegmentation.yaml",
               *sorted((ROOT / "archive").rglob("*.py")), *sorted((ROOT / "DraftFormer").rglob("*.py")),
               *sorted((ROOT / "utils/algorithms").glob("*.py"))]
    hashes = {str(file.relative_to(ROOT)): sha256(file) for file in sources}
    if args.reference_root:
        for folder in ("archive/_literature", "shipdraft-e2e"):
            for file in sorted((args.reference_root / folder).glob("*.py")):
                hashes[f"reference/{folder}/{file.name}"] = sha256(file)
        hashes["reference/archive/common.py"] = sha256(args.reference_root / "archive/common.py")
    plan = dict(seed=args.seed, epochs=args.epochs, batch=args.batch, lr=args.lr, models=args.models,
                input_hw=list(INPUT_HW), classes=list(CHAR_CLASSES),
                initialization="random" if args.from_scratch else "pretrained", pretrained_sha256=pretrained,
                manifest_sha256=fingerprint, sources=hashes, torch=str(torch.__version__),
                counts={k: len(v) for k, v in manifest["splits"].items()})
    plan_file = args.output / "plan.json"
    if plan_file.exists() and read_json(plan_file) != plan:
        raise ValueError("Data, code or settings changed. Choose a fresh output directory.")
    write_json(plan_file, plan)
    write_json(args.output / "manifest.json", manifest)
    print(plan["counts"], manifest["excluded_counts"], torch.cuda.get_device_name(), flush=True)
    for name in args.models:
        if (args.output / name / "complete.json").exists():
            continue
        epoch = fit(args, manifest, name, plan)
        write_json(args.output / name / "complete.json", dict(best_epoch=epoch, epochs=args.epochs))
        gc.collect()
        torch.cuda.empty_cache()
    for name in args.models:
        if not (args.output / name / "test.json").exists():
            test(args, manifest, name)
            gc.collect()
            torch.cuda.empty_cache()
    report(args.output, args.models)


if __name__ == "__main__":
    main()
