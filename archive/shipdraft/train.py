"""Train v5 or the matched direct reader from the paper's initialization."""
import argparse
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from .data import Scenes
from .losses import TrainingLoss
from .model import WEIGHTS, load_model
from .runtime import ROOT, SEED, configure, save_checkpoint, sha256, write_json


def optimizer_for(model, lr):
    groups = {name: [] for name in ("backbone", "detector", "reader", "calibration", "fusion")}
    for name, parameter in model.named_parameters():
        if name.startswith("visual.backbone."):
            group = "backbone"
        elif name.startswith("visual."):
            group = "detector"
        elif name.startswith("head.gate."):
            group = "fusion"
        elif name.startswith("head."):
            group = "calibration"
        else:
            group = "reader"
        groups[group].append(parameter)
    return torch.optim.AdamW([
        dict(params=params, name=name, lr=lr * (.1 if name == "backbone" else 1.))
        for name, params in groups.items()
    ], weight_decay=1e-4)


def schedule_for(optimizer, epochs):
    warmup = 2

    def multiplier(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = min((epoch - warmup) / max(epochs - warmup, 1), 1.)
        return .03 + .97 * (1 + math.cos(math.pi * progress)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def rng_state(device):
    numpy = np.random.get_state()
    return dict(torch=torch.get_rng_state(), numpy=(numpy[0], numpy[1].tolist(), *numpy[2:]),
                python=random.getstate(), cuda=torch.cuda.get_rng_state_all() if device.type == "cuda" else [])


def restore_rng(state, device):
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    kind, values, *rest = state["numpy"]
    np.random.set_state((kind, np.asarray(values, dtype=np.uint32), *rest))
    if state["cuda"] and device.type == "cuda":
        for index, value in enumerate(state["cuda"][:torch.cuda.device_count()]):
            torch.cuda.set_rng_state(value, index)


@torch.inference_mode()
def validate(model, scenes, size, batch_size, device):
    model.eval()
    batches = {}
    for offset in range(0, size, batch_size):
        images, targets, _ = scenes.batch(range(offset, min(offset+batch_size, size)), device)
        result = model(images, [t["geometry"] for t in targets])
        for key, value in result.items():
            if key in ("draft_m", "neural_m", "physical_m"):
                batches.setdefault(key, []).append(value.cpu())
    truth = torch.tensor([s["truth"] for s in scenes.samples[:size]]).numpy()
    valid = np.array([s["reading_valid"] for s in scenes.samples[:size]], dtype=bool)
    counts = np.array([len(s["target"]["classes"]) for s in scenes.samples[:size]])

    def metric(values):
        values = torch.cat(values).numpy()
        if not np.isfinite(values).all() or not valid.any():
            raise ValueError("Validation requires finite predictions and at least one valid label")
        error = np.abs(values[valid] - truth[valid])
        result = dict(images=size, valid=int(valid.sum()), mae_cm=float(error.mean() * 100),
                      median_cm=float(np.median(error) * 100), p95_cm=float(np.quantile(error, .95) * 100),
                      within4cm=float((error <= .04).mean()), over20cm=float((error > .2).mean()),
                      max_cm=float(error.max() * 100))
        for name, subset in (("singleton", counts == 1), ("multiple", counts > 1)):
            eligible = subset & valid
            result[f"{name}_mae_cm"] = float(np.abs(values[eligible] - truth[eligible]).mean() * 100) if eligible.any() else None
        return result

    summary = metric(batches["draft_m"])
    for field, name in (("neural_m", "neural_only"), ("physical_m", "physical_only")):
        if field in batches:
            summary[name] = metric(batches[field])
    return summary


def train(args):
    device = torch.device(args.device)
    configure()
    training, validation = Scenes(args.data, "train"), Scenes(args.data, "val")
    training.verify_images()
    validation.verify_images()
    n_train = min(len(training), args.train_limit or len(training))
    n_val = min(len(validation), args.val_limit or len(validation))
    initial = args.initial or WEIGHTS / f"{args.variant}_initial.pt"
    output = args.output
    state_path = output / "last.pt"
    plan = dict(variant=args.variant, seed=SEED, device=str(device), epochs=args.epochs, patience=args.patience,
                batch_size=args.batch_size, lr=args.lr, warmup=2, gradient_clip=1.0, train_images=n_train, val_images=n_val,
                initialization_sha256=sha256(initial), annotations={split: sha256(args.data / f"{split}.pt")
                                                                    for split in ("train", "val")},
                sources={p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))})
    if args.resume:
        previous = torch.load(state_path, map_location="cpu", weights_only=True)
        if previous["plan"] != plan:
            raise ValueError("Resume requires the same source, data, initialization and training settings")
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Run directory is not empty: {output}. Use --resume for an existing run.")
        previous = None
    output.mkdir(parents=True, exist_ok=True)
    if previous is None:
        write_json(output / "plan.json", plan)
    model, _ = load_model(args.variant, state_path if previous is not None else initial, device)
    criterion = TrainingLoss(args.variant)
    optimizer = optimizer_for(model, args.lr)
    scheduler = schedule_for(optimizer, args.epochs)
    if previous is None:
        start, step, best = 0, 0, None
        init_rng = torch.load(initial, map_location="cpu", weights_only=True).get("rng")
        if init_rng is not None:
            restore_rng(init_rng, device)
        history = [dict(epoch=0, val=validate(model, validation, n_val, args.batch_size, device))]
    else:
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        restore_rng(previous["rng"], device)
        start, step, best, history = (previous[key] for key in ("epoch", "steps", "best", "history"))
        del previous


    def deploy(file, epoch):
        save_checkpoint(output / file, dict(variant=args.variant, model=model.state_dict(), epoch=epoch))

    def save(epoch):
        save_checkpoint(state_path, dict(plan=plan, epoch=epoch, steps=step, best=best, history=history,
                                         model=model.state_dict(), optimizer=optimizer.state_dict(),
                                         scheduler=scheduler.state_dict(), rng=rng_state(device)))

    if start == 0:
        save(0)
    if best is not None and best[1] == start:
        deploy("best.pt", start)
    completed = start
    for epoch in range(start+1, args.epochs+1):
        if best is not None and completed - best[1] > args.patience:
            break
        model.train()
        started = time.perf_counter()
        rng = np.random.default_rng(SEED * 10000 + epoch)
        order, views = rng.permutation(n_train), rng.integers(0, 3, n_train)
        totals = {}
        for offset in range(0, n_train, args.batch_size):
            ids = order[offset:offset+args.batch_size]
            images, targets, samples = training.batch(ids, device, views[offset:offset+args.batch_size])
            optimizer.zero_grad(set_to_none=True)
            result, details = model(images, [t["geometry"] for t in targets], return_training=True)
            loss, terms = criterion(model, result, details, targets, samples)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            for name, value in terms.items():
                totals[name] = totals.get(name, 0.) + value.detach() * len(ids)
            step += 1
        scheduler.step()
        val = validate(model, validation, n_val, args.batch_size, device)
        candidate = (val["mae_cm"], epoch)
        best = candidate if best is None else min(best, candidate)
        history.append(dict(epoch=epoch, val=val, steps=step, seconds=time.perf_counter()-started,
                            losses={key: float(value) / n_train for key, value in totals.items()}))
        save(epoch)
        if best[1] == epoch:
            deploy("best.pt", epoch)
        write_json(output / "history.json", history)
        completed = epoch
        print(f"Completed epoch {epoch}/{args.epochs}", flush=True)

    deploy("last_model.pt", completed)
    write_json(output / "history.json", history)
    write_json(output / "complete.json", dict(epochs=completed, steps=step, best_epoch=best[1], best_val_mae_cm=best[0],
                                              reason="max_epochs" if completed == args.epochs else "validation_plateau"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("v5", "direct"), default="v5")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--train-limit", type=int, help="restrict crops for a smoke test")
    parser.add_argument("--val-limit", type=int, help="restrict crops for a smoke test")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.train_limit or 1, args.val_limit or 1) < 1 or args.patience < 0 or args.lr <= 0:
        parser.error("Epochs, batch size, limits and learning rate must be positive, and patience must be nonnegative")
    if args.train_limit == 0 or args.val_limit == 0:
        parser.error("Crop limits must be positive")
    train(args)


if __name__ == "__main__":
    main()
