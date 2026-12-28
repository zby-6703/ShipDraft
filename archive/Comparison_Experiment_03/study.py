"""Staged SDRNet training, checkpoint loading and regional water/mark evaluation.

Use fit and evaluate via python archive/Comparison_Experiment_03/train.py --help.
"""

import numpy as np
import torch
from torch.nn import functional as F

from ..common import accuracy, metrics, read_json, utils, write_json
from .model import SDRNet, SDRScenes, geometry_batch, keypoint_loss, ocr_box, roi_window, segmentation_loss

configure, save, sha = utils.configure, utils.save, utils.file_sha256
point_counts = metrics.point_counts


def stages(epochs):
    if epochs < 3:
        raise ValueError("SDRNet requires at least one epoch in each of its three stages")
    keypoints = max(1, epochs * 55 // 100)
    vision = max(1, epochs * 25 // 100)
    return ("keypoints",) * keypoints + ("mask_and_ocr",) * vision + ("residual",) * (epochs - keypoints - vision)


def visual_step(model, images, targets):
    regions = [target["geometry"]["region"] for target in targets]
    windows = images.new_tensor([roi_window(t["marks"][:, :2], r)
                                 for t, r in zip(targets, regions, strict=True)])
    with torch.no_grad():
        features = model.shared(images)
    truth = torch.stack([t["water_mask"] for t in targets]).to(images)
    mask, crops, coarse = model.segment(model.mask_features(features), windows, truth=truth)
    loss = segmentation_loss(mask, crops) + segmentation_loss(coarse, crops)
    boxes, labels, owners = [], [], []
    for i, (target, region) in enumerate(zip(targets, regions, strict=True)):
        for x, y, label, integer, height in target["marks"]:
            if label == 0 and 0 <= integer <= 20:
                boxes.append(ocr_box(x, y, height, region))
                labels.append(int(integer))
                owners.append(i)
    if boxes:
        logits = model.recognize(images, images.new_tensor(boxes), torch.tensor(owners, device=images.device))
        loss = loss + F.cross_entropy(logits, torch.tensor(labels, device=images.device))
    return loss


def group(model, phase):
    shared = (model.stem, model.transition1, model.stage2, model.transition2, model.stage3)
    tasks = {
        "keypoints": (*shared, model.fuse, model.heat_low, model.heat_high, model.heat_refine),
        "mask_and_ocr": (model.transition3, model.stage4, model.mask_fuse, model.mask_coarse,
                         model.mask_points, model.text_encoder, model.text_attention, model.text_classifier),
        "residual": (model.residual,),
    }
    model.eval().requires_grad_(False)
    for part in tasks[phase]:
        part.train().requires_grad_(True)
    if phase == "mask_and_ocr":
        model.text_position.requires_grad_(True)


@torch.inference_mode()
def evaluate(model, scenes, device, batch):
    model.eval()
    predictions, counts, dice, iou = {}, np.zeros(3, dtype=int), [], []
    for start in range(0, len(scenes), batch):
        images, targets = scenes.batch(range(start, min(start + batch, len(scenes))), device)
        rows, marks, masks, windows = model.read(images, [t["geometry"]["region"] for t in targets])
        for row, points, wet, window, target in zip(rows, marks, masks, windows, targets, strict=True):
            predictions[target["name"]] = (row["draft_m"], row["status"])
            known = target["marks"]
            scale = np.asarray(images.shape[-2:][::-1])
            counts += point_counts(points[:, :2] * scale, points[:, 3] / .4, points[:, 2],
                                   known[:, :2] * scale, known[:, 2], .25 * known[:, 4] * scale[1])
            truth = target["water_mask"].numpy()
            h, w = truth.shape
            y, x = np.meshgrid((np.arange(h) + .5) / h, (np.arange(w) + .5) / w, indexing="ij")
            left, top, right, bottom = window
            inside = (x >= left) & (x < right) & (y >= top) & (y < bottom)
            col = np.floor((x[inside] - left) / (right - left) * wet.shape[1]).astype(int)
            line = np.floor((y[inside] - top) / (bottom - top) * wet.shape[0]).astype(int)
            mask = np.zeros(truth.shape, dtype=bool)
            mask[inside] = wet[line.clip(0, wet.shape[0] - 1), col.clip(0, wet.shape[1] - 1)] >= .5
            valid, expected = truth >= 0, truth == 1
            if valid.any():
                mask &= valid
                match, total = (mask & expected).sum(), mask.sum() + expected.sum()
                dice.append(2 * match / max(1, total))
                iou.append(match / max(1, total - match))
    tp, predicted, actual = counts
    visual = dict(mark_point_f1=2 * tp / max(1, predicted + actual))
    if dice:
        visual.update(dice=float(np.mean(dice)), water_mask_iou=float(np.mean(iou)))
    return accuracy(scenes, predictions, visual)


def fit(data, directory, device, batch, epochs, seed, vision_init, ocr_init):
    configure(seed)
    train, val = (SDRScenes(data, split) for split in ("train", "val"))
    schedule = stages(epochs)
    config = dict(architecture="SDRNet", seed=seed, batch=batch, epochs=epochs, device=device,
                  schedule=list(schedule), split_hashes={s.split: s.fingerprint() for s in (train, val)},
                  initialization={str(p): sha(p) for p in (vision_init, ocr_init)})
    directory.mkdir(parents=True, exist_ok=True)
    last, best_file = directory / "last.pt", directory / "best.pt"
    history, best = [], (float("inf"), 0)
    model = SDRNet(vision_init, ocr_init).to(device)
    state = None
    if last.is_file():
        state = torch.load(last, map_location=device, weights_only=True)
        if state["config"] != config:
            raise ValueError("SDRNet resume requires the original settings")
        model.load_state_dict(state["model"])
        history, best = state["history"], tuple(state["best"])
        if best[1] == len(history):
            save(best_file, dict(epoch=best[1], model=model.state_dict()))
    write_json(directory / "config.json", config)
    for epoch, phase in enumerate(schedule[len(history):], start=len(history) + 1):
        previous = schedule[epoch - 2] if epoch > 1 else None
        group(model, phase)
        if epoch == len(history) + 1 and state is not None:
            optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.001)
            if previous == phase:
                optimizer.load_state_dict(state["optimizer"])
            state = None
        elif previous != phase:
            optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.001)
        rng = np.random.default_rng(seed * 10000 + epoch)
        order, views = rng.permutation(len(train)), rng.integers(0, 3, len(train))
        average, steps = 0., 0
        for start in range(0, len(train), batch):
            selected = slice(start, start + batch)
            images, targets = train.batch(order[selected], device, views[selected])
            optimizer.zero_grad(set_to_none=True)
            if phase == "keypoints":
                loss = keypoint_loss(model.heatmaps(model.shared(images)), targets)
            elif phase == "mask_and_ocr":
                loss = visual_step(model, images, targets)
            else:
                distances, readings = geometry_batch(targets)
                if not readings:
                    continue
                residual = model.residual(images.new_tensor(distances)).flatten()
                loss = F.smooth_l1_loss(residual, images.new_tensor(readings), beta=.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            average += float(loss.detach())
            steps += 1
        if not steps:
            raise ValueError(f"No supervised SDRNet batches in stage {phase}")
        entry = dict(epoch=epoch, phase=phase, mean_loss=average / steps)
        if phase == "residual":
            validation, _ = evaluate(model, val, device, batch)
            total = (validation["mae_cm"] or 0.) * validation["measured"] + 100. * validation["missing"]
            score = total / max(1, validation["valid"])
            entry.update(validation=validation, selection_score_cm=score)
            best = min(best, (score, epoch))
        history.append(entry)
        save(last, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), config=config, history=history, best=best))
        if epoch == best[1]:
            save(best_file, dict(epoch=epoch, model=model.state_dict()))
        print(f"SDRNet epoch {epoch}/{epochs} {phase}, mean loss {entry['mean_loss']:.5f}", flush=True)
    write_json(directory / "history.json",
               dict(epochs=len(history), best_epoch=best[1], best_val_penalized_mae_cm=best[0], history=history))
    return dict(epochs=len(history), best_epoch=best[1], best_val_penalized_mae_cm=best[0])


def load(checkpoint, device):
    model = SDRNet()
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()
