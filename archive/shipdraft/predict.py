"""Read draft-mark crops and export LabelMe annotations and overlays."""
import argparse
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shipdraft.baselines.observations import original_boxes
from shipdraft.geometry import CHAR_CLASSES, preprocess_image
from shipdraft.model import load_model
from shipdraft.runtime import configure, write_json

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
WATER_COLOR = (230, 150, 45)
CHAR_COLOR = (85, 230, 90)


def labelme_shape(label, kind, points, description=""):
    shape = dict(label=label, points=points.tolist(), group_id=None, description=description,
                 shape_type=kind, flags={})
    if kind == "polygon":
        shape["mask"] = None
    return shape


def labelme_document(image_name, image_hw, shapes, draft_m):
    height, width = image_hw
    return {
        "version": "5.5.0", "flags": {}, "shapes": shapes,
        "imagePath": image_name, "imageData": None, "imageHeight": height, "imageWidth": width,
        "draft depth": draft_m, "Full scale": None, "offset": None, "draft_depth_valid": False,
    }


def water_polygons(logits, geometry, threshold):
    left, top = geometry["offset_xy"]
    resized_h, resized_w = geometry["resized_hw"]
    height, width = geometry["original_hw"]
    valid = logits[top:top+resized_h, left:left+resized_w]
    restored = cv2.resize(valid, (width, height), interpolation=cv2.INTER_LINEAR)
    mask = (restored >= threshold).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) == 0:
            continue
        polygon = cv2.approxPolyDP(contour, .75, True)
        if len(polygon) < 3 or cv2.contourArea(polygon) == 0:
            polygon = contour
        polygons.append(polygon.reshape(-1, 2))
    return polygons


def output_names(path):
    return path.name, f"{path.stem}.json", f"{path.stem}_vis.jpg"


def export(path, directory, geometry, draft_m, boxes, scores, labels, mask_logits, char_threshold, water_logit):
    height, width = geometry["original_hw"]
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    polygons = water_polygons(mask_logits, geometry, water_logit)
    shapes = []
    if polygons:
        water_layer = image.copy()
        cv2.fillPoly(water_layer, polygons, WATER_COLOR)
        image = cv2.addWeighted(image, .68, water_layer, .32, 0)
        cv2.polylines(image, polygons, True, WATER_COLOR, 2, cv2.LINE_AA)

    boxes = original_boxes(boxes, geometry).clip(0, [width, height, width, height])
    for box, score, label in zip(boxes, scores, labels, strict=True):
        x0, y0, x1, y1 = box
        if score < char_threshold or not (x1 > x0 and y1 > y0):
            continue
        name = CHAR_CLASSES[label]
        shapes.append(labelme_shape(name, "rectangle", box.reshape(2, 2), f"score={score:.6f}"))
        left, top, right, bottom = np.rint(box).astype(int)
        cv2.rectangle(image, (left, top), (right, bottom), CHAR_COLOR, 2)
        cv2.putText(image, f"{name} {score:.2f}", (left, max(16, top-4)), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, CHAR_COLOR, 1, cv2.LINE_AA)
    shapes.extend(labelme_shape("water", "polygon", points) for points in polygons)

    summary = f"Draft {draft_m:.3f} m"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(summary, font, .6, 2)
    cv2.rectangle(image, (0, 0), (text_w+12, text_h+baseline+10), (30, 30, 30), cv2.FILLED)
    cv2.putText(image, summary, (6, text_h+5), font, .6, (255, 255, 255), 2, cv2.LINE_AA)

    original, label, visualization = output_names(path)
    copyfile(path, directory / original)
    write_json(directory / label, labelme_document(original, geometry["original_hw"], shapes, draft_m))
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise OSError(f"Cannot encode overlay for {path}")
    encoded.tofile(directory / visualization)


@torch.inference_mode()
def run(model, paths, directory, args):
    threshold = args.water_threshold
    water_logit = np.log(threshold / (1-threshold))
    for start in range(0, len(paths), args.batch_size):
        batch = paths[start:start+args.batch_size]
        images, geometries = zip(*(preprocess_image(path) for path in batch), strict=True)
        readings, details = model(torch.stack(images).to(args.device), geometries, return_training=True)
        drafts = readings["draft_m"].float().cpu().numpy()
        if not np.isfinite(drafts).all():
            raise FloatingPointError(f"Nonfinite draft reading in batch starting at {batch[0]}")
        raw = details["raw"]
        scores, labels = raw["char_logits"].float().sigmoid().max(dim=-1)
        boxes = raw["char_boxes"].float().cpu().numpy()
        scores, labels = scores.cpu().numpy(), labels.cpu().numpy()
        water = raw["mask_logits"].float().cpu().numpy()
        for i, path in enumerate(batch):
            export(path, directory, geometries[i], float(drafts[i]), boxes[i], scores[i], labels[i], water[i],
                   args.char_threshold, water_logit)
        done = start + len(batch)
        if done % (4 * args.batch_size) == 0 or done == len(paths):
            print(f"{done}/{len(paths)} crops", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="crop file or directory of crops")
    parser.add_argument("--output", type=Path, required=True, help="output directory for vis-label/")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--char-threshold", type=float, default=.5)
    parser.add_argument("--water-threshold", type=float, default=.5)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not (0 <= args.char_threshold <= 1 and 0 < args.water_threshold < 1):
        parser.error("thresholds must be probabilities, and --water-threshold must be strictly between 0 and 1")
    if args.image.is_dir():
        paths = sorted(path for path in args.image.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    else:
        paths = [args.image] if args.image.is_file() else []
    if not paths:
        parser.error(f"no images found at {args.image}")
    directory = args.output / "vis-label"
    if directory.exists():
        parser.error(f"output already exists: {directory}; choose a new --output")
    outputs = [directory / name for path in paths for name in output_names(path)]
    if len(outputs) != len(set(outputs)):
        parser.error("input filenames produce duplicate outputs; rename the conflicting images")

    configure()
    model, epoch = load_model("v5", args.checkpoint, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".shipdraft-", dir=args.output) as staging:
        pending = Path(staging) / "vis-label"
        pending.mkdir()
        run(model, paths, pending, args)
        pending.rename(directory)
    print(f"PointDraft v5 epoch {epoch}: saved {len(paths)} annotations to {directory}")


if __name__ == "__main__":
    main()
