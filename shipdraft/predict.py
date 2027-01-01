"""Predict draft-mark and water instances from one crop or a directory."""
import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import IMAGE_EXTENSIONS
from .geometry import Instances, preprocess_image, restore_boxes, restore_instances
from .reading import Reader
from .runtime import DEFAULT_WEIGHTS, RUNS
from .vision import CLASS_NAMES, INSTANCE_NAMES, WATER_ID, RFDETRSegNano


def collect_images(path: Path) -> list[Path]:
    files = sorted(path.iterdir()) if path.is_dir() else [path]
    return [p for p in files if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]


@dataclass
class Prediction:
    """Character boxes and water mask for the reader, plus scored query instances."""
    boxes: np.ndarray
    names: list[str]
    scores: np.ndarray
    water: np.ndarray
    instances: Instances
    reading: dict


class Predictor:
    def __init__(self, weights=None, device="cpu", score_thresh=0.3):
        if not 0 <= score_thresh <= 1:
            raise ValueError("Expected a score threshold in [0, 1]")
        self.device = torch.device(device)
        model = RFDETRSegNano.from_checkpoint(DEFAULT_WEIGHTS if weights is None else weights)
        self.model = model.to(self.device).eval()
        self.score_thresh = score_thresh

    @torch.inference_mode()
    def __call__(self, path: Path) -> Prediction:
        image, geo = preprocess_image(path, self.model.hw)
        pred = self.model(image[None].to(self.device))
        scores, labels = pred["pred_logits"][0].float().sigmoid().max(-1)
        xy, wh = pred["pred_boxes"][0].float().chunk(2, -1)
        boxes = torch.cat((xy - 0.5 * wh, xy + 0.5 * wh), -1)
        boxes, labels, scores = (t.cpu().numpy() for t in (boxes, labels, scores))
        logits = pred["pred_masks"][0].float().cpu().numpy()
        instances = restore_instances(geo, boxes, labels, scores, logits, self.score_thresh)
        water = instances.water_mask(self.score_thresh)
        # As in evaluation, give the reader weak companion glyphs without exporting
        # low-confidence masks or boxes as detections.
        chars = labels != WATER_ID
        coords, valid = restore_boxes(geo, boxes[chars])
        reader = Reader(CLASS_NAMES, min_confidence=max(.3, self.score_thresh))
        details = reader.add(path.name, None, coords, labels[chars][valid], scores[chars][valid], water)
        reading = dict(reader.rows[0], scales=[asdict(s) for s in details.scales])
        marks = instances.labels != WATER_ID
        return Prediction(instances.boxes[marks], [CLASS_NAMES[i] for i in instances.labels[marks]],
                          instances.scores[marks], water, instances, reading)


def _mask_polygons(mask):
    """Split across holes so that independently filled LabelMe polygons preserve them."""
    binary = mask.astype(np.uint8)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return
    cuts = sorted({int(c[:, 0, 1].min()) + 1 for c, link in zip(contours, hierarchy[0]) if link[3] >= 0})
    if cuts:
        contours = []
        for top, end in zip([0, *cuts], [*cuts, len(mask)]):
            parts, _ = cv2.findContours(binary[top:end], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
                                        offset=(0, top))
            contours.extend(parts)
    for contour in contours:
        points = contour[:, 0].tolist()
        # LabelMe polygons need at least three points.
        yield points + [points[0]] * max(0, 3 - len(points))


def _save_instances(path, instances, image, shapes):
    """Export all boxes and bit-exact masks, including queries with empty masks."""
    np.savez_compressed(path, query_ids=instances.query_ids, labels=instances.labels,
                        class_names=np.asarray(INSTANCE_NAMES), scores=instances.scores,
                        boxes=instances.boxes, masks=instances.masks)
    overlay = image.copy()
    for query, label, score, mask in zip(instances.query_ids, instances.labels, instances.scores,
                                         instances.masks, strict=True):
        name = INSTANCE_NAMES[label]
        color = (255, 70, 10) if label == WATER_ID else (30, 240, 60 + 25 * int(label))
        overlay[mask] = color
        for points in _mask_polygons(mask):
            shapes.append(dict(label=name, points=points, group_id=int(query), score=float(score),
                               description=f"confidence: {score:.4f}", shape_type="polygon",
                               flags={}, mask=None))
    cv2.addWeighted(overlay, .45, image, .55, 0, image)


def save_prediction(path: Path, result: Prediction, output_dir: Path) -> tuple[Path, Path]:
    """Write a LabelMe annotation referencing the original crop and a separate preview."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{path.stem}.json"
    vis_path = output_dir / f"{path.stem}.jpg"
    if output_dir.resolve() == path.parent.resolve():
        raise ValueError("Use a separate output directory to preserve the input image")
    image = cv2.imread(str(path))
    if image is None or image.shape[:2] != result.water.shape:
        raise ValueError(f"Image and mask dimensions must match for {path}")

    shapes = []
    instances = result.instances
    instance_path = json_path.with_suffix(".npz")
    _save_instances(instance_path, instances, image, shapes)
    marks = instances.labels != WATER_ID
    groups = instances.query_ids[marks].tolist()
    reading = result.reading
    color = (0, 255, 0)
    for box, name, score, group in zip(result.boxes, result.names, result.scores, groups, strict=True):
        shapes.append(dict(label=name, points=box.reshape(2, 2).tolist(), group_id=group,
                           score=float(score), description=f"confidence: {score:.4f}",
                           shape_type="rectangle", flags={}, mask=None))
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, name, (x1, max(15, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, color, 1, cv2.LINE_AA)

    if not cv2.imwrite(str(vis_path), image):
        raise OSError(f"Cannot save visualization to {vis_path}")
    annotation = dict(version="5.5.0", flags={}, shapes=shapes, imagePath=os.path.relpath(path, output_dir),
                      imageData=None, imageHeight=image.shape[0], imageWidth=image.shape[1],
                      instancesPath=instance_path.name, predicted_depth_m=reading["draft_m"],
                      reading_status=reading["status"], predicted_scales=reading["scales"])
    json_path.write_text(json.dumps(annotation, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    return json_path, vis_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Override the default checkpoints/draft_perception_seg.pt")
    parser.add_argument("--input", type=Path, required=True, help="Waterline crop or directory of crops")
    parser.add_argument("--output-dir", type=Path, default=RUNS / time.strftime("predict_%Y%m%d_%H%M%S"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--score-thresh", type=float, default=0.3)
    args = parser.parse_args()
    images = collect_images(args.input)
    if not images:
        parser.error(f"No images found at {args.input}")
    if len({p.stem for p in images}) != len(images):
        parser.error("Input images must have distinct stems to avoid overwriting predictions")
    if images[0].parent.resolve() == args.output_dir.resolve():
        parser.error("Use a separate output directory to preserve the input images")
    predictor = Predictor(args.weights, args.device, args.score_thresh)
    for path in images:
        save_prediction(path, predictor(path), args.output_dir)
    print(f"Saved {len(images)} predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
