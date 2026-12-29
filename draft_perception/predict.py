"""Predict character boxes and water polygons from one crop or a directory."""
import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from . import CLASS_NAMES, RFMultiTask
from .geometry import preprocess_image, restore


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect_images(path: Path) -> list[Path]:
    files = sorted(path.iterdir()) if path.is_dir() else [path]
    return [p for p in files if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]


@dataclass
class Prediction:
    """Character detections and a binary water mask in original pixel coordinates."""
    boxes: np.ndarray
    names: list[str]
    scores: np.ndarray
    water: np.ndarray


class Predictor:
    def __init__(self, weights, device, score_thresh=0.3):
        if not 0 <= score_thresh <= 1:
            raise ValueError("Expected a score threshold in [0, 1]")
        self.device = torch.device(device)
        self.model = RFMultiTask.from_checkpoint(weights).to(self.device).eval()
        self.score_thresh = score_thresh

    @torch.inference_mode()
    def __call__(self, path: Path) -> Prediction:
        image, geo = preprocess_image(path, self.model.hw)
        pred = self.model(image[None].to(self.device))
        scores, labels = pred["pred_logits"][0].float().sigmoid().max(-1)
        xy, wh = pred["pred_boxes"][0].float().chunk(2, -1)
        boxes = torch.cat((xy - 0.5 * wh, xy + 0.5 * wh), -1)
        mask_logits = pred["mask_logits"][0].float()
        boxes, labels, scores, water = restore(
            geo, boxes.cpu().numpy(), labels.cpu().numpy(), scores.cpu().numpy(), mask_logits.cpu().numpy()
        )
        keep = scores >= self.score_thresh
        return Prediction(boxes[keep], [CLASS_NAMES[i] for i in labels[keep]], scores[keep], water)


def save_prediction(path: Path, result: Prediction, output_dir: Path) -> tuple[Path, Path]:
    """Write a LabelMe annotation referencing the original crop and a separate preview."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{path.stem}.json"
    vis_path = output_dir / f"{path.stem}.jpg"
    if vis_path.resolve() == path.resolve():
        raise ValueError("Use a separate output directory to preserve the input image")
    image = cv2.imread(str(path))
    if image is None or image.shape[:2] != result.water.shape:
        raise ValueError(f"Image and mask dimensions must match for {path}")

    shapes = []
    color = (0, 255, 0)
    for box, name, score in zip(result.boxes, result.names, result.scores, strict=True):
        # The standalone reader uses score, the three-stage demo reads description.
        shapes.append(dict(label=name, points=box.reshape(2, 2).tolist(), group_id=None,
                           score=float(score), description=f"confidence: {score:.4f}",
                           shape_type="rectangle", flags={}, mask=None))
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, name, (x1, max(15, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, color, 1, cv2.LINE_AA)

    water = result.water.astype(np.uint8)
    contours, _ = cv2.findContours(water, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if len(contour) >= 3:
            shapes.append(dict(label="water", points=contour[:, 0].tolist(), group_id=None,
                               description="", shape_type="polygon", flags={}, mask=None))
    overlay = image.copy()
    overlay[water > 0] = (255, 0, 0)
    cv2.addWeighted(overlay, 0.3, image, 0.7, 0, image)
    if not cv2.imwrite(str(vis_path), image):
        raise OSError(f"Cannot save visualization to {vis_path}")
    annotation = dict(version="5.5.0", flags={}, shapes=shapes, imagePath=os.path.relpath(path, output_dir),
                      imageData=None, imageHeight=water.shape[0], imageWidth=water.shape[1])
    json_path.write_text(json.dumps(annotation, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    return json_path, vis_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="Waterline crop or directory of crops")
    parser.add_argument("--output-dir", type=Path, required=True)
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
