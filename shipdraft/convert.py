"""One-time migration of the original YOLO annotations and local readings to LabelMe."""
import argparse
import csv
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .vision import CLASS_NAMES

SOURCE_CLASSES = CLASS_NAMES + ("5",)
SPLITS = ("train", "val", "test")


def _depths(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = {r["filename"]: float(r["true_depth"]) if r["true_depth"].strip() else None for r in rows}
    if len(values) != len(rows) or any(d is not None and not math.isfinite(d) for d in values.values()):
        raise ValueError(f"Duplicate or invalid reading in {path}")
    return values


def _lines(root, kind, split, image):
    path = root / kind / split / (image.stem + ".txt")
    return path.read_text(encoding="utf-8-sig").strip().splitlines() if path.exists() else []


def _shape(label, points, kind):
    return dict(label=label, group_id=None, description="", shape_type=kind, flags={}, points=points.tolist())


def convert_image(root, split, image, depth, *, private):
    pixels = cv2.imread(str(image))
    if pixels is None:
        raise ValueError(f"Cannot decode {image}")
    h, w = pixels.shape[:2]
    shapes = []
    for line in _lines(root, "detect_labels", split, image):
        category, x, y, bw, bh = map(float, line.split())
        if not category.is_integer() or not 0 <= category < len(SOURCE_CLASSES):
            raise ValueError(f"Invalid class in {image}")
        label = SOURCE_CLASSES[int(category)]
        if label == "5":
            if private:
                return None
            raise ValueError(f"Unexpected public class in {image}")
        points = np.array([[(x-bw/2)*w, (y-bh/2)*h], [(x+bw/2)*w, (y+bh/2)*h]])
        points = np.clip(points, 0, (w, h))
        if not np.isfinite(points).all() or not (points[1] > points[0]).all():
            raise ValueError(f"Invalid box in {image}")
        shapes.append(_shape(label, points, "rectangle"))
    segments = _lines(root, "segment_labels", split, image)
    if segments:
        category, *coords = map(float, segments[0].split())
        poly = np.asarray(coords).reshape(-1, 2)
        if len(segments) != 1 or category != 0 or len(poly) < 3 or not np.isfinite(poly).all():
            raise ValueError(f"Invalid water polygon in {image}")
        shapes.append(_shape("water", poly.clip(0, 1) * (w, h), "polygon"))
    annotation = dict(version="5.5.0", flags={}, shapes=shapes, imagePath=image.name, imageData=None,
                      imageHeight=h, imageWidth=w)
    annotation["draft depth"] = depth
    if private:
        # Preserve the original evaluation order after merging all PLC images into one test split.
        annotation["source_split"] = split
    return annotation


def convert(public, hybrid, destination):
    """Stage complete splits, leaving original data and edited LabelMe files untouched."""
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("MLT-VDR", "PLC"):
        folder = destination / name
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"Refusing to replace existing annotations under {folder}")
    counts = {}
    excluded = 0
    with TemporaryDirectory(dir=destination) as tmp:
        stage = Path(tmp)
        for split in SPLITS:
            depths = _depths(hybrid / f"{split}_draft_values.csv")
            for private, root in ((False, public), (True, hybrid)):
                group = "PLC/test" if private else f"MLT-VDR/{split}"
                target = stage / group
                target.mkdir(parents=True, exist_ok=True)
                for image in sorted((root / "images" / split).iterdir()):
                    if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                        continue
                    if private and "pl_" not in image.name.lower():
                        continue
                    if not private:
                        ref = hybrid / "images" / split / image.name
                        if "pl_" in image.name.lower() or image.read_bytes() != ref.read_bytes():
                            raise ValueError(f"Cannot match public reading to {image}")
                    if image.name not in depths:
                        raise ValueError(f"No reading row for {image}")
                    doc = convert_image(root, split, image, depths[image.name], private=private)
                    if doc is None:
                        excluded += 1
                        continue
                    path = target / (image.stem + ".json")
                    with path.open("x", encoding="utf-8") as output:
                        json.dump(doc, output, ensure_ascii=False, indent=2, allow_nan=False)
                        output.write("\n")
                    shutil.copy2(image, target / image.name)
                    count = counts.setdefault(group, {"images": 0, "missing_depth": 0})
                    count["images"] += 1
                    count["missing_depth"] += doc["draft depth"] is None
        if len(counts) != 4:
            raise ValueError("Incomplete source data")
        for name in ("MLT-VDR", "PLC"):
            (stage / name).rename(destination / name)
    return dict(splits=counts, excluded_plc=excluded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path.home() / "data"
    parser.add_argument("--public", type=Path, default=base / "public_reading_multitask_original")
    parser.add_argument("--hybrid", type=Path, default=base / "hybrid_reading")
    parser.add_argument("--destination", type=Path, default=base / "shipdraft")
    args = parser.parse_args()
    print(json.dumps(convert(args.public, args.hybrid, args.destination), indent=2))


if __name__ == "__main__":
    main()
