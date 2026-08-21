#!/usr/bin/env python3
"""
使用结构约束算法从预测 JSON 批量估计船舶吃水深度，并导出 CSV。

输入 JSON 约定（兼容 Labelme 风格）：
- 数字/字符刻度检测框: shape_type=rectangle, label in {0,1,2,3,4,5,6,8,M}
- 水域区域: label=water, shape_type 支持 polygon/rectangle

输出 CSV 列格式：
- filename,draft depth

示例：
python scripts/estimate_draft_depth_from_predictions.py \
  --input ./output/predictions \
  --output ./output/predictions/predictions_depth.csv

python scripts/estimate_draft_depth_from_predictions.py \
  --input ./demo/sample.json \
  --output ./output/pl_0_0_depth.csv
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from utils.algorithms.structure_constrained_vessel_draft_depth_estimation import (
    StructureConstrainedVesselDraftDepthEstimation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从预测 JSON 批量估计船舶吃水深度")
    parser.add_argument(
        "--input",
        required=True,
        help="输入路径：可以是单个 JSON 文件，也可以是包含多个 JSON 的目录",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="输出 CSV 路径",
    )
    parser.add_argument(
        "--water-label",
        default="water",
        help="水域标签名称，默认 water",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.05,
        help="结构约束算法最小置信度阈值，默认 0.05",
    )
    parser.add_argument(
        "--default-score",
        type=float,
        default=1.0,
        help="当 JSON 无置信度字段时使用的默认检测分数，默认 1.0",
    )
    return parser.parse_args()


def iter_json_files(input_path: Path) -> Iterable[Path]:
    if input_path.is_file() and input_path.suffix.lower() == ".json":
        yield input_path
        return

    if input_path.is_dir():
        for p in sorted(input_path.glob("*.json")):
            yield p
        return

    raise FileNotFoundError(f"输入路径不存在或不是 JSON/目录: {input_path}")


def _safe_hw(data: Dict, shapes: List[Dict]) -> Tuple[int, int]:
    h = int(data.get("imageHeight") or 0)
    w = int(data.get("imageWidth") or 0)
    if h > 0 and w > 0:
        return h, w

    max_x = 0.0
    max_y = 0.0
    for shape in shapes:
        for pt in shape.get("points", []):
            if len(pt) >= 2:
                max_x = max(max_x, float(pt[0]))
                max_y = max(max_y, float(pt[1]))
    return max(1, int(np.ceil(max_y)) + 1), max(1, int(np.ceil(max_x)) + 1)


def _polygon_to_points(points: List[List[float]]) -> Optional[np.ndarray]:
    if not points:
        return None
    arr = np.array(points, dtype=np.float32).reshape(-1, 2)
    if arr.shape[0] < 3:
        return None
    return np.round(arr).astype(np.int32)


def build_water_mask(
    shapes: List[Dict],
    image_h: int,
    image_w: int,
    water_label: str,
    water_class_id: int,
) -> np.ndarray:
    mask = np.zeros((image_h, image_w), dtype=np.uint8)

    for shape in shapes:
        label = str(shape.get("label", "")).strip()
        if label != water_label:
            continue

        shape_type = str(shape.get("shape_type", "polygon")).lower()
        points = shape.get("points", [])

        if shape_type == "polygon":
            poly = _polygon_to_points(points)
            if poly is not None:
                cv2.fillPoly(mask, [poly], color=water_class_id)
        elif shape_type == "rectangle" and len(points) >= 2:
            p1 = points[0]
            p2 = points[1]
            x1 = int(round(min(p1[0], p2[0])))
            y1 = int(round(min(p1[1], p2[1])))
            x2 = int(round(max(p1[0], p2[0])))
            y2 = int(round(max(p1[1], p2[1])))
            cv2.rectangle(mask, (x1, y1), (x2, y2), color=water_class_id, thickness=-1)

    return mask


def build_det_arrays(
    shapes: List[Dict],
    class_name_to_id: Dict[str, int],
    water_label: str,
    default_score: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    boxes: List[List[float]] = []
    labels: List[int] = []
    scores: List[float] = []

    for shape in shapes:
        label = str(shape.get("label", "")).strip()
        if label == water_label:
            continue

        if label not in class_name_to_id:
            continue

        if str(shape.get("shape_type", "")).lower() != "rectangle":
            continue

        points = shape.get("points", [])
        if len(points) < 2:
            continue

        p1 = points[0]
        p2 = points[1]
        x1 = float(min(p1[0], p2[0]))
        y1 = float(min(p1[1], p2[1]))
        x2 = float(max(p1[0], p2[0]))
        y2 = float(max(p1[1], p2[1]))

        boxes.append([x1, y1, x2, y2])
        labels.append(class_name_to_id[label])

        score = shape.get("score", default_score)
        try:
            score = float(score)
        except (TypeError, ValueError):
            score = default_score
        scores.append(score)

    if not boxes:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
        )

    return (
        np.asarray(boxes, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        np.asarray(scores, dtype=np.float32),
    )


def estimate_one_json(
    json_path: Path,
    estimator: StructureConstrainedVesselDraftDepthEstimation,
    water_label: str,
    default_score: float,
) -> Optional[float]:
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    shapes = data.get("shapes", [])
    h, w = _safe_hw(data, shapes)

    class_name_to_id = {name: i for i, name in enumerate(estimator.class_names)}

    det_boxes, det_labels, det_scores = build_det_arrays(
        shapes=shapes,
        class_name_to_id=class_name_to_id,
        water_label=water_label,
        default_score=default_score,
    )

    seg_mask = build_water_mask(
        shapes=shapes,
        image_h=h,
        image_w=w,
        water_label=water_label,
        water_class_id=estimator.water_class_id,
    )

    result = estimator.estimate_with_details(det_boxes, det_labels, det_scores, seg_mask)
    return result.depth


def write_csv(rows: List[Tuple[str, Optional[float]]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "draft depth"])
        for filename, depth in rows:
            writer.writerow([filename, "" if depth is None else f"{depth:.6f}"])


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    if args.output:
        output_path = Path(args.output)
    elif input_path.is_dir():
        output_path = input_path / "draft_depth_results.csv"
    else:
        output_path = input_path.with_name(f"{input_path.stem}_draft_depth.csv")

    estimator = StructureConstrainedVesselDraftDepthEstimation(
        min_confidence=args.min_confidence,
    )

    rows: List[Tuple[str, Optional[float]]] = []
    for json_file in iter_json_files(input_path):
        depth = estimate_one_json(
            json_path=json_file,
            estimator=estimator,
            water_label=args.water_label,
            default_score=args.default_score,
        )
        rows.append((json_file.name, depth))

    write_csv(rows, output_path)

    total = len(rows)
    valid = sum(1 for _, d in rows if d is not None)
    print(f"Done. total={total}, valid={valid}, output={output_path}")


if __name__ == "__main__":
    main()
