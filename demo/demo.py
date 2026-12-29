#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
RF-DETR-Seg Nano ship draft demo pipeline.
conda run -n draftformer python demo/demo.py --stage1-weights ./checkpoints/faster-rcnn.pth \
	  --input ./demo --stage1-output ./output/demo_result1 \
		--stage2-output output/demo_result2 --stage3-output output/demo_result3 \
		--demo-vis-dir output/demo_visualizations --score-thresh 0.3 --device cuda

Three stages:
1) ROI localization (Faster R-CNN/ShipDETR): detect and crop waterlineArea.
2) RF-DETR-Seg Nano: character and water instance segmentation.
3) Structure-Constrained depth estimation: convert visual predictions to depth values.
Outputs:
- Stage1 ROI crops: output/demo_result1
- Stage2 predictions: output/demo_result2
- Stage3 depth results: output/demo_result3
- Per-sample stage visualization: output/demo_visualizations
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

if __package__ in (None, ""):
	# Support direct execution from a repository checkout.
	sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from draft_perception import CLASS_NAMES
from draft_perception.predict import Prediction, Predictor, collect_images, save_prediction


# Legacy JSON can also contain a printed 5. Both models use the same IDs for the other glyphs.
FINAL_DET_CLASSES = [*CLASS_NAMES, "5"]
WATERLINE_AREA_CLASS = "waterlineArea"
WATER_CLASS_NAME = "water"
DET_CLASS_TO_ID = {name: idx for idx, name in enumerate(FINAL_DET_CLASSES)}


@dataclass
class RoiSample:
	"""Record for one ROI generated from stage 1."""

	roi_name: str
	source_image: str
	roi_image_path: Path
	bbox_xyxy: List[float]
	score: float


def safe_crop(image: np.ndarray, box: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
	h, w = image.shape[:2]
	x1, y1, x2, y2 = box.astype(float)

	x1i = max(0, min(int(np.floor(x1)), w - 1))
	y1i = max(0, min(int(np.floor(y1)), h - 1))
	x2i = max(1, min(int(np.ceil(x2)), w))
	y2i = max(1, min(int(np.ceil(y2)), h))

	if x2i <= x1i:
		x2i = min(w, x1i + 1)
	if y2i <= y1i:
		y2i = min(h, y1i + 1)

	return image[y1i:y2i, x1i:x2i].copy(), (x1i, y1i, x2i, y2i)


def save_stage1_visualization(
	image: np.ndarray,
	selected_boxes: List[Tuple[np.ndarray, float]],
	save_path: Path,
) -> None:
	vis = image.copy()
	for box, score in selected_boxes:
		x1, y1, x2, y2 = box.astype(int)
		cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 80, 0), 2)
		cv2.putText(
			vis,
			f"waterlineArea {score:.2f}",
			(x1, max(15, y1 - 5)),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.55,
			(255, 80, 0),
			1,
			cv2.LINE_AA,
		)
	save_path.parent.mkdir(parents=True, exist_ok=True)
	cv2.imwrite(str(save_path), vis)


def create_stage3_visualization(
	image: np.ndarray,
	boxes: np.ndarray,
	labels: np.ndarray,
	scores: np.ndarray,
	seg_mask: np.ndarray,
	depth: Optional[float],
	waterline_y: float,
	scales,
	output_path: Path,
	class_names: List[str],
	vis_scale: float = 2.0,
) -> None:
	# High-resolution rendering with OpenCV: draw on an enlarged canvas.
	scale = max(1.0, float(vis_scale))
	if scale > 1.0:
		vis = cv2.resize(
			image,
			(None),
			fx=scale,
			fy=scale,
			interpolation=cv2.INTER_CUBIC,
		)
		seg_mask_vis = cv2.resize(
			seg_mask.astype(np.uint8),
			(vis.shape[1], vis.shape[0]),
			interpolation=cv2.INTER_NEAREST,
		)
		boxes_vis = boxes.astype(np.float32) * scale if len(boxes) > 0 else boxes
		waterline_y_vis = waterline_y * scale
	else:
		vis = image.copy()
		seg_mask_vis = seg_mask
		boxes_vis = boxes
		waterline_y_vis = waterline_y

	# Overlay water area (blue).
	water_mask = (seg_mask_vis == 1).astype(np.uint8)
	if water_mask.any():
		overlay = vis.copy()
		overlay[water_mask > 0] = (255, 60, 20)  # deep blue in BGR
		vis = cv2.addWeighted(overlay, 0.36, vis, 0.64, 0)

	# Draw character detections from stage2 output (light green box + small class text).
	det_color = (144, 238, 144)
	for box, lab in zip(boxes_vis, labels):
		x1, y1, x2, y2 = [int(v) for v in box]
		class_name = class_names[int(lab)] if 0 <= int(lab) < len(class_names) else str(int(lab))
		cv2.rectangle(vis, (x1, y1), (x2, y2), det_color, 1)
		cv2.putText(
			vis,
			f"{class_name}",
			(x1, max(15, y1 - 3)),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.32,
			det_color,
			1,
			cv2.LINE_AA,
		)

	# Draw depth scales used by Structure-Constrained estimator.
	# Keep only purple scale values (no horizontal tick lines).
	x_anchor = int(np.median((boxes_vis[:, 0] + boxes_vis[:, 2]) / 2.0)) if len(boxes_vis) > 0 else int(vis.shape[1] * 0.65)
	scale_color = (200, 110, 220)
	x_text = min(vis.shape[1] - 40, x_anchor + 8)
	for s in scales:
		y = int(round(float(s.y_center) * scale))
		if y < 0 or y >= vis.shape[0]:
			continue
		cv2.putText(
			vis,
			f"{float(s.value):.1f}",
			(x_text, y + 4),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.6,
			scale_color,
			2,
			cv2.LINE_AA,
		)

	# Draw waterline.
	if waterline_y_vis >= 0:
		y = int(round(waterline_y_vis))
		cv2.line(vis, (0, y), (vis.shape[1] - 1, y), (0, 255, 255), 2)

	depth_text = "Draft: N/A" if depth is None else f"Draft: {depth:.2f} m"
	(depth_w, depth_h), _ = cv2.getTextSize(depth_text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
	depth_x = max(8, (vis.shape[1] - depth_w) // 2)
	depth_y = max(18, vis.shape[0] - 10)
	cv2.putText(vis, depth_text, (depth_x, depth_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

	output_path.parent.mkdir(parents=True, exist_ok=True)
	cv2.imwrite(str(output_path), vis)


def parse_draftformer_labelme(
	json_path: Path,
	image_shape_hw: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	h, w = image_shape_hw
	with open(json_path, "r", encoding="utf-8") as f:
		data = json.load(f)

	rect_boxes: List[List[float]] = []
	rect_labels: List[int] = []
	rect_scores: List[float] = []

	seg_mask = np.zeros((h, w), dtype=np.uint8)

	for shape in data.get("shapes", []):
		label = str(shape.get("label", ""))
		shape_type = shape.get("shape_type")
		points = shape.get("points", [])
		if not label:
			continue

		if shape_type == "rectangle" and len(points) >= 2:
			if label not in DET_CLASS_TO_ID:
				continue
			p1 = points[0]
			p2 = points[1]
			x1, y1 = float(p1[0]), float(p1[1])
			x2, y2 = float(p2[0]), float(p2[1])
			rect_boxes.append([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])
			rect_labels.append(DET_CLASS_TO_ID[label])
			description = str(shape.get("description", ""))
			score = 1.0
			if "confidence" in description:
				try:
					score = float(description.split(":")[-1].strip())
				except ValueError:
					score = 1.0
			rect_scores.append(score)

		elif shape_type == "polygon" and label == WATER_CLASS_NAME and len(points) >= 3:
			poly = np.array(points, dtype=np.int32)
			if poly.ndim == 2 and poly.shape[1] == 2:
				# Keep binary convention used by evaluate_draftformer.py: 0=bg,1=water.
				cv2.fillPoly(seg_mask, [poly], 1)

	boxes_arr = np.array(rect_boxes, dtype=np.float32).reshape(-1, 4) if rect_boxes else np.zeros((0, 4), dtype=np.float32)
	labels_arr = np.array(rect_labels, dtype=np.int64) if rect_labels else np.zeros((0,), dtype=np.int64)
	scores_arr = np.array(rect_scores, dtype=np.float32) if rect_scores else np.zeros((0,), dtype=np.float32)
	return boxes_arr, labels_arr, scores_arr, seg_mask


def run_stage1(
	image_paths: List[Path],
	config_file: str,
	weights: str,
	output_dir: Path,
	vis_dir: Path,
	score_thresh: float,
	device: str,
) -> List[RoiSample]:
	from shipdetr.inference_common import (
		GeneralizedRCNNPredictor,
		MODEL_TYPE_SHIPDETR,
		ShipDETRPredictor,
		detect_model_type,
		setup_cfg,
	)

	output_dir.mkdir(parents=True, exist_ok=True)
	vis_dir.mkdir(parents=True, exist_ok=True)

	model_type = detect_model_type(config_file)
	cfg = setup_cfg(config_file, weights, device, model_type)
	predictor = ShipDETRPredictor(cfg) if model_type == MODEL_TYPE_SHIPDETR else GeneralizedRCNNPredictor(cfg)

	class_name_by_id = {0: "waterlineArea", 1: "name"}
	roi_records: List[RoiSample] = []

	for img_path in image_paths:
		image = cv2.imread(str(img_path))
		if image is None:
			print(f"[Stage1] Skip unreadable image: {img_path}")
			continue

		outputs = predictor(image)
		instances = outputs["instances"]
		if len(instances) == 0:
			print(f"[Stage1] No detections: {img_path.name}")
			continue

		boxes = instances.pred_boxes.tensor.cpu().numpy()
		classes = instances.pred_classes.cpu().numpy()
		scores = instances.scores.cpu().numpy()

		selected: List[Tuple[np.ndarray, float]] = []
		for box, cls_id, score in zip(boxes, classes, scores):
			cls_name = class_name_by_id.get(int(cls_id), f"class_{int(cls_id)}")
			if cls_name != WATERLINE_AREA_CLASS:
				continue
			if float(score) < score_thresh:
				continue
			selected.append((box, float(score)))

		if not selected:
			print(f"[Stage1] No waterlineArea above threshold: {img_path.name}")
			continue

		stem = img_path.stem

		for idx, (box, score) in enumerate(selected):
			crop, (x1, y1, x2, y2) = safe_crop(image, box)
			roi_name = f"{stem}_roi_{idx:02d}"
			roi_path = output_dir / f"{roi_name}.jpg"
			cv2.imwrite(str(roi_path), crop)

			# Per-sample stage1 visualization.
			stage1_vis_path = vis_dir / f"{roi_name}_stage1.jpg"
			save_stage1_visualization(image, [(box, score)], stage1_vis_path)

			roi_records.append(
				RoiSample(
					roi_name=roi_name,
					source_image=img_path.name,
					roi_image_path=roi_path,
					bbox_xyxy=[float(x1), float(y1), float(x2), float(y2)],
					score=score,
				)
			)

	with open(output_dir / "stage1_roi_manifest.json", "w", encoding="utf-8") as f:
		json.dump([r.__dict__ | {"roi_image_path": str(r.roi_image_path)} for r in roi_records], f, ensure_ascii=False, indent=2)

	return roi_records


def legacy_predictor(config_file: str, weights: str, device: str):
	"""Adapt a configured DraftFormer model to the same stage 2 output format."""
	from detectron2.data import MetadataCatalog
	from DraftFormer.data.datasets.register_ship_dataset import FINAL_CLASS_NAMES, FINAL_SEG_CLASSES
	from DraftFormer.inference.predictor import DraftFormerPredictor

	# Predictor initialization reads MetadataCatalog[dataset].thing_classes.
	# In demo-only inference, dataset root may be absent and registration skipped,
	# so we prefill metadata for known dataset names.
	for dataset_name in ("ship_multitask_train", "ship_multitask_val", "ship_multitask_test"):
		meta = MetadataCatalog.get(dataset_name)
		if not hasattr(meta, "thing_classes") or not meta.thing_classes:
			meta.set(
				thing_classes=FINAL_CLASS_NAMES,
				stuff_classes=FINAL_SEG_CLASSES,
				evaluator_type="coco",
			)

	predictor = DraftFormerPredictor(
		config_file=config_file,
		weights_path=weights,
		device=device,
	)

	def predict(path: Path) -> Prediction:
		result = predictor.predict(str(path))
		boxes = result.detection.boxes
		return Prediction(
			np.asarray([box.xyxy for box in boxes]).reshape(-1, 4),
			[box.class_name for box in boxes],
			np.asarray([box.confidence for box in boxes]),
			result.segmentation.get_binary_mask(),
		)

	return predict


def run_stage2(
	roi_records: List[RoiSample],
	config_file: Optional[str],
	weights: Optional[str],
	output_dir: Path,
	vis_dir: Path,
	device: str,
) -> List[Dict[str, str]]:
	output_dir.mkdir(parents=True, exist_ok=True)
	vis_dir.mkdir(parents=True, exist_ok=True)
	if config_file is None:
		predictor = Predictor(weights, device)
	else:
		predictor = legacy_predictor(config_file, weights, device)

	stage2_records: List[Dict[str, str]] = []
	for sample in roi_records:
		image_path = sample.roi_image_path
		json_path, vis_path = save_prediction(image_path, predictor(image_path), output_dir)
		shutil.copyfile(vis_path, vis_dir / f"{sample.roi_name}_stage2.jpg")

		stage2_records.append(
			{
				"roi_name": sample.roi_name,
				"roi_image_path": str(image_path),
				"stage2_json": str(json_path),
				"stage2_vis": str(vis_path),
			}
		)

	with open(output_dir / "stage2_manifest.json", "w", encoding="utf-8") as f:
		json.dump(stage2_records, f, ensure_ascii=False, indent=2)

	return stage2_records


def run_stage3(
	stage2_records: List[Dict[str, str]],
	output_dir: Path,
	vis_dir: Path,
	vis_scale: float,
) -> List[Dict[str, object]]:
	from utils.algorithms.structure_constrained_vessel_draft_depth_estimation import StructureConstrainedVesselDraftDepthEstimation

	output_dir.mkdir(parents=True, exist_ok=True)
	vis_dir.mkdir(parents=True, exist_ok=True)

	results: List[Dict[str, object]] = []

	for item in stage2_records:
		roi_name = item["roi_name"]
		image_path = Path(item["roi_image_path"])
		json_path = Path(item["stage2_json"])

		image = cv2.imread(str(image_path))
		if image is None:
			print(f"[Stage3] Skip unreadable ROI image: {image_path}")
			continue

		h, w = image.shape[:2]
		boxes, labels, scores, seg_mask = parse_draftformer_labelme(json_path, (h, w))

		estimator = StructureConstrainedVesselDraftDepthEstimation(
			class_names=FINAL_DET_CLASSES,
			water_class_id=1,
			min_confidence=0.01,
		)
		detail = estimator.estimate_with_details(boxes, labels, scores, seg_mask)

		sample_result = {
			"roi_name": roi_name,
			"roi_image": str(image_path),
			"depth_m": None if detail.depth is None else float(detail.depth),
			"success": bool(detail.success),
			"waterline_y": float(detail.waterline_y),
			"waterline_xy": None if detail.waterline_xy is None else [float(detail.waterline_xy[0]), float(detail.waterline_xy[1])],
			"method": detail.method,
			"debug_info": detail.debug_info,
		}
		results.append(sample_result)
		depth_text = "N/A" if detail.depth is None else f"{float(detail.depth):.4f}"
		print(f"[Stage3] {roi_name}: depth={depth_text}")

		with open(output_dir / f"{roi_name}.json", "w", encoding="utf-8") as f:
			json.dump(sample_result, f, ensure_ascii=False, indent=2)

		create_stage3_visualization(
			image=image,
			boxes=boxes,
			labels=labels,
			scores=scores,
			seg_mask=seg_mask,
			depth=detail.depth,
			waterline_y=detail.waterline_y,
			scales=detail.scales,
			output_path=vis_dir / f"{roi_name}_stage3.jpg",
			class_names=FINAL_DET_CLASSES,
			vis_scale=vis_scale,
		)

	with open(output_dir / "stage3_summary.json", "w", encoding="utf-8") as f:
		json.dump(results, f, ensure_ascii=False, indent=2)

	# Save concise CSV for quick checking.
	csv_path = output_dir / "stage3_depth.csv"
	with open(csv_path, "w", newline="", encoding="utf-8") as f:
		writer = csv.writer(f)
		writer.writerow(["filename", "depth"])
		for r in results:
			writer.writerow([r["roi_name"], "" if r["depth_m"] is None else f"{float(r['depth_m']):.6f}"])

	return results


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Three-stage ship draft demo with RF-DETR-Seg Nano")
	parser.add_argument("--stage1-config", default="configs/faster_rcnn_ship_component.yaml", help="Stage1 detect config")
	parser.add_argument("--stage1-weights", required=True, help="Stage1 detect weights")
	parser.add_argument(
		"--stage2-config",
		help="Select the legacy DraftFormer predictor using this configuration",
	)
	parser.add_argument("--stage2-weights", help="Override the default checkpoints/draft_perception_seg.pt")
	parser.add_argument("--input", default="./demo", help="Input image or directory")
	parser.add_argument("--stage1-output", default="./output/demo_result1", help="Stage1 ROI output directory")
	parser.add_argument("--stage2-output", default="./output/demo_result2", help="Stage2 output directory")
	parser.add_argument("--stage3-output", default="./output/demo_result3", help="Stage3 output directory")
	parser.add_argument("--demo-vis-dir", default="./output/demo_visualizations", help="Per-sample stage visualization directory")
	parser.add_argument("--score-thresh", type=float, default=0.3, help="Stage1 score threshold for waterlineArea")
	parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="Inference device")
	parser.add_argument("--stage3-vis-scale", type=float, default=2.0, help="Stage3 visualization scale for high-resolution rendering")
	args = parser.parse_args()
	if args.stage2_config is not None and args.stage2_weights is None:
		parser.error("--stage2-config requires the matching legacy --stage2-weights")
	return args


def main() -> None:
	args = parse_args()

	input_path = Path(args.input)
	stage1_output = Path(args.stage1_output)
	stage2_output = Path(args.stage2_output)
	stage3_output = Path(args.stage3_output)
	demo_vis_dir = Path(args.demo_vis_dir)

	images = collect_images(input_path)
	if not images:
		raise FileNotFoundError(f"No image found from input path: {input_path}")

	print("=" * 88)
	print("Three-stage ship draft demo pipeline")
	print("=" * 88)
	print(f"Input images            : {len(images)}")
	print(f"Stage1 output (ROI)     : {stage1_output}")
	print(f"Stage2 output           : {stage2_output}")
	print(f"Stage3 output           : {stage3_output}")
	print(f"Demo visualizations     : {demo_vis_dir}")
	print("=" * 88)

	# Stage 1
	print("\n[Stage1] ROI localization start...")
	stage1_records = run_stage1(
		image_paths=images,
		config_file=args.stage1_config,
		weights=args.stage1_weights,
		output_dir=stage1_output,
		vis_dir=demo_vis_dir,
		score_thresh=args.score_thresh,
		device=args.device,
	)
	print(f"[Stage1] ROI count: {len(stage1_records)}")
	if not stage1_records:
		print("[Stage1] No ROI found, pipeline finished early.")
		return

	# Stage 2
	print("\n[Stage2] Instance segmentation start...")
	stage2_records = run_stage2(
		roi_records=stage1_records,
		config_file=args.stage2_config,
		weights=args.stage2_weights,
		output_dir=stage2_output,
		vis_dir=demo_vis_dir,
		device=args.device,
	)
	print(f"[Stage2] Parsed ROI count: {len(stage2_records)}")
	if not stage2_records:
		print("[Stage2] No predictions generated, pipeline finished early.")
		return

	# Stage 3
	print("\n[Stage3] Structure-Constrained depth estimation start...")
	stage3_results = run_stage3(
		stage2_records=stage2_records,
		output_dir=stage3_output,
		vis_dir=demo_vis_dir,
		vis_scale=args.stage3_vis_scale,
	)
	ok_num = sum(1 for r in stage3_results if r.get("success"))
	print(f"[Stage3] Success: {ok_num}/{len(stage3_results)}")

	print("\nPipeline done.")


if __name__ == "__main__":
	main()
