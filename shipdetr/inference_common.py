#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ShipDETR/Faster R-CNN 推理与评估公共工具。"""

import csv
import glob
import json
import logging
import os
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import yaml
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from detectron2.structures import Instances

from shipdetr.config import add_shipdetr_config
from shipdetr.modeling import ShipDETR  # noqa: F401  # 确保元架构已注册

MODEL_TYPE_SHIPDETR = "ShipDETR"
MODEL_TYPE_GENERALIZED_RCNN = "GeneralizedRCNN"

logger = logging.getLogger("shipdetr.inference")
logging.basicConfig(level=logging.INFO)


def detect_model_type(config_file: str) -> str:
    with open(config_file, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)
    meta_arch = cfg_dict.get("MODEL", {}).get("META_ARCHITECTURE", "")
    if meta_arch == MODEL_TYPE_GENERALIZED_RCNN:
        return MODEL_TYPE_GENERALIZED_RCNN
    return MODEL_TYPE_SHIPDETR


def setup_cfg(config_file: str, weights: str, device: str, model_type: str):
    cfg = get_cfg()
    if model_type == MODEL_TYPE_SHIPDETR:
        add_shipdetr_config(cfg)
    cfg.merge_from_file(config_file)
    cfg.MODEL.WEIGHTS = weights
    cfg.MODEL.DEVICE = device
    cfg.freeze()
    return cfg


def get_image_files(input_path: str) -> List[str]:
    if os.path.isfile(input_path):
        return [input_path]
    if not os.path.isdir(input_path):
        return []
    files: List[str] = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
        files.extend(glob.glob(os.path.join(input_path, ext)))
        files.extend(glob.glob(os.path.join(input_path, ext.upper())))
    return sorted(files)


def load_detection_labels(label_path: str, img_width: int, img_height: int) -> Tuple[np.ndarray, np.ndarray]:
    boxes = []
    labels = []
    if not os.path.isfile(label_path):
        return np.array([]).reshape(0, 4), np.array([], dtype=np.int64)
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            class_id, cx, cy, w, h = map(float, parts)
            x_center_abs = cx * img_width
            y_center_abs = cy * img_height
            w_abs = w * img_width
            h_abs = h * img_height
            x_min = x_center_abs - w_abs / 2
            y_min = y_center_abs - h_abs / 2
            x_max = x_center_abs + w_abs / 2
            y_max = y_center_abs + h_abs / 2
            boxes.append([x_min, y_min, x_max, y_max])
            labels.append(int(class_id))
    if len(boxes) == 0:
        return np.array([]).reshape(0, 4), np.array([], dtype=np.int64)
    return np.array(boxes), np.array(labels, dtype=np.int64)


def create_labelme_json(
    image_path: str,
    instances: Instances,
    class_names: Dict[int, str],
    score_thresh: float,
    orig_size: Tuple[int, int],
) -> dict:
    image_name = os.path.basename(image_path)
    image_height, image_width = orig_size
    labelme_data = {
        "version": "5.5.0",
        "flags": {},
        "shapes": [],
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": image_height,
        "imageWidth": image_width,
    }
    if len(instances) == 0:
        return labelme_data
    boxes = instances.pred_boxes.tensor.cpu().numpy()
    scores = instances.scores.cpu().numpy()
    classes = instances.pred_classes.cpu().numpy()
    for box, score, cls in zip(boxes, scores, classes):
        if score < score_thresh:
            continue
        x1, y1, x2, y2 = box.astype(float)
        x1 = max(0, min(x1, image_width))
        y1 = max(0, min(y1, image_height))
        x2 = max(0, min(x2, image_width))
        y2 = max(0, min(y2, image_height))
        shape = {
            "label": class_names.get(int(cls), f"class_{cls}"),
            "points": [[x1, y1], [x2, y2]],
            "group_id": None,
            "description": f"confidence: {score:.3f}",
            "shape_type": "rectangle",
            "flags": {},
            "mask": None,
        }
        labelme_data["shapes"].append(shape)
    return labelme_data


def visualize_detection(
    image: np.ndarray,
    instances: Instances,
    class_names: Dict[int, str],
    class_colors: Dict[int, Tuple[int, int, int]],
    score_thresh: float,
    gt_boxes: np.ndarray = None,
    gt_labels: np.ndarray = None,
    show_gt: bool = False,
) -> np.ndarray:
    vis_image = image.copy()
    if show_gt and gt_boxes is not None and gt_labels is not None and len(gt_boxes) > 0:
        for box, label in zip(gt_boxes, gt_labels):
            x1, y1, x2, y2 = box.astype(int)
            color = class_colors.get(int(label), (128, 128, 128))
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 1, lineType=cv2.LINE_4)
            text = f"GT:{class_names.get(int(label), str(label))}"
            cv2.putText(vis_image, text, (x1, y2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    if len(instances) > 0:
        boxes = instances.pred_boxes.tensor.cpu().numpy()
        scores = instances.scores.cpu().numpy()
        classes = instances.pred_classes.cpu().numpy()
        for box, score, cls in zip(boxes, scores, classes):
            if score < score_thresh:
                continue
            x1, y1, x2, y2 = box.astype(int)
            color = class_colors.get(int(cls), (255, 255, 255))
            label = f"{class_names.get(int(cls), str(cls))}: {score:.2f}"
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
            (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(vis_image, (x1, y1 - text_h - baseline - 5), (x1 + text_w, y1), color, -1)
            cv2.putText(vis_image, label, (x1, y1 - baseline - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return vis_image


def measure_model_performance(model, test_image: np.ndarray, predictor, num_warmup: int = 10, num_iterations: int = 50):
    stats = {}
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    stats["params_M"] = total_params / 1e6
    stats["trainable_params_M"] = trainable_params / 1e6
    if test_image is None:
        return stats
    for _ in range(num_warmup):
        _ = predictor(test_image)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start_time = time.time()
    for _ in range(num_iterations):
        _ = predictor(test_image)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.time() - start_time
    stats["fps"] = num_iterations / elapsed
    stats["latency_ms"] = elapsed / num_iterations * 1000
    return stats


def save_metrics_to_csv(csv_path: str, row_data: dict, columns: List[str]):
    file_exists = os.path.isfile(csv_path)
    has_header = False
    if file_exists:
        with open(csv_path, "r", encoding="utf-8") as f:
            first_line = f.readline().strip()
            has_header = bool(first_line)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if not has_header:
            writer.writeheader()
        writer.writerow(row_data)


class GeneralizedRCNNPredictor:
    """通用 Detectron2 推理器（Faster R-CNN/RetinaNet）。"""

    def __init__(self, cfg):
        self.cfg = cfg.clone()
        self.cfg.defrost()
        self.cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        self.cfg.freeze()
        self.model = build_model(self.cfg)
        self.model.eval()
        checkpointer = DetectionCheckpointer(self.model)
        checkpointer.load(self.cfg.MODEL.WEIGHTS)
        self.min_size_test = cfg.INPUT.MIN_SIZE_TEST
        self.max_size_test = cfg.INPUT.MAX_SIZE_TEST

    def preprocess(self, image: np.ndarray) -> Dict:
        orig_h, orig_w = image.shape[:2]
        scale = self.min_size_test / min(orig_h, orig_w)
        if max(orig_h, orig_w) * scale > self.max_size_test:
            scale = self.max_size_test / max(orig_h, orig_w)
        new_h = int(orig_h * scale + 0.5)
        new_w = int(orig_w * scale + 0.5)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        image_tensor = torch.as_tensor(resized.transpose(2, 0, 1).astype("float32"))
        return {
            "image": image_tensor,
            "height": new_h,
            "width": new_w,
            "orig_height": orig_h,
            "orig_width": orig_w,
            "scale": scale,
        }

    def postprocess(self, instances, orig_size: Tuple[int, int], input_info: Dict) -> Instances:
        if len(instances) == 0:
            return instances
        boxes = instances.pred_boxes.tensor.clone()
        orig_h, orig_w = orig_size
        boxes /= input_info["scale"]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, orig_w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, orig_h)
        new_instances = Instances((orig_h, orig_w))
        new_instances.pred_boxes = instances.pred_boxes.__class__(boxes)
        new_instances.scores = instances.scores
        new_instances.pred_classes = instances.pred_classes
        return new_instances

    @torch.no_grad()
    def __call__(self, image: np.ndarray) -> Dict:
        orig_h, orig_w = image.shape[:2]
        input_dict = self.preprocess(image)
        outputs = self.model([input_dict])
        instances = outputs[0]["instances"]
        instances = self.postprocess(instances, (orig_h, orig_w), input_dict)
        return {"instances": instances}


class ShipDETRPredictor:
    """ShipDETR 推理器。"""

    def __init__(self, cfg):
        self.cfg = cfg.clone()
        self.cfg.defrost()
        self.cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        self.cfg.freeze()
        self.model = build_model(self.cfg)
        self.model.eval()
        checkpointer = DetectionCheckpointer(self.model)
        checkpointer.load(self.cfg.MODEL.WEIGHTS)
        self.input_size = tuple(cfg.INPUT.IMAGE_SIZE)

    def preprocess(self, image: np.ndarray) -> Dict:
        orig_h, orig_w = image.shape[:2]
        target_w, target_h = self.input_size
        scale = min(target_w / orig_w, target_h / orig_h)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_left = (target_w - new_w) // 2
        pad_top = (target_h - new_h) // 2
        pad_right = target_w - new_w - pad_left
        pad_bottom = target_h - new_h - pad_top
        padded = cv2.copyMakeBorder(
            resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
        image_tensor = torch.as_tensor(padded.transpose(2, 0, 1).astype("float32"))
        return {
            "image": image_tensor,
            "height": target_h,
            "width": target_w,
            "orig_height": orig_h,
            "orig_width": orig_w,
        }

    @torch.no_grad()
    def __call__(self, image: np.ndarray) -> Dict:
        orig_h, orig_w = image.shape[:2]
        input_dict = self.preprocess(image)
        outputs = self.model([input_dict])
        instances = outputs[0]["instances"]
        if len(instances) > 0:
            boxes = instances.pred_boxes.tensor.cpu().numpy()
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, orig_w)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, orig_h)
            instances.pred_boxes.tensor = torch.from_numpy(boxes).to(instances.pred_boxes.tensor.device)
        return {"instances": instances}
