#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ShipDETR / Faster R-CNN 验证评估脚本（仅评估）

用法示例:
    python scripts/evaluate_shipdetr.py \
        --config-file configs/faster_rcnn_ship_component.yaml \
        --weights ./checkpoints/faster-rcnn.pth \
        --data-dir ./data/my_detShipComponent \
        --label-dir ./data/my_detShipComponent/labels/val \
        --split val \
        --output-dir ./output/shipdetr_eval \
        --save-vis --save-json

说明:
1. 该脚本只做评估，必须提供真实标签路径 --label-dir。
2. 推理预测请使用 shipdetr/predict.py。
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from shipdetr.data import SHIP_COMPONENT_CLASS_NAMES, register_ship_component_dataset
from shipdetr.inference_common import (
    GeneralizedRCNNPredictor,
    MODEL_TYPE_GENERALIZED_RCNN,
    MODEL_TYPE_SHIPDETR,
    ShipDETRPredictor,
    create_labelme_json,
    detect_model_type,
    get_image_files,
    load_detection_labels,
    logger,
    measure_model_performance,
    save_metrics_to_csv,
    setup_cfg,
    visualize_detection,
)
from utils.metrics.detection_metrics import DetectionMetrics

CLASS_NAME_BY_ID = {idx: name for idx, name in enumerate(SHIP_COMPONENT_CLASS_NAMES)}
CLASS_COLOR_BY_ID = {
    0: (255, 0, 0),
    1: (0, 255, 0),
}


def parse_args():
    parser = argparse.ArgumentParser(description="ShipDETR/Faster R-CNN 验证评估脚本（仅评估）")
    parser.add_argument("--config-file", required=True, help="配置文件路径")
    parser.add_argument("--weights", required=True, help="模型权重路径")
    parser.add_argument("--data-dir", required=True, help="数据集根目录（用于读取 images/<split>）")
    parser.add_argument("--label-dir", required=True, help="真实标签目录（可直接传 labels/<split>）")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"], help="评估分割")
    parser.add_argument("--output-dir", default="./evaluation_results", help="输出目录")
    parser.add_argument("--score-thresh", type=float, default=0.1, help="评估和可视化阈值")
    parser.add_argument("--save-vis", action="store_true", help="保存可视化")
    parser.add_argument("--save-json", action="store_true", help="保存预测 JSON")
    parser.add_argument("--show-gt", action="store_true", help="可视化叠加真值")
    parser.add_argument("--csv-output", type=str, default=None, help="CSV 输出路径")
    parser.add_argument("--device", default="cuda", help="设备（cuda/cpu）")
    parser.add_argument("--measure-performance", action="store_true", help="测量参数量和 FPS")
    parser.add_argument("--fps-iterations", type=int, default=50, help="FPS 测量迭代次数")
    return parser.parse_args()


def resolve_image_dir(data_dir: str, split: str) -> str:
    candidates = [
        os.path.join(data_dir, "images", split),
        os.path.join(data_dir, split),
        data_dir,
    ]
    for candidate in candidates:
        if os.path.isdir(candidate):
            return candidate
    return candidates[0]


def resolve_label_dir(label_dir: str, split: str) -> str:
    split_dir = os.path.join(label_dir, split)
    if os.path.isdir(split_dir):
        return split_dir
    return label_dir


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = output_dir / "visualizations"
    json_dir = output_dir / "predictions"

    if args.save_vis:
        vis_dir.mkdir(parents=True, exist_ok=True)
    if args.save_json:
        json_dir.mkdir(parents=True, exist_ok=True)

    model_type = detect_model_type(args.config_file)
    model_type_display = "Faster R-CNN" if model_type == MODEL_TYPE_GENERALIZED_RCNN else "ShipDETR"

    image_dir = resolve_image_dir(args.data_dir, args.split)
    label_dir = resolve_label_dir(args.label_dir, args.split)

    print("=" * 70)
    print(f"{model_type_display} 验证评估")
    print("=" * 70)
    print(f"配置文件:     {args.config_file}")
    print(f"模型权重:     {args.weights}")
    print(f"图像目录:     {image_dir}")
    print(f"标签目录:     {label_dir}")
    print(f"输出目录:     {args.output_dir}")
    print("=" * 70)

    cfg = setup_cfg(args.config_file, args.weights, args.device, model_type)

    if model_type == MODEL_TYPE_SHIPDETR:
        register_ship_component_dataset(args.data_dir)

    predictor = ShipDETRPredictor(cfg) if model_type == MODEL_TYPE_SHIPDETR else GeneralizedRCNNPredictor(cfg)

    image_paths = get_image_files(image_dir)
    if len(image_paths) == 0:
        logger.error(f"未找到评估图像: {image_dir}")
        return

    metrics = DetectionMetrics(
        num_classes=len(SHIP_COMPONENT_CLASS_NAMES),
        class_names=SHIP_COMPONENT_CLASS_NAMES,
    )

    labeled_paths = []
    for image_path in image_paths:
        stem = os.path.splitext(os.path.basename(image_path))[0]
        if os.path.isfile(os.path.join(label_dir, f"{stem}.txt")):
            labeled_paths.append(image_path)

    if len(labeled_paths) == 0:
        logger.error(f"评估需要真实标签，未在目录中找到标签文件: {label_dir}")
        return

    if len(labeled_paths) < len(image_paths):
        logger.warning(
            f"图像共 {len(image_paths)} 张，带标签 {len(labeled_paths)} 张，将仅评估带标签样本。"
        )

    perf_stats = None
    if args.measure_performance:
        test_image = cv2.imread(labeled_paths[0])
        perf_stats = measure_model_performance(
            predictor.model,
            test_image,
            predictor,
            num_warmup=10,
            num_iterations=args.fps_iterations,
        )

    for idx, image_path in enumerate(tqdm(labeled_paths, desc="评估进度")):
        image = cv2.imread(image_path)
        if image is None:
            continue

        h, w = image.shape[:2]
        stem = os.path.splitext(os.path.basename(image_path))[0]
        gt_boxes, gt_labels = load_detection_labels(os.path.join(label_dir, f"{stem}.txt"), w, h)

        if len(gt_labels) == 0:
            continue

        outputs = predictor(image)
        instances = outputs["instances"]

        pred_boxes = instances.pred_boxes.tensor.cpu().numpy() if len(instances) > 0 else np.array([]).reshape(0, 4)
        pred_scores = instances.scores.cpu().numpy() if len(instances) > 0 else np.array([])
        pred_labels = instances.pred_classes.cpu().numpy() if len(instances) > 0 else np.array([], dtype=np.int64)

        metrics.add_image(
            image_id=idx,
            pred_boxes=pred_boxes,
            pred_scores=pred_scores,
            pred_labels=pred_labels,
            gt_boxes=gt_boxes,
            gt_labels=gt_labels,
        )

        if args.save_vis:
            vis = visualize_detection(
                image=image,
                instances=instances,
                class_names=CLASS_NAME_BY_ID,
                class_colors=CLASS_COLOR_BY_ID,
                score_thresh=args.score_thresh,
                gt_boxes=gt_boxes if args.show_gt else None,
                gt_labels=gt_labels if args.show_gt else None,
                show_gt=args.show_gt,
            )
            cv2.imwrite(str(vis_dir / f"{stem}_vis.jpg"), vis)

        if args.save_json:
            labelme = create_labelme_json(
                image_path=image_path,
                instances=instances,
                class_names=CLASS_NAME_BY_ID,
                score_thresh=args.score_thresh,
                orig_size=(h, w),
            )
            with open(json_dir / f"{stem}.json", "w", encoding="utf-8") as f:
                json.dump(labelme, f, ensure_ascii=False, indent=2)

    eval_results = metrics.compute()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report = {
        "meta": {
            "evaluation_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model_type": model_type_display,
            "config_file": args.config_file,
            "model_weights": args.weights,
            "data_dir": args.data_dir,
            "label_dir": label_dir,
            "split": args.split,
            "device": args.device,
        },
        "metrics": eval_results,
    }
    if perf_stats:
        report["performance"] = perf_stats

    json_report_path = output_dir / f"evaluation_report_{timestamp}.json"
    with open(json_report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    txt_report_path = output_dir / f"evaluation_report_{timestamp}.txt"
    with open(txt_report_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write(f"{model_type_display} 验证评估报告\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"mAP@0.5: {eval_results.get('mAP@0.5', 0.0):.4f}\n")
        f.write(f"mAP@0.75: {eval_results.get('mAP@0.75', 0.0):.4f}\n")
        f.write(f"mAP@0.5:0.95: {eval_results.get('mAP@0.5:0.95', 0.0):.4f}\n")
        f.write(f"Precision: {eval_results.get('precision', 0.0):.4f}\n")
        f.write(f"Recall: {eval_results.get('recall', 0.0):.4f}\n")
        f.write(f"Total Predictions: {eval_results.get('total_predictions', 0)}\n")
        f.write(f"Total GT: {eval_results.get('total_gt', 0)}\n")

    csv_path = args.csv_output if args.csv_output else str(output_dir / "evaluation_results.csv")
    csv_columns = [
        "timestamp",
        "model_type",
        "model_weights",
        "data_dir",
        "label_dir",
        "split",
        "mAP@0.5",
        "mAP@0.75",
        "mAP@0.5:0.95",
        "precision",
        "recall",
        "total_predictions",
        "total_gt",
        "params_M",
        "fps",
    ]
    row_data = {
        "timestamp": report["meta"]["evaluation_time"],
        "model_type": model_type_display,
        "model_weights": os.path.basename(args.weights),
        "data_dir": args.data_dir,
        "label_dir": label_dir,
        "split": args.split,
        "mAP@0.5": f"{eval_results.get('mAP@0.5', 0.0):.4f}",
        "mAP@0.75": f"{eval_results.get('mAP@0.75', 0.0):.4f}",
        "mAP@0.5:0.95": f"{eval_results.get('mAP@0.5:0.95', 0.0):.4f}",
        "precision": f"{eval_results.get('precision', 0.0):.4f}",
        "recall": f"{eval_results.get('recall', 0.0):.4f}",
        "total_predictions": eval_results.get("total_predictions", 0),
        "total_gt": eval_results.get("total_gt", 0),
        "params_M": f"{perf_stats.get('params_M', 0.0):.2f}" if perf_stats else "",
        "fps": f"{perf_stats.get('fps', 0.0):.2f}" if perf_stats else "",
    }
    save_metrics_to_csv(csv_path, row_data, csv_columns)

    print("\n" + "=" * 70)
    print("评估完成")
    print("=" * 70)
    print(f"mAP@0.5:       {eval_results.get('mAP@0.5', 0.0):.4f}")
    print(f"mAP@0.5:0.95:  {eval_results.get('mAP@0.5:0.95', 0.0):.4f}")
    print(f"Precision:     {eval_results.get('precision', 0.0):.4f}")
    print(f"Recall:        {eval_results.get('recall', 0.0):.4f}")
    print(f"JSON 报告:     {json_report_path}")
    print(f"CSV 结果:      {csv_path}")


if __name__ == "__main__":
    main()
