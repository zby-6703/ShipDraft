#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ShipDETR / Faster R-CNN 推理预测脚本（仅预测）

用法示例:
    python scripts/predict_shipdetr.py \
        --config-file configs/shipdetr_ship_component.yaml \
        --weights ./checkpoints/draftformer.pth \
        --input ./data/my_detShipComponent/images/test \
        --output-dir ./output/shipdetr_pred \
        --save-vis --save-json
    python scripts/predict_shipdetr.py \
        --config-file configs/faster_rcnn_ship_component.yaml \
        --weights ./checkpoints/faster-rcnn.pth \
        --input ./demo \
        --output-dir ./output/demo_result1 \
        --save-vis --save-json

说明:
1. 该脚本只做推理预测，不需要真实标签路径。
2. 输入仅需通过 --input 指定单张图像或图像目录。
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import cv2
from tqdm import tqdm

from shipdetr.inference_common import (
    GeneralizedRCNNPredictor,
    MODEL_TYPE_GENERALIZED_RCNN,
    MODEL_TYPE_SHIPDETR,
    ShipDETRPredictor,
    create_labelme_json,
    detect_model_type,
    get_image_files,
    logger,
    setup_cfg,
    visualize_detection,
)

CLASS_NAME_BY_ID = {
    0: "waterlineArea",
    1: "name",
}
CLASS_COLOR_BY_ID = {
    0: (255, 0, 0),
    1: (0, 255, 0),
}


def parse_args():
    parser = argparse.ArgumentParser(description="ShipDETR/Faster R-CNN 推理预测脚本（仅预测）")
    parser.add_argument("--config-file", required=True, help="配置文件路径")
    parser.add_argument("--weights", required=True, help="模型权重路径")
    parser.add_argument("--input", required=True, type=str, help="输入图像路径或图像目录")
    parser.add_argument("--output-dir", default="./prediction_results", help="输出目录")
    parser.add_argument("--score-thresh", type=float, default=0.3, help="可视化和导出阈值")
    parser.add_argument("--save-vis", action="store_true", help="保存可视化")
    parser.add_argument("--save-json", action="store_true", help="保存 LabelMe JSON")
    parser.add_argument("--device", default="cuda", help="设备（cuda/cpu）")
    return parser.parse_args()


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

    print("=" * 70)
    print(f"{model_type_display} 推理预测")
    print("=" * 70)
    print(f"配置文件:     {args.config_file}")
    print(f"模型权重:     {args.weights}")
    print(f"输入路径:     {args.input}")
    print(f"输出目录:     {args.output_dir}")
    print("=" * 70)

    cfg = setup_cfg(args.config_file, args.weights, args.device, model_type)
    predictor = ShipDETRPredictor(cfg) if model_type == MODEL_TYPE_SHIPDETR else GeneralizedRCNNPredictor(cfg)

    image_paths = get_image_files(args.input)
    if len(image_paths) == 0:
        logger.error(f"未找到可推理图像: {args.input}")
        return

    records = []
    for image_path in tqdm(image_paths, desc="推理进度"):
        image = cv2.imread(image_path)
        if image is None:
            logger.warning(f"无法读取图像: {image_path}")
            continue

        h, w = image.shape[:2]
        stem = os.path.splitext(os.path.basename(image_path))[0]

        outputs = predictor(image)
        instances = outputs["instances"]

        if args.save_vis:
            vis = visualize_detection(
                image=image,
                instances=instances,
                class_names=CLASS_NAME_BY_ID,
                class_colors=CLASS_COLOR_BY_ID,
                score_thresh=args.score_thresh,
                show_gt=False,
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

        records.append(
            {
                "image": image_path,
                "num_predictions": int(len(instances)),
            }
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = output_dir / f"prediction_summary_{timestamp}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "model_type": model_type_display,
                "config_file": args.config_file,
                "weights": args.weights,
                "input": args.input,
                "num_images": len(records),
                "records": records,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 70)
    print("推理完成")
    print("=" * 70)
    print(f"图像数量:     {len(records)}")
    print(f"汇总文件:     {summary_path}")
    if args.save_vis:
        print(f"可视化目录:   {vis_dir}")
    if args.save_json:
        print(f"JSON 目录:    {json_dir}")


if __name__ == "__main__":
    main()
