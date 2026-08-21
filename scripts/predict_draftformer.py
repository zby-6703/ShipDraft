#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
通用预测脚本 - 使用DraftFormer进行推理

使用命令:
python scripts/predict_draftformer.py \
    --config configs/DraftFormer_HybridBackbone_HybridEncoderPixelDecoder_Dual-QuerySharedDecoder.yaml \
    --weights ./checkpoints/draftformer.pth \
    --input ./data/hybrid_reading/images/test \
    --output-dir ./output/predictions \
    --save-vis --save-json
支持：
1. 单张图片预测
2. 批量图片预测
3. 保存预测结果（JSON格式）
4. 可视化预测结果
5. 矩形输入推理（如256×640）- 自动从配置文件检测
"""

import argparse
import json
import cv2
import numpy as np
import sys
import os

from pathlib import Path
from tqdm import tqdm

from DraftFormer.inference.predictor import DraftFormerPredictor


def visualize_prediction(image_path, prediction, output_path, show_labels=True):
    """
    可视化预测结果
    
    Args:
        image_path: 原始图片路径
        prediction: MultiTaskPrediction对象
        output_path: 输出图片路径
        show_labels: 是否显示标签
    """
    # 读取原始图片
    img = cv2.imread(image_path)
    if img is None:
        print(f"⚠️ 无法读取图片: {image_path}")
        return
    
    # 创建RGB版本用于叠加
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 1. 绘制检测框
    for box in prediction.detection.boxes:
        x1, y1, x2, y2 = box.xyxy.astype(int)
        
        # 绘制矩形框
        color = (0, 255, 0)  # 绿色
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # 绘制标签
        if show_labels:
            # 🔥【修改】只显示类别名称，不显示置信度（小字体，透明背景）
            label = f"{box.class_name}"
            cv2.putText(img, label, (x1, y1 - 2),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    # 2. 叠加分割mask (半透明蓝色)
    water_mask = prediction.segmentation.get_binary_mask(threshold=0.5)
    if water_mask.sum() > 0:
        # 创建蓝色叠加
        overlay = img.copy()
        overlay[water_mask > 0] = [255, 0, 0]  # 蓝色 (BGR格式)
        
        # 半透明混合
        cv2.addWeighted(overlay, 0.3, img, 0.7, 0, img)
        
        # 添加水体占比文字
        water_ratio = water_mask.sum() / water_mask.size
        # text = f"Water: {water_ratio*100:.1f}%"
        # cv2.putText(img, text, (10, 30),
        #            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 1)
    
    # 保存结果
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), img)


def save_prediction_json(prediction, output_path, original_image_path=None):
    """
    保存预测结果为LabelMe兼容的JSON格式
    
    Args:
        prediction: MultiTaskPrediction对象
        output_path: 输出JSON文件路径
        original_image_path: 原始图片路径（用于正确设置imagePath字段）
    """
    # LabelMe基础字段
    img_height, img_width = prediction.segmentation.orig_shape
    
    # 🔥【修复】使用原始图片路径获取正确的文件名
    if original_image_path is not None:
        image_name = Path(original_image_path).name
    elif prediction.image_path:
        image_name = Path(prediction.image_path).name
    else:
        image_name = ""
    
    labelme_dict = {
        "version": "5.5.0",
        "flags": {},
        "shapes": [],
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": int(img_height),
        "imageWidth": int(img_width)
    }

    # 检测框转换为LabelMe矩形
    for box in prediction.detection.boxes:
        x1, y1, x2, y2 = [float(v) for v in box.xyxy]
        labelme_dict["shapes"].append({
            "label": box.class_name,
            "points": [[x1, y1], [x2, y2]],
            "group_id": None,
            "description": "",
            "shape_type": "rectangle",
            "flags": {},
            "mask": None
        })

    # 分割结果转换为LabelMe多边形
    water_mask = prediction.segmentation.get_binary_mask()
    if np.any(water_mask):
        contours, _ = cv2.findContours(
            water_mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            if len(contour) < 3:
                continue  # 跳过无法构成多边形的轮廓

            contour = contour.squeeze(axis=1)
            if contour.ndim != 2 or contour.shape[0] < 3:
                continue

            points = [[float(x), float(y)] for x, y in contour]

            labelme_dict["shapes"].append({
                "label": "water",
                "points": points,
                "group_id": None,
                "description": "",
                "shape_type": "polygon",
                "flags": {},
                "mask": None
            })

    # 保存JSON
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(labelme_dict, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description="DraftFormer通用预测脚本")
    
    # 模型参数
    parser.add_argument("--config", required=True, help="配置文件路径")
    parser.add_argument("--weights", required=True, help="模型权重路径")
    
    # 输入输出参数
    parser.add_argument("--input", required=True, help="输入图片路径或目录")
    parser.add_argument("--output-dir", default="predictions", help="输出目录")
    
    # 输出选项
    parser.add_argument("--save-vis", action="store_true", help="保存可视化结果")
    parser.add_argument("--save-json", action="store_true", help="保存JSON结果")
    parser.add_argument("--no-labels", action="store_true", help="不显示标签")
    
    args = parser.parse_args()
    
    # ═══════════════════════════════════════════════════════
    # 1. 初始化预测器
    # ═══════════════════════════════════════════════════════
    print("🔧 正在初始化预测器...")
    predictor = DraftFormerPredictor(
        config_file=args.config,
        weights_path=args.weights,
    )
    
    # ═══════════════════════════════════════════════════════
    # 2. 准备输入图片列表
    # ═══════════════════════════════════════════════════════
    input_path = Path(args.input)
    
    if input_path.is_file():
        image_paths = [str(input_path)]
    elif input_path.is_dir():
        image_paths = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            image_paths.extend([str(p) for p in input_path.glob(ext)])
        image_paths.sort()
    else:
        raise ValueError(f"输入路径不存在: {input_path}")
    
    print(f"📂 找到 {len(image_paths)} 张图片")
    
    if len(image_paths) == 0:
        print("⚠️ 未找到图片文件")
        return
    
    # ═══════════════════════════════════════════════════════
    # 3. 批量预测
    # ═══════════════════════════════════════════════════════
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n🚀 开始预测...")
    
    for img_path in tqdm(image_paths, desc="预测进度"):
        try:
            # 预测
            prediction = predictor.predict(img_path)
            
            img_name = Path(img_path).stem
            
            # 保存可视化结果
            if args.save_vis:
                vis_path = output_dir / f"{img_name}.jpg"
                visualize_prediction(
                    img_path,
                    prediction,
                    vis_path,
                    show_labels=not args.no_labels
                )
            
            # 保存JSON结果
            if args.save_json:
                json_path = output_dir / f"{img_name}.json"
                save_prediction_json(prediction, json_path, original_image_path=img_path)
        
        except Exception as e:
            tqdm.write(f"⚠️ 处理失败: {img_path}, 错误: {e}")
            continue
    
    # ═══════════════════════════════════════════════════════
    # 4. 输出统计信息
    # ═══════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("✅ 预测完成！")
    print("="*60)
    print(f"📂 输出目录: {output_dir.absolute()}")
    
    if args.save_vis:
        print(f"🖼️  可视化结果: *_visualization.jpg")
    if args.save_json:
        print(f"📄 JSON结果: *_result.json")
    
    print("="*60)


if __name__ == "__main__":
    main()
