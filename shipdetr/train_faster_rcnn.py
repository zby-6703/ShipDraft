#!/usr/bin/env python3
"""
Faster R-CNN 训练脚本 - 用于与 ShipDETR 对比的 baseline
使用 Detectron2 标准训练流程

使用方法:
    # 训练
    python shipdetr/train_faster_rcnn.py \
        --config-file configs/faster_rcnn_ship_component.yaml \
        --num-gpus 1

    # 恢复训练
    python shipdetr/train_faster_rcnn.py \
        --config-file configs/faster_rcnn_ship_component.yaml \
        --num-gpus 1 \
        --resume

    # 仅评估
    python shipdetr/train_faster_rcnn.py \
        --config-file configs/faster_rcnn_ship_component.yaml \
        --num-gpus 1 \
        --eval-only \
        MODEL.WEIGHTS /path/to/checkpoint.pth
"""

import os
import sys
import logging
from typing import Dict, Any

import torch

import detectron2.utils.comm as comm
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog, build_detection_test_loader, build_detection_train_loader
from detectron2.engine import DefaultTrainer, default_argument_parser, default_setup, launch
from detectron2.evaluation import COCOEvaluator, verify_results
from detectron2.modeling import build_model

# 注册数据集
from shipdetr.data.register_datasets import register_ship_component_dataset

logger = logging.getLogger("detectron2.faster_rcnn")


class FasterRCNNTrainer(DefaultTrainer):
    """
    Faster R-CNN 训练器
    """
    
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        """构建评估器"""
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        return COCOEvaluator(dataset_name, output_dir=output_folder)
    
    @classmethod
    def build_train_loader(cls, cfg):
        """构建训练数据加载器"""
        return build_detection_train_loader(cfg)
    
    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        """构建测试数据加载器"""
        return build_detection_test_loader(cfg, dataset_name)


def setup(args):
    """
    设置配置
    """
    cfg = get_cfg()
    
    # 加载配置文件
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    
    # 自动检测 GPU
    if not torch.cuda.is_available():
        cfg.MODEL.DEVICE = "cpu"
        logger.warning("CUDA not available, using CPU")
    
    cfg.freeze()
    default_setup(cfg, args)
    
    return cfg


def main(args):
    """
    主函数
    """
    # 设置配置
    cfg = setup(args)

    data_root = getattr(cfg.DATASETS, "SHIP_COMPONENT", {}).ROOT if hasattr(cfg.DATASETS, "SHIP_COMPONENT") else ""
    if not data_root:
        raise ValueError(
            "cfg.DATASETS.SHIP_COMPONENT.ROOT is empty. "
            "Please set dataset root in config or via CLI opts: DATASETS.SHIP_COMPONENT.ROOT /path/to/my_detShipComponent"
        )

    # 注册数据集
    register_ship_component_dataset(data_root)
    
    # 打印一些基本信息
    logger.info(f"Training with config:")
    logger.info(f"  - Dataset: {cfg.DATASETS.TRAIN}")
    logger.info(f"  - Data root: {data_root}")
    logger.info(f"  - Batch size: {cfg.SOLVER.IMS_PER_BATCH}")
    logger.info(f"  - Learning rate: {cfg.SOLVER.BASE_LR}")
    logger.info(f"  - Max iterations: {cfg.SOLVER.MAX_ITER}")
    logger.info(f"  - Output dir: {cfg.OUTPUT_DIR}")
    
    # 验证数据集
    try:
        from detectron2.data import DatasetCatalog
        train_data = DatasetCatalog.get(cfg.DATASETS.TRAIN[0])
        logger.info(f"  - Train dataset size: {len(train_data)}")
        if len(train_data) > 0:
            sample = train_data[0]
            logger.info(f"  - Sample keys: {sample.keys()}")
            if 'annotations' in sample:
                logger.info(f"  - Sample annotations count: {len(sample['annotations'])}")
                if len(sample['annotations']) > 0:
                    logger.info(f"  - Sample annotation: {sample['annotations'][0]}")
    except Exception as e:
        logger.error(f"Error loading dataset: {e}")
        raise
    
    if args.eval_only:
        # 只评估
        model = FasterRCNNTrainer.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )
        res = FasterRCNNTrainer.test(cfg, model)
        if comm.is_main_process():
            verify_results(cfg, res)
        return res
    
    # 训练
    trainer = FasterRCNNTrainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


if __name__ == "__main__":
    parser = default_argument_parser()
    args = parser.parse_args()
    
    print("=" * 80)
    print("Faster R-CNN for Ship Component Detection")
    print("Baseline comparison with ShipDETR")
    print("=" * 80)
    print(f"Config file: {args.config_file}")
    print(f"Num GPUs: {args.num_gpus}")
    print("=" * 80)
    
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )
