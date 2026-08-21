#!/usr/bin/env python
"""
ShipDETR 训练脚本 - 船舶部件检测

使用方法:
    # 训练
    python shipdetr/train_net.py \
        --config-file configs/shipdetr_ship_component.yaml \
        --num-gpus 1

    # 恢复训练
    python shipdetr/train_net.py \
        --config-file configs/shipdetr_ship_component.yaml \
        --num-gpus 1 \
        --resume

    # 仅评估
    python shipdetr/train_net.py \
        --config-file configs/shipdetr_ship_component.yaml \
        --num-gpus 1 \
        --eval-only \
        MODEL.WEIGHTS /path/to/checkpoint.pth
"""

import os
import sys
import logging
import warnings

# 抑制一些警告
warnings.filterwarnings("ignore", message=".*torch.cuda.amp.autocast.*", category=FutureWarning)

import torch
from detectron2.config import get_cfg
from detectron2.engine import DefaultTrainer, default_argument_parser, default_setup, launch
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.data import build_detection_test_loader, build_detection_train_loader
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.utils.logger import setup_logger

# 导入 ShipDETR 模块
from shipdetr.config import add_shipdetr_config
from shipdetr.data import register_ship_component_dataset, ShipComponentDatasetMapper
from shipdetr.modeling import ShipDETR  # 触发模型注册

logger = logging.getLogger("shipdetr")


class ShipDETRTrainer(DefaultTrainer):
    """
    ShipDETR 训练器
    
    特点：
    - 使用自定义数据映射器 (等比例缩放 + padding)
    - COCO 格式评估
    - 支持混合精度训练
    """
    
    @classmethod
    def build_train_loader(cls, cfg):
        """构建训练数据加载器"""
        mapper = ShipComponentDatasetMapper(
            is_train=True,
            image_format=cfg.INPUT.FORMAT,
            target_size_wh=tuple(cfg.INPUT.IMAGE_SIZE),
            pad_value=0,
        )
        return build_detection_train_loader(cfg, mapper=mapper)
    
    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        """构建测试数据加载器"""
        mapper = ShipComponentDatasetMapper(
            is_train=False,
            image_format=cfg.INPUT.FORMAT,
            target_size_wh=tuple(cfg.INPUT.IMAGE_SIZE),
            pad_value=0,
        )
        return build_detection_test_loader(cfg, dataset_name, mapper=mapper)
    
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        """构建评估器"""
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        return COCOEvaluator(dataset_name, output_dir=output_folder)
    
    @classmethod
    def build_optimizer(cls, cfg, model):
        """构建优化器"""
        # 分离 backbone 和其他部分的学习率
        params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            
            lr = cfg.SOLVER.BASE_LR
            weight_decay = cfg.SOLVER.WEIGHT_DECAY
            
            # Backbone 使用较小的学习率
            if "backbone" in name:
                lr = lr * 0.1
            
            # Bias 和 LayerNorm 不使用 weight decay
            if "bias" in name or "norm" in name.lower():
                weight_decay = 0.0
            
            params.append({
                "params": [param],
                "lr": lr,
                "weight_decay": weight_decay,
            })
        
        optimizer_type = cfg.SOLVER.get("OPTIMIZER", "SGD")
        
        if optimizer_type == "ADAMW":
            optimizer = torch.optim.AdamW(params, lr=cfg.SOLVER.BASE_LR)
        elif optimizer_type == "ADAM":
            optimizer = torch.optim.Adam(params, lr=cfg.SOLVER.BASE_LR)
        else:
            optimizer = torch.optim.SGD(
                params,
                lr=cfg.SOLVER.BASE_LR,
                momentum=cfg.SOLVER.MOMENTUM,
            )
        
        return optimizer


def setup_cfg(args):
    """
    设置配置
    """
    cfg = get_cfg()
    
    # 添加 ShipDETR 配置
    add_shipdetr_config(cfg)
    
    # 加载配置文件
    if args.config_file:
        cfg.merge_from_file(args.config_file)
    
    # 合并命令行参数
    cfg.merge_from_list(args.opts)
    
    # 设置默认值
    cfg.freeze()
    default_setup(cfg, args)
    
    return cfg


def main(args):
    """主函数"""
    cfg = setup_cfg(args)
    
    # 注册数据集
    data_root = cfg.DATASETS.SHIP_COMPONENT.ROOT
    register_ship_component_dataset(data_root)
    
    logger.info(f"Registered dataset from: {data_root}")
    logger.info(f"Train dataset: {cfg.DATASETS.TRAIN}")
    logger.info(f"Test dataset: {cfg.DATASETS.TEST}")
    
    # 仅评估模式
    if args.eval_only:
        model = ShipDETRTrainer.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )
        
        results = ShipDETRTrainer.test(cfg, model)
        return results
    
    # 训练
    trainer = ShipDETRTrainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    
    return trainer.train()


if __name__ == "__main__":
    args = default_argument_parser().parse_args()
    
    # 设置默认配置文件路径
    if args.config_file == "":
        project_root = os.path.dirname(os.path.dirname(__file__))
        args.config_file = os.path.join(
            project_root,
            "configs",
            "shipdetr_ship_component.yaml"
        )
    
    print(f"Command Line Args: {args}")
    
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )
