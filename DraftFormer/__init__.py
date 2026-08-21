# ------------------------------------------------------------------------
# DraftFormer: Ship Draft Reading Multi-task Model
# A Detectron2-based multi-task learning framework for ship draft depth estimation
# Supports: Object Detection, Semantic Segmentation, and Depth Estimation
# Copyright (c) 2024-2025. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
# Author: ZBY
# ------------------------------------------------------------------------
from . import data  # register all new datasets
from . import modeling

# config
from .config import add_draftformer_config

# models
from .draftformer import DraftFormer
# from .data.datasets_detr import coco

# evaluation
from .evaluation.instance_evaluation import InstanceSegEvaluator
# util
from .utils import box_ops, misc, utils
