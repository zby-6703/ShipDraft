# -*- coding: utf-8 -*-
# ------------------------------------------------------------------------
# DraftFormer Configuration
# Copyright (c) 2024-2025. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
# ------------------------------------------------------------------------
from detectron2.config import CfgNode as CN


def add_draftformer_config(cfg):
    """
    Add config for DraftFormer multi-task model.

    配置结构:
      1. INPUT  — 数据增强与输入预处理
      2. SOLVER — 优化器与学习率
      3. RESNETS — ResNet 骨干网络基础参数
      4. HYBRIDBACKBONE — Hybrid ResNet-Mamba/Transformer 骨干网络
      5. SWIN — Swin Transformer 骨干网络
      6. VMAMBA — VMamba 骨干网络
      7. SEM_SEG_HEAD — Pixel Decoder / Encoder 配置
      8. DraftFormer — Transformer Decoder + Loss + 推理
    """

    # ================================================================== #
    #                        1. INPUT 数据配置                            #
    # ================================================================== #
    cfg.INPUT.DATASET_MAPPER_NAME = "DraftFormer_semantic"  # 数据集映射器名称
    cfg.INPUT.COLOR_AUG_SSD = False                         # 是否启用 SSD 风格颜色增强
    cfg.INPUT.CROP.SINGLE_CATEGORY_MAX_AREA = 1.0           # 裁剪时单类别最大面积占比
    cfg.INPUT.SIZE_DIVISIBILITY = -1                        # 图像补齐的整除因子 (-1 表示不启用)
    # Large-Scale Jittering (LSJ) 增强
    cfg.INPUT.IMAGE_SIZE = 1024   # 训练输入图像尺寸
    cfg.INPUT.MIN_SCALE = 0.1     # LSJ 最小缩放比例
    cfg.INPUT.MAX_SCALE = 2.0     # LSJ 最大缩放比例

    # ================================================================== #
    #                        1.1 DATASETS 数据路径                        #
    # ================================================================== #
    if not hasattr(cfg, "DATASETS"):
      cfg.DATASETS = CN()
    cfg.DATASETS.SHIP_MULTITASK = CN()
    cfg.DATASETS.SHIP_MULTITASK.ROOT = ""

    # ================================================================== #
    #                        2. SOLVER 优化器配置                         #
    # ================================================================== #
    cfg.SOLVER.WEIGHT_DECAY_EMBED = 0.0     # Embedding 层权重衰减
    cfg.SOLVER.OPTIMIZER = "ADAMW"          # 优化器类型
    cfg.SOLVER.BACKBONE_MULTIPLIER = 0.1    # 骨干网络学习率乘数

    # ================================================================== #
    #                     3. RESNETS 骨干网络基础参数                      #
    #  供 HybridBackbone v2 及 detectron2 标准 ResNet 使用               #
    # ================================================================== #
    if not hasattr(cfg.MODEL, 'RESNETS'):
        cfg.MODEL.RESNETS = CN()
    cfg.MODEL.RESNETS.NORM = "FrozenBN"                 # 归一化层类型
    cfg.MODEL.RESNETS.STEM_OUT_CHANNELS = 64            # Stem 输出通道数
    cfg.MODEL.RESNETS.NUM_GROUPS = 1                    # ResNeXt 分组数 (1 = 标准 ResNet)
    cfg.MODEL.RESNETS.WIDTH_PER_GROUP = 64              # 每组通道宽度
    cfg.MODEL.RESNETS.STRIDE_IN_1X1 = False             # 1x1 卷积是否使用 stride (Caffe 风格)
    cfg.MODEL.RESNETS.RES2_OUT_CHANNELS = 256           # res2 stage 输出通道数
    cfg.MODEL.RESNETS.OUT_FEATURES = ["res2", "res3", "res4", "res5"]  # 输出特征层

    # ================================================================== #
    #               4. HYBRIDBACKBONE v1 混合骨干网络配置                     #
    #  基于 ResNet-50，在指定 Bottleneck 之后添加 MambaBlock / TransformerBlock #
    # ================================================================== #
    cfg.MODEL.HYBRIDBACKBONE = CN()

    # --- MambaBlock 插入位置 ---
    cfg.MODEL.HYBRIDBACKBONE.MAMBABLOCK_RES2 = []       # res2 (3 blocks): 在哪些 block 后加 MambaBlock
    cfg.MODEL.HYBRIDBACKBONE.MAMBABLOCK_RES3 = [3]      # res3 (4 blocks): 最后一个 block 后
    cfg.MODEL.HYBRIDBACKBONE.MAMBABLOCK_RES4 = [5]      # res4 (6 blocks): 最后一个 block 后
    cfg.MODEL.HYBRIDBACKBONE.MAMBABLOCK_RES5 = []       # res5 (3 blocks)

    # --- TransformerBlock 插入位置 ---
    cfg.MODEL.HYBRIDBACKBONE.TRANSFORMERBLOCK_RES2 = []
    cfg.MODEL.HYBRIDBACKBONE.TRANSFORMERBLOCK_RES3 = []
    cfg.MODEL.HYBRIDBACKBONE.TRANSFORMERBLOCK_RES4 = []
    cfg.MODEL.HYBRIDBACKBONE.TRANSFORMERBLOCK_RES5 = []

    # --- MambaBlock 超参数 ---
    cfg.MODEL.HYBRIDBACKBONE.MAMBA_HIDDEN_DIM = 256          # 隐藏维度 (固定值,避免参数量随通道数平方增长)
    cfg.MODEL.HYBRIDBACKBONE.MAMBA_D_STATE = 16              # SS2D 状态空间维度
    cfg.MODEL.HYBRIDBACKBONE.MAMBA_SSM_RATIO = 1.0           # SS2D 扩展比例
    cfg.MODEL.HYBRIDBACKBONE.MAMBA_SS2D_FORWARD_TYPE = "v2"  # SS2D 版本: "v0"/"v2"/"m0" 等
    cfg.MODEL.HYBRIDBACKBONE.MAMBA_DROP_PATH = 0.1           # DropPath 概率

    # --- TransformerBlock 超参数 ---
    cfg.MODEL.HYBRIDBACKBONE.TRANSFORMER_NHEAD = 8                 # 注意力头数
    cfg.MODEL.HYBRIDBACKBONE.TRANSFORMER_DIM_FEEDFORWARD = 1024    # FFN 维度
    cfg.MODEL.HYBRIDBACKBONE.TRANSFORMER_DROPOUT = 0.0             # Dropout 概率
    cfg.MODEL.HYBRIDBACKBONE.TRANSFORMER_ACT = "gelu"              # 激活函数
    cfg.MODEL.HYBRIDBACKBONE.TRANSFORMER_PE_TEMPERATURE = 10000.0  # 位置编码温度
    cfg.MODEL.HYBRIDBACKBONE.TRANSFORMER_NUM_LAYERS = 1            # 每个位置的 Transformer 层数

    # --- 高效 TransformerBlock (RT-DETR 风格) ---
    cfg.MODEL.HYBRIDBACKBONE.USE_EFFICIENT_TRANSFORMER = False  # 启用降维 Transformer (参数量减少约 11x)
    cfg.MODEL.HYBRIDBACKBONE.TRANSFORMER_HIDDEN_DIM = 256       # 降维目标维度

    # ================================================================== #
    #                  5. SWIN Transformer 骨干网络                       #
    # ================================================================== #
    cfg.MODEL.SWIN = CN()
    cfg.MODEL.SWIN.PRETRAIN_IMG_SIZE = 224              # 预训练图像尺寸
    cfg.MODEL.SWIN.PATCH_SIZE = 4                       # Patch 大小
    cfg.MODEL.SWIN.EMBED_DIM = 96                       # 嵌入维度
    cfg.MODEL.SWIN.DEPTHS = [2, 2, 6, 2]                # 各 stage 层数
    cfg.MODEL.SWIN.NUM_HEADS = [3, 6, 12, 24]           # 各 stage 注意力头数
    cfg.MODEL.SWIN.WINDOW_SIZE = 7                      # 窗口大小
    cfg.MODEL.SWIN.MLP_RATIO = 4.0                      # MLP 扩展比例
    cfg.MODEL.SWIN.QKV_BIAS = True                      # QKV 是否使用偏置
    cfg.MODEL.SWIN.QK_SCALE = None                      # QK 缩放因子 (None=自动)
    cfg.MODEL.SWIN.DROP_RATE = 0.0                      # Dropout 概率
    cfg.MODEL.SWIN.ATTN_DROP_RATE = 0.0                 # 注意力 Dropout 概率
    cfg.MODEL.SWIN.DROP_PATH_RATE = 0.3                 # DropPath 概率
    cfg.MODEL.SWIN.APE = False                          # 是否使用绝对位置编码
    cfg.MODEL.SWIN.PATCH_NORM = True                    # Patch Embedding 后是否归一化
    cfg.MODEL.SWIN.OUT_FEATURES = ["res2", "res3", "res4", "res5"]  # 输出特征层
    cfg.MODEL.SWIN.USE_CHECKPOINT = False               # 是否使用梯度检查点节省显存

    # ================================================================== #
    #                     6. VMAMBA 骨干网络                              #
    # ================================================================== #
    cfg.MODEL.VMAMBA = CN()
    cfg.MODEL.VMAMBA.DEPTHS = [2, 2, 9, 2]              # 各 stage 层数 (默认 VMamba-Tiny)
    cfg.MODEL.VMAMBA.DIMS = [96, 192, 384, 768]         # 各 stage 通道数
    cfg.MODEL.VMAMBA.DROP_PATH_RATE = 0.2               # DropPath 概率
    cfg.MODEL.VMAMBA.PATCH_SIZE = 4                     # Patch 大小
    cfg.MODEL.VMAMBA.IN_CHANS = 3                       # 输入通道数
    cfg.MODEL.VMAMBA.PRETRAINED = ""                    # 预训练权重路径 (空=不加载)

    # ================================================================== #
    #               7. SEM_SEG_HEAD — Pixel Decoder 配置                  #
    # ================================================================== #
    cfg.MODEL.SEM_SEG_HEAD.MASK_DIM = 256               # Mask 特征维度
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES_SEG = 1          # 分割任务类别数 (如水体分割=1)
    cfg.MODEL.SEM_SEG_HEAD.PIXEL_DECODER_NAME = "DeformableEncoder"  # Pixel Decoder 类型
    cfg.MODEL.SEM_SEG_HEAD.TRANSFORMER_ENC_LAYERS = 0   # Pixel Decoder 中 Transformer 编码器层数
    cfg.MODEL.SEM_SEG_HEAD.DIM_FEEDFORWARD = 1024       # Encoder FFN 维度
    cfg.MODEL.SEM_SEG_HEAD.NUM_FEATURE_LEVELS = 3       # 多尺度可变形注意力的特征层数
    cfg.MODEL.SEM_SEG_HEAD.TOTAL_NUM_FEATURE_LEVELS = 4 # 总特征层数 (含额外生成的层)
    cfg.MODEL.SEM_SEG_HEAD.FEATURE_ORDER = 'high2low'   # 特征排序: 'low2high' / 'high2low'
    cfg.MODEL.SEM_SEG_HEAD.DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES = ["res3", "res4", "res5"]  # Encoder 输入特征层

    # --- Hybrid Encoder  ---
    cfg.MODEL.SEM_SEG_HEAD.HYBRID_ENCODER = CN()
    cfg.MODEL.SEM_SEG_HEAD.HYBRID_ENCODER.USE_ENCODER_IDX = [2]      # 在哪些尺度使用 self-attn ([2]=stride32)
    cfg.MODEL.SEM_SEG_HEAD.HYBRID_ENCODER.PE_TEMPERATURE = 10000.0   # 位置编码温度
    cfg.MODEL.SEM_SEG_HEAD.HYBRID_ENCODER.EXPANSION = 1.0            # CSPRepLayer 通道扩展比例
    cfg.MODEL.SEM_SEG_HEAD.HYBRID_ENCODER.DEPTH_MULT = 1.0           # CSPRepLayer 深度乘数
    cfg.MODEL.SEM_SEG_HEAD.HYBRID_ENCODER.ACT = "silu"               # CCFF 激活函数
    cfg.MODEL.SEM_SEG_HEAD.HYBRID_ENCODER.ENC_ACT = "gelu"           # Encoder 激活函数

    # ================================================================== #
    #              8. DraftFormer — Transformer Decoder 总配置            #
    # ================================================================== #
    cfg.MODEL.DraftFormer = CN()

    # ---- 8.1 Decoder 架构 ----
    cfg.MODEL.DraftFormer.TRANSFORMER_DECODER_NAME = "DraftFormerDecoder"  # Decoder 类型
    cfg.MODEL.DraftFormer.HIDDEN_DIM = 256          # Transformer 隐藏维度
    cfg.MODEL.DraftFormer.NHEADS = 8                # 多头注意力头数
    cfg.MODEL.DraftFormer.DIM_FEEDFORWARD = 2048    # FFN 维度
    cfg.MODEL.DraftFormer.ENC_LAYERS = 0            # Encoder 层数 (用于 Decoder 内部 Encoder, 0=不使用)
    cfg.MODEL.DraftFormer.DEC_LAYERS = 6            # Decoder 层数
    cfg.MODEL.DraftFormer.PRE_NORM = False           # 是否使用 Pre-LayerNorm
    cfg.MODEL.DraftFormer.DROPOUT = 0.1             # Dropout 概率 (同时用于 Pixel Decoder)
    cfg.MODEL.DraftFormer.ENFORCE_INPUT_PROJ = False # 是否强制添加输入投影层
    cfg.MODEL.DraftFormer.INITIAL_PRED = True       # 是否在第一层 Decoder 之前进行初始预测
    cfg.MODEL.DraftFormer.LEARN_TGT = False         # 是否使用可学习的目标嵌入
    cfg.MODEL.DraftFormer.TWO_STAGE = True          # 是否使用两阶段 (Encoder 输出作为初始 Query)
    cfg.MODEL.DraftFormer.INITIALIZE_BOX_TYPE = 'no'  # Box 初始化方式: 'no'/'bitmask'/'mask2box'
    cfg.MODEL.DraftFormer.SIZE_DIVISIBILITY = 32    # 图像尺寸对齐因子

    # ---- 8.2 Query 配置 ----
    cfg.MODEL.DraftFormer.NUM_OBJECT_QUERIES = 100  # 总 Query 数量
    cfg.MODEL.DraftFormer.NUM_DETECTION_QUERIES = 80  # 分配给检测任务的 Query 数量, 剩余用于分割

    # ---- 8.3 Loss 权重 ----
    cfg.MODEL.DraftFormer.DEEP_SUPERVISION = True   # 是否对每层 Decoder 输出计算 Loss
    cfg.MODEL.DraftFormer.NO_OBJECT_WEIGHT = 0.1    # 无目标类 (eos) 的分类 Loss 权重
    cfg.MODEL.DraftFormer.CLASS_WEIGHT = 4.0        # 分类 Loss 权重
    cfg.MODEL.DraftFormer.DICE_WEIGHT = 5.0         # Dice Loss 权重
    cfg.MODEL.DraftFormer.MASK_WEIGHT = 5.0         # Mask BCE Loss 权重
    cfg.MODEL.DraftFormer.BOX_WEIGHT = 5.0          # L1 Box Loss 权重
    cfg.MODEL.DraftFormer.GIOU_WEIGHT = 2.0         # GIoU Loss 权重
    cfg.MODEL.DraftFormer.BOX_LOSS = True           # 是否启用 Box Loss
    cfg.MODEL.DraftFormer.SEMANTIC_CE_LOSS = False   # 语义分割是否使用 Cross-Entropy Loss

    # ---- 8.4 匈牙利匹配代价权重 ----
    cfg.MODEL.DraftFormer.COST_CLASS_WEIGHT = 4.0   # 匹配时分类代价权重
    cfg.MODEL.DraftFormer.COST_DICE_WEIGHT = 5.0    # 匹配时 Dice 代价权重
    cfg.MODEL.DraftFormer.COST_MASK_WEIGHT = 5.0    # 匹配时 Mask 代价权重
    cfg.MODEL.DraftFormer.COST_BOX_WEIGHT = 5.0     # 匹配时 Box 代价权重
    cfg.MODEL.DraftFormer.COST_GIOU_WEIGHT = 2.0    # 匹配时 GIoU 代价权重

    # ---- 8.5 PointRend 掩码采样 ----
    cfg.MODEL.DraftFormer.TRAIN_NUM_POINTS = 112 * 112  # 训练时采样点数
    cfg.MODEL.DraftFormer.OVERSAMPLE_RATIO = 3.0        # 过采样倍率 (参数 k)
    cfg.MODEL.DraftFormer.IMPORTANCE_SAMPLE_RATIO = 0.75 # 重要性采样比例 (参数 beta)

    # ---- 8.6 多任务动态平衡器 ----
    cfg.MODEL.DraftFormer.TASK_BALANCER = CN()
    cfg.MODEL.DraftFormer.TASK_BALANCER.ENABLED = False           # 是否启用
    cfg.MODEL.DraftFormer.TASK_BALANCER.METHOD = "uncertainty"    # 平衡方法
    cfg.MODEL.DraftFormer.TASK_BALANCER.INITIAL_LOG_VAR = 0.0    # 初始不确定度对数方差
    cfg.MODEL.DraftFormer.TASK_BALANCER.ALPHA = 1.5              # 平衡系数
    cfg.MODEL.DraftFormer.TASK_BALANCER.UPDATE_FREQUENCY = 10    # 权重更新频率 (iter)
    cfg.MODEL.DraftFormer.TASK_BALANCER.INITIAL_WEIGHT = 1.0     # 初始权重
    cfg.MODEL.DraftFormer.TASK_BALANCER.TEMPERATURE = 2.0        # Softmax 温度
    cfg.MODEL.DraftFormer.TASK_BALANCER.WINDOW_SIZE = 20         # 滑动窗口大小

    # ---- 8.7 Denoising 训练 (DraftFormerDecoder_v2 使用) ----
    cfg.MODEL.DraftFormer.NUM_DENOISING = 100         # 去噪 Query 数量 (0=禁用)
    cfg.MODEL.DraftFormer.LABEL_NOISE_RATIO = 0.5     # 标签噪声比例
    cfg.MODEL.DraftFormer.BOX_NOISE_SCALE = 1.0       # Box 扰动幅度
    cfg.MODEL.DraftFormer.LEARN_QUERY_CONTENT = False  # 是否学习 Query 内容嵌入
    cfg.MODEL.DraftFormer.QUERY_SELECT_METHOD = "default"  # Query 选择方法: "default"/"one2many"/"agnostic"
    cfg.MODEL.DraftFormer.EVAL_IDX = -1               # 推理时使用的 Decoder 层索引 (-1=最后一层)

    # ---- 8.8 多尺度可变形注意力采样点 ----
    cfg.MODEL.DraftFormer.DEC_N_POINTS = 4            # 每层统一采样点数
    cfg.MODEL.DraftFormer.DEC_N_POINTS_LIST = []      # 每层独立采样点数, 如 [8,6,4,2]; 空=使用统一值

    # ---- 8.9 双解码器配置 (DraftFormerDecoder_v3) ----
    cfg.MODEL.DraftFormer.V3_SHARE_INPUT_PROJ = False  # 检测/分割解码器是否共享输入投影
    cfg.MODEL.DraftFormer.V3_DEC_LAYERS_SEG = None    # 分割解码器独立层数 (None=与检测相同)

    # ---- 8.10 推理配置 ----
    cfg.MODEL.DraftFormer.TEST = CN()
    cfg.MODEL.DraftFormer.TEST.TEST_FOUCUS_ON_BOX = False  # 推理时是否侧重检测框
    cfg.MODEL.DraftFormer.TEST.SEMANTIC_ON = True           # 启用语义分割推理
    cfg.MODEL.DraftFormer.TEST.INSTANCE_ON = False          # 启用实例分割推理
    cfg.MODEL.DraftFormer.TEST.OBJECT_MASK_THRESHOLD = 0.5  # 目标置信度阈值
    cfg.MODEL.DraftFormer.TEST.SEM_SEG_POSTPROCESSING_BEFORE_INFERENCE = False  # 推理前是否后处理语义分割
