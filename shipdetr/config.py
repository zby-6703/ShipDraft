# Copyright (c) 2024
# ShipDETR 配置参数定义

from detectron2.config import CfgNode as CN


def add_shipdetr_config(cfg):
    """
    为 ShipDETR 模型添加配置参数
    """
    # ============================================================================
    # ShipDETR 模型配置
    # ============================================================================
    cfg.MODEL.SHIPDETR = CN()
    
    # --------------------------------------------------------------------------
    # 基础配置
    # --------------------------------------------------------------------------
    cfg.MODEL.SHIPDETR.NUM_CLASSES = 2  # [name, waterlineArea]
    cfg.MODEL.SHIPDETR.HIDDEN_DIM = 256  # 隐藏层维度
    cfg.MODEL.SHIPDETR.NUM_QUERIES = 100  # Object Queries 数量
    
    # --------------------------------------------------------------------------
    # Backbone 配置 (使用 Detectron2 的 ResNet)
    # --------------------------------------------------------------------------
    cfg.MODEL.SHIPDETR.IN_FEATURES = ["res3", "res4", "res5"]  # 使用的 backbone 特征层
    
    # --------------------------------------------------------------------------
    # Hybrid Encoder (混合编码器) 配置
    # 架构: AIFI (在 S5 上的 Transformer) + CCFM (FPN + PAN 跨尺度融合)
    # --------------------------------------------------------------------------
    cfg.MODEL.SHIPDETR.ENCODER = CN()
    cfg.MODEL.SHIPDETR.ENCODER.IN_CHANNELS = [512, 1024, 2048]  # ResNet50 各层通道数 (res3, res4, res5)
    cfg.MODEL.SHIPDETR.ENCODER.NUM_ENCODER_LAYERS = 1  # AIFI Transformer 层数 (在 S5 上)
    cfg.MODEL.SHIPDETR.ENCODER.NHEADS = 8  # Transformer 注意力头数
    cfg.MODEL.SHIPDETR.ENCODER.DIM_FEEDFORWARD = 1024  # Transformer FFN 隐藏层维度
    cfg.MODEL.SHIPDETR.ENCODER.DROPOUT = 0.0  # Transformer Dropout 比例
    cfg.MODEL.SHIPDETR.ENCODER.NORM = "BN"  # 归一化类型: "BN", "GN"
    cfg.MODEL.SHIPDETR.ENCODER.WINDOW_SIZE = 8  # 窗口注意力大小 (当 S5 分辨率较大时使用)
    cfg.MODEL.SHIPDETR.ENCODER.NUM_CSP_BLOCKS = 3  # CCFM 中 CSPRepLayer 的 block 数量
    
    # --------------------------------------------------------------------------
    # Transformer Decoder (解码器) 配置
    # 支持 Query Selection 和 CDN 模式的 RT-DETR 风格解码器
    # --------------------------------------------------------------------------
    cfg.MODEL.SHIPDETR.DECODER = CN()
    cfg.MODEL.SHIPDETR.DECODER.NUM_DECODER_LAYERS = 6  # Decoder 层数
    cfg.MODEL.SHIPDETR.DECODER.NHEADS = 8  # 多头注意力头数
    cfg.MODEL.SHIPDETR.DECODER.DIM_FEEDFORWARD = 1024  # FFN 隐藏层维度
    cfg.MODEL.SHIPDETR.DECODER.DROPOUT = 0.0  # Dropout 比例
    cfg.MODEL.SHIPDETR.DECODER.NUM_FEATURE_LEVELS = 3  # 多尺度特征层数 (来自 Encoder)
    cfg.MODEL.SHIPDETR.DECODER.NUM_POINTS = 4  # 🔥 MSDeformableAttention 每个参考点采样点数
    cfg.MODEL.SHIPDETR.DECODER.RETURN_INTERMEDIATE = True  # 是否返回中间层结果 (用于辅助损失)
    
    # --------------------------------------------------------------------------
    # 检测头配置
    # --------------------------------------------------------------------------
    cfg.MODEL.SHIPDETR.HEAD = CN()
    cfg.MODEL.SHIPDETR.HEAD.NUM_REG_LAYERS = 3  # 回归头 MLP 层数
    cfg.MODEL.SHIPDETR.HEAD.NUM_CLS_LAYERS = 1  # 分类头 MLP 层数
    
    # --------------------------------------------------------------------------
    # 损失函数配置
    # --------------------------------------------------------------------------
    cfg.MODEL.SHIPDETR.LOSS = CN()
    cfg.MODEL.SHIPDETR.LOSS.CLASS_WEIGHT = 1.0  # 分类损失权重
    cfg.MODEL.SHIPDETR.LOSS.BBOX_WEIGHT = 5.0  # L1 回归损失权重
    cfg.MODEL.SHIPDETR.LOSS.GIOU_WEIGHT = 2.0  # GIoU 损失权重
    # 损失类型: "vfl" 对齐 RT-DETR (Varifocal Loss)
    cfg.MODEL.SHIPDETR.LOSS.TYPE = "vfl"
    cfg.MODEL.SHIPDETR.LOSS.ALPHA = 0.75
    cfg.MODEL.SHIPDETR.LOSS.GAMMA = 2.0
    cfg.MODEL.SHIPDETR.LOSS.AUX_LOSS = True  # 是否使用辅助损失
    
    # --------------------------------------------------------------------------
    # 匈牙利匹配配置
    # --------------------------------------------------------------------------
    cfg.MODEL.SHIPDETR.MATCHER = CN()
    cfg.MODEL.SHIPDETR.MATCHER.COST_CLASS = 2.0  # 分类匹配代价
    cfg.MODEL.SHIPDETR.MATCHER.COST_BBOX = 5.0  # L1 匹配代价
    cfg.MODEL.SHIPDETR.MATCHER.COST_GIOU = 2.0  # GIoU 匹配代价
    cfg.MODEL.SHIPDETR.MATCHER.DEBUG = False     # 是否打印匹配代价统计
    cfg.MODEL.SHIPDETR.MATCHER.DEBUG_INTERVAL = 200  # 打印间隔（步）
    
    # --------------------------------------------------------------------------
    # 推理配置
    # --------------------------------------------------------------------------
    cfg.MODEL.SHIPDETR.INFERENCE = CN()
    cfg.MODEL.SHIPDETR.INFERENCE.SCORE_THRESH = 0.1  # 置信度阈值 (降低以适应训练初期)
    cfg.MODEL.SHIPDETR.INFERENCE.TOPK = 100  # 保留 top-k 检测结果
    
    # --------------------------------------------------------------------------
    # Query Selection 配置 (RT-DETR 核心)
    # --------------------------------------------------------------------------
    cfg.MODEL.SHIPDETR.USE_QUERY_SELECTION = True  # 是否使用 Query Selection

    # --------------------------------------------------------------------------
    # Anchor 配置 (对齐 RT-DETR Query Selection)
    # --------------------------------------------------------------------------
    cfg.MODEL.SHIPDETR.ANCHOR = CN()
    cfg.MODEL.SHIPDETR.ANCHOR.GRID_SIZE = 0.05
    cfg.MODEL.SHIPDETR.ANCHOR.EPS = 1e-2
    
    # --------------------------------------------------------------------------
    # CDN (Contrastive Denoising) 配置
    # --------------------------------------------------------------------------
    cfg.MODEL.SHIPDETR.CDN = CN()
    cfg.MODEL.SHIPDETR.CDN.ENABLED = False  # 是否启用 CDN
    cfg.MODEL.SHIPDETR.CDN.NUM_DENOISING = 10  # 去噪查询数量
    cfg.MODEL.SHIPDETR.CDN.LABEL_NOISE_RATIO = 0.5  # 标签噪声比例 (0~1)
    cfg.MODEL.SHIPDETR.CDN.BOX_NOISE_SCALE = 1.0  # 边界框噪声缩放因子
    
    # ============================================================================
    # 输入配置 (覆盖默认值)
    # ============================================================================
    cfg.INPUT.IMAGE_SIZE = (1920, 1080)  # 目标图像尺寸 (W, H)
    
    # ============================================================================
    # 求解器扩展配置
    # ============================================================================
    cfg.SOLVER.OPTIMIZER = "ADAMW"  # 优化器类型: SGD, ADAM, ADAMW
    
    # ============================================================================
    # 数据集配置
    # ============================================================================
    cfg.DATASETS.SHIP_COMPONENT = CN()
    cfg.DATASETS.SHIP_COMPONENT.ROOT = ""
    cfg.DATASETS.SHIP_COMPONENT.TRAIN_SPLIT = "train"
    cfg.DATASETS.SHIP_COMPONENT.VAL_SPLIT = "val"
    cfg.DATASETS.SHIP_COMPONENT.TEST_SPLIT = "test"
