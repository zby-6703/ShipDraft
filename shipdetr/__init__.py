# Copyright (c) 2024
# ShipDETR: Ship Component Detection using DETR-like Architecture
# 
# 船舶部件检测模型 - 基于DETR架构
# 用于检测船名区域(name)和吃水刻度区域(waterlineArea)

from .config import add_shipdetr_config

__all__ = [
    "add_shipdetr_config",
]
