# Copyright (c) 2024
# ShipDETR 数据处理模块

from .register_datasets import (
    register_ship_component_dataset,
    SHIP_COMPONENT_CATEGORIES,
    SHIP_COMPONENT_CLASS_NAMES,
)
from .dataset_mapper import ShipComponentDatasetMapper

__all__ = [
    "register_ship_component_dataset",
    "SHIP_COMPONENT_CATEGORIES",
    "SHIP_COMPONENT_CLASS_NAMES",
    "ShipComponentDatasetMapper",
]
