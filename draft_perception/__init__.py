"""Standalone PyTorch perception for vessel draft marks and water."""
from .model import (
    CLASS_NAMES, IMAGE_HW, INSTANCE_DEPTH, INSTANCE_HW, INSTANCE_NAMES, INSTANCE_QUERIES, WATER_ID,
    RFDETRSegNano, RFMultiTask,
)

__all__ = [
    "CLASS_NAMES", "IMAGE_HW", "INSTANCE_DEPTH", "INSTANCE_HW", "INSTANCE_NAMES", "INSTANCE_QUERIES", "WATER_ID",
    "RFDETRSegNano", "RFMultiTask",
]
