"""Original grid reader for reproducible historical experiments."""
from shipdraft.reading import Reader as BaseReader
from .algorithm import StructureConstrainedVesselDraftDepthEstimation


class Reader(BaseReader):
    estimator_type = StructureConstrainedVesselDraftDepthEstimation
