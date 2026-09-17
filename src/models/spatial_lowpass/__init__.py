# ---------------------------------------------------------------------------
# VENDORED from the Spatial-Lowpass-Filter project.
#   origin : /home/minura/FYP/Workspace/Minura/Spatial-Lowpass-Filter/spatial_lowpass/__init__.py
#   copied : 2026-09-17  (source md5 1434309575e892dbd9c641b73939f882)
#
# The origin __init__ body is reproduced verbatim below. ONE addition is marked
# explicitly: the origin package does not re-export anything from adaptive.py
# (its callers import that module by path), and this port does need those
# symbols. Nothing else differs.
#
# NOT vendored, and why -- these are measurement-only modules with dependencies
# this repo's training env does not carry:
#   baseline.py   scipy + FFT reference filters (accuracy ceiling only)
#   metrics.py    skimage
#   transfer.py   white-noise transfer-function measurement
#   patterns.py   synthetic test patterns
#   adair_ref.py  a reference copy of AdaIR's FreModule, for comparison
# None of the four vendored modules imports any of them (checked by AST).
# ---------------------------------------------------------------------------
from .blend import AdjustableLowPass
from .pooling_pyramid import AdjustablePoolingLowPass, PoolingBranchLowPass
from .pyramid import DepthwiseGaussianBlur, SpatialLowPassPyramid

__all__ = [
    "DepthwiseGaussianBlur",
    "SpatialLowPassPyramid",
    "AdjustableLowPass",
    "PoolingBranchLowPass",
    "AdjustablePoolingLowPass",
]


# --- addition by the port: re-export the block itself -----------------------
from .adaptive import (
    ChannelGate,
    PoolingBranchMining,
    PyramidAdaptiveFrequencyBlock,
    SpatialGate,
    SpatialPyramidMining,
)
from .pooling_pyramid import pool_levels_for

__all__ += [
    "PyramidAdaptiveFrequencyBlock",
    "SpatialPyramidMining",
    "PoolingBranchMining",
    "SpatialGate",
    "ChannelGate",
    "pool_levels_for",
]
