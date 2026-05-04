# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0
"""DeepFusion building blocks — re-exports from src.components."""

from src.components.alignment import AlignmentProjector
from src.components.cross_attention import SteerableCrossAttention
from src.components.fusion_layer import FusionLayerWrapper as DeepFusionLayer
from src.components.multi_scale_pooling import MultiScalePooling

__all__ = [
    "AlignmentProjector",
    "DeepFusionLayer",
    "MultiScalePooling",
    "SteerableCrossAttention",
]
