# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Re-export the domain-agnostic TS-Haystack seed manager.

The audio pipeline does not need its own derivation logic — same
``master_seed → (task, ctx, split, idx) → rng`` policy applies.
"""

from src.datasets.ts_haystack.core.seed_manager import (
    ReproducibilityConfig,
    SeedManager,
)

__all__ = ["SeedManager", "ReproducibilityConfig"]
