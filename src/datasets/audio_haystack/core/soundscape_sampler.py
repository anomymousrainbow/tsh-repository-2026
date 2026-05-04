# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Sample :class:`AudioSoundscapeRecord` objects from a (context, split) cell.

The sampler wraps an :class:`AudioEventIndex` and exposes the three draw
patterns the task generators need:

  * ``sample(rng)``                              — uniform.
  * ``sample_with_label(label, rng)``            — soundscape that emits ``label``.
  * ``sample_excluding_label(label, rng)``       — soundscape that *acoustically*
                                                   excludes ``label`` (label in
                                                   the JAMS ``excluded_classes``).
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from src.datasets.audio_haystack.core.data_structures import AudioSoundscapeRecord
from src.datasets.audio_haystack.core.event_indexer import AudioEventIndex


class SoundscapeSampler:
    def __init__(self, soundscapes: List[AudioSoundscapeRecord]):
        if not soundscapes:
            raise ValueError("SoundscapeSampler requires at least one soundscape")
        self.soundscapes = list(soundscapes)
        self.index = AudioEventIndex.build(self.soundscapes)
        self._all_idx: List[str] = sorted(self.index.by_idx.keys())

    # ------------------------------------------------------------------
    # Sampling primitives
    # ------------------------------------------------------------------
    def sample(self, rng: np.random.Generator) -> AudioSoundscapeRecord:
        i = int(rng.integers(0, len(self._all_idx)))
        return self.index.by_idx[self._all_idx[i]]

    def sample_with_label(
        self, label: str, rng: np.random.Generator
    ) -> Optional[AudioSoundscapeRecord]:
        pool = self.index.soundscapes_with_label.get(label, [])
        if not pool:
            return None
        i = int(rng.integers(0, len(pool)))
        return self.index.by_idx[pool[i]]

    def sample_excluding_label(
        self, label: str, rng: np.random.Generator
    ) -> Optional[AudioSoundscapeRecord]:
        pool = self.index.soundscapes_excluding_label.get(label, [])
        if not pool:
            return None
        i = int(rng.integers(0, len(pool)))
        return self.index.by_idx[pool[i]]

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------
    @property
    def n_soundscapes(self) -> int:
        return len(self._all_idx)

    def labels_emitted(self) -> List[str]:
        return self.index.labels_emitted()

    def labels_excluded_anywhere(self) -> List[str]:
        return self.index.labels_excluded_anywhere()


__all__ = ["SoundscapeSampler"]
