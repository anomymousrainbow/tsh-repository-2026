# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Cross-soundscape event index for fast class-conditioned sampling.

Given a list of :class:`AudioSoundscapeRecord` (one ``(context, split)`` cell),
build O(1) lookups for:

- soundscapes containing a given class (positive existence pool)
- soundscapes that *acoustically* exclude a given class — the class appears
  in the JAMS ``excluded_classes`` sandbox, so it is guaranteed absent
  (negative existence pool)
- per-class flat list of ``(soundscape_idx, event_jams_index)`` pairs
- per-soundscape per-class event lists (alias of
  ``AudioSoundscapeRecord.events_by_label`` for callers that already
  hold the index)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from src.datasets.audio_haystack.core.data_structures import AudioSoundscapeRecord


@dataclass
class AudioEventIndex:
    soundscapes_with_label: Dict[str, List[str]] = field(default_factory=dict)
    soundscapes_excluding_label: Dict[str, List[str]] = field(default_factory=dict)
    events_by_label: Dict[str, List[Tuple[str, int]]] = field(default_factory=dict)
    by_idx: Dict[str, AudioSoundscapeRecord] = field(default_factory=dict)

    @classmethod
    def build(cls, soundscapes: List[AudioSoundscapeRecord]) -> "AudioEventIndex":
        with_label: Dict[str, List[str]] = defaultdict(list)
        excluding: Dict[str, List[str]] = defaultdict(list)
        by_label: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        by_idx: Dict[str, AudioSoundscapeRecord] = {}

        for s in soundscapes:
            by_idx[s.idx] = s
            seen_labels = set()
            for ev in s.events:
                seen_labels.add(ev.label)
                by_label[ev.label].append((s.idx, ev.jams_index))
            for lab in seen_labels:
                with_label[lab].append(s.idx)
            for lab in s.excluded_classes:
                excluding[lab].append(s.idx)

        return cls(
            soundscapes_with_label=dict(with_label),
            soundscapes_excluding_label=dict(excluding),
            events_by_label=dict(by_label),
            by_idx=by_idx,
        )

    def n_with(self, label: str) -> int:
        return len(self.soundscapes_with_label.get(label, []))

    def n_excluding(self, label: str) -> int:
        return len(self.soundscapes_excluding_label.get(label, []))

    def labels_emitted(self) -> List[str]:
        return sorted(self.soundscapes_with_label.keys())

    def labels_excluded_anywhere(self) -> List[str]:
        return sorted(self.soundscapes_excluding_label.keys())


__all__ = ["AudioEventIndex"]
