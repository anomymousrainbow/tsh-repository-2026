# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Multi-hop: "Most frequent class + how many times" → category (label, count).

Two reads composed into one answer: ``argmax(label_counts)`` and the count
itself. Rejects soundscapes whose most-frequent label is tied so the answer
is unambiguous.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from src.datasets.audio_haystack.core.data_structures import (
    AudioGeneratedSample,
    AudioSoundscapeRecord,
)
from src.datasets.audio_haystack.core.prompt_templates import pick_class_vocab
from src.datasets.audio_haystack.tasks.base_task import AudioBaseTaskGenerator


class AudioMultiHopTaskGenerator(AudioBaseTaskGenerator):

    @property
    def task_name(self) -> str:
        return "multi_hop"

    @property
    def answer_type(self) -> str:
        return "category"

    def _generate(
        self,
        soundscape: AudioSoundscapeRecord,
        rng: np.random.Generator,
        sample_seed: int,
    ) -> AudioGeneratedSample:
        if not soundscape.events:
            return self._create_invalid_sample(
                sample_seed,
                notes="No events for multi-hop",
                soundscape=soundscape,
            )
        counts = Counter(ev.label for ev in soundscape.events)
        top_count = max(counts.values())
        winners = [lab for lab, c in counts.items() if c == top_count]
        if len(winners) != 1:
            return self._create_invalid_sample(
                sample_seed,
                notes=f"Multi-hop tied: {winners}",
                soundscape=soundscape,
            )
        winner = winners[0]
        winner_phrase = pick_class_vocab(winner, rng)
        plural = "time" if top_count == 1 else "times"
        answer_str = f"{winner_phrase}, {top_count} {plural}"

        question, _ = self.template_bank.sample(
            task="multi_hop",
            rng=rng,
            answer=answer_str,
        )
        target_event_indices = [
            ev.jams_index for ev in soundscape.events if ev.label == winner
        ]
        return self._build_sample(
            soundscape=soundscape,
            question=question,
            answer=answer_str,
            answer_value=f"{winner}|{top_count}",
            sample_seed=sample_seed,
            target_label=winner,
            target_event_indices=target_event_indices,
            metadata={
                "most_frequent_label": winner,
                "count": int(top_count),
            },
        )


__all__ = ["AudioMultiHopTaskGenerator"]
