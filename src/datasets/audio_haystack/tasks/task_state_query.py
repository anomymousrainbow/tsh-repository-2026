# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""State query: "Which sound event is heard at {timestamp}?" → category.

Picks an event uniformly and samples ``t`` inside its [event_time, event_end].
The answer is the highest-SNR foreground class active at ``t`` (could be a
different overlapping event). The answer is always a real foreground class —
``"background"`` is intentionally NOT a possible answer because the question
phrasing expects a class name back.
"""

from __future__ import annotations

import numpy as np

from src.datasets.audio_haystack.core.data_structures import (
    AudioGeneratedSample,
    AudioSoundscapeRecord,
)
from src.datasets.audio_haystack.core.prompt_templates import pick_class_vocab
from src.datasets.audio_haystack.tasks.base_task import (
    AudioBaseTaskGenerator,
    _seconds_to_timestamp,
)


class AudioStateQueryTaskGenerator(AudioBaseTaskGenerator):

    @property
    def task_name(self) -> str:
        return "state_query"

    @property
    def answer_type(self) -> str:
        return "category"

    def _generate(
        self,
        soundscape: AudioSoundscapeRecord,
        rng: np.random.Generator,
        sample_seed: int,
    ) -> AudioGeneratedSample:
        events = soundscape.events
        duration = float(soundscape.duration_seconds)

        if not events:
            return self._create_invalid_sample(
                sample_seed,
                notes="No foreground events to query",
                soundscape=soundscape,
            )

        ev = events[int(rng.integers(0, len(events)))]
        lo = float(ev.event_time)
        hi = float(min(ev.event_end, duration))
        chosen_t = float(rng.uniform(lo, max(hi, lo + 1e-3)))
        # Highest-SNR overlap wins (could be a different event when overlapping).
        covering = [e for e in events if e.event_time <= chosen_t < e.event_end]
        covering.sort(key=lambda e: e.snr, reverse=True)
        chosen_label = covering[0].label if covering else ev.label
        chosen_event_indices = [e.jams_index for e in covering]

        timestamp_str = _seconds_to_timestamp(chosen_t)
        display_answer = pick_class_vocab(chosen_label, rng)

        question, _ = self.template_bank.sample(
            task="state_query",
            rng=rng,
            timestamp=timestamp_str,
            answer=display_answer,
        )
        return self._build_sample(
            soundscape=soundscape,
            question=question,
            answer=display_answer,
            answer_value=chosen_label,
            sample_seed=sample_seed,
            target_label=chosen_label,
            target_event_indices=chosen_event_indices or None,
            metadata={
                "query_seconds": float(chosen_t),
                "label": chosen_label,
            },
        )


__all__ = ["AudioStateQueryTaskGenerator"]
