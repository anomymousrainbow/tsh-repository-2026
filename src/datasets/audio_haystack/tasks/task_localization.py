# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Localization: "When does the Nth {class} occur?" → time range."""

from __future__ import annotations

import numpy as np

from src.datasets.audio_haystack.core.data_structures import (
    AudioGeneratedSample,
    AudioSoundscapeRecord,
)
from src.datasets.audio_haystack.tasks.base_task import (
    AudioBaseTaskGenerator,
    _format_time_range,
    _ordinal,
)


class AudioLocalizationTaskGenerator(AudioBaseTaskGenerator):

    @property
    def task_name(self) -> str:
        return "localization"

    @property
    def answer_type(self) -> str:
        return "time_range"

    def _generate(
        self,
        soundscape: AudioSoundscapeRecord,
        rng: np.random.Generator,
        sample_seed: int,
    ) -> AudioGeneratedSample:
        if not soundscape.emitted_labels:
            return self._create_invalid_sample(
                sample_seed,
                notes="Soundscape has no foreground events",
                soundscape=soundscape,
            )
        target = soundscape.emitted_labels[
            int(rng.integers(0, len(soundscape.emitted_labels)))
        ]
        events = [ev for ev in soundscape.events if ev.label == target]
        if not events:
            return self._create_invalid_sample(
                sample_seed,
                notes=f"No events for label {target}",
                soundscape=soundscape,
            )

        n = int(rng.integers(1, len(events) + 1))
        ev = events[n - 1]

        answer_str = _format_time_range(ev.event_time, ev.event_end)
        question, answer = self.template_bank.sample(
            task="localization",
            rng=rng,
            nth=_ordinal(n),
            **{"class": target},
            answer=answer_str,
        )
        return self._build_sample(
            soundscape=soundscape,
            question=question,
            answer=answer,
            answer_value=answer_str,
            sample_seed=sample_seed,
            target_label=target,
            target_event_indices=[ev.jams_index],
            metadata={
                "ordinal": n,
                "event_time": float(ev.event_time),
                "event_duration": float(ev.event_duration),
            },
        )


__all__ = ["AudioLocalizationTaskGenerator"]
