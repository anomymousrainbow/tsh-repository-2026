# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Anomaly localization: "When does the anomalous sound occur?" → time range.

Positive-only: draws exclusively from the anomaly pool. Each soundscape
contains exactly one anomaly event by construction, so the answer is
deterministic given the soundscape.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from src.datasets.audio_haystack.core.data_structures import (
    AudioGeneratedSample,
    AudioSoundscapeRecord,
)
from src.datasets.audio_haystack.tasks.base_task import (
    AudioBaseTaskGenerator,
    _format_time_range,
)


class AudioAnomalyLocalizationTaskGenerator(AudioBaseTaskGenerator):

    @property
    def task_name(self) -> str:
        return "anomaly_localization"

    @property
    def answer_type(self) -> str:
        return "time_range"

    @classmethod
    def supports_context_length(cls, context_length_s: Optional[float]) -> bool:
        return context_length_s is not None and context_length_s > 0

    def _pick_soundscape(self, rng: np.random.Generator) -> AudioSoundscapeRecord:
        if self.anomaly_sampler is None:
            raise ValueError(
                "anomaly_localization requires an anomaly_sampler "
                "(no anomaly pool configured)"
            )
        return self.anomaly_sampler.sample(rng)

    def _generate(
        self,
        soundscape: AudioSoundscapeRecord,
        rng: np.random.Generator,
        sample_seed: int,
    ) -> AudioGeneratedSample:
        if not soundscape.has_anomaly:
            return self._create_invalid_sample(
                sample_seed,
                notes="anomaly_localization drew a soundscape without an anomaly",
                soundscape=soundscape,
            )
        ev = soundscape.anomaly_events[0]
        answer_str = _format_time_range(ev.event_time, ev.event_end)
        question, answer = self.template_bank.sample(
            task="anomaly_localization",
            rng=rng,
            answer=answer_str,
        )
        return self._build_sample(
            soundscape=soundscape,
            question=question,
            answer=answer,
            answer_value=answer_str,
            sample_seed=sample_seed,
            target_label=ev.label,
            target_event_indices=None,  # see task_anomaly_detection.py note
            metadata={
                "anomaly_label": ev.label,
                "event_time": float(ev.event_time),
                "event_duration": float(ev.event_duration),
                "snr": float(ev.snr),
            },
        )


__all__ = ["AudioAnomalyLocalizationTaskGenerator"]
