# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Ordering: "Did the first {A} occur before the first {B}?" → boolean."""

from __future__ import annotations

import numpy as np

from src.datasets.audio_haystack.core.data_structures import (
    AudioGeneratedSample,
    AudioSoundscapeRecord,
)
from src.datasets.audio_haystack.tasks.base_task import AudioBaseTaskGenerator


class AudioOrderingTaskGenerator(AudioBaseTaskGenerator):

    @property
    def task_name(self) -> str:
        return "ordering"

    @property
    def answer_type(self) -> str:
        return "boolean"

    def _generate(
        self,
        soundscape: AudioSoundscapeRecord,
        rng: np.random.Generator,
        sample_seed: int,
    ) -> AudioGeneratedSample:
        labels = list(soundscape.emitted_labels)
        if len(labels) < 2:
            return self._create_invalid_sample(
                sample_seed,
                notes=f"Need ≥2 distinct labels, have {len(labels)}",
                soundscape=soundscape,
            )

        a_idx = int(rng.integers(0, len(labels)))
        class_a = labels[a_idx]
        b_choices = [l for l in labels if l != class_a]
        class_b = b_choices[int(rng.integers(0, len(b_choices)))]

        events = soundscape.events
        first_a = next(ev for ev in events if ev.label == class_a)
        first_b = next(ev for ev in events if ev.label == class_b)

        a_before_b = first_a.event_time < first_b.event_time

        question, answer = self.template_bank.sample(
            task="ordering",
            rng=rng,
            class_a=class_a,
            class_b=class_b,
            answer=a_before_b,
        )
        return self._build_sample(
            soundscape=soundscape,
            question=question,
            answer=answer,
            answer_value="true" if a_before_b else "false",
            sample_seed=sample_seed,
            target_label=class_a,
            target_event_indices=[first_a.jams_index, first_b.jams_index],
            metadata={
                "class_a": class_a,
                "class_b": class_b,
                "a_first_time": float(first_a.event_time),
                "b_first_time": float(first_b.event_time),
            },
        )


__all__ = ["AudioOrderingTaskGenerator"]
