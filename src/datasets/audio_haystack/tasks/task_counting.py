# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Counting: "How many {class} events are present?" → integer.

Stratified across (zero, present) buckets to cover the answer 0:
  - 50%: pick a class from this soundscape's ``excluded_classes`` → answer 0.
  - 50%: pick from ``emitted_labels`` and report the natural count.

The bucket gets re-routed if the chosen side has no candidates.
"""

from __future__ import annotations

import numpy as np

from src.datasets.audio_haystack.core.data_structures import (
    AudioGeneratedSample,
    AudioSoundscapeRecord,
)
from src.datasets.audio_haystack.tasks.base_task import AudioBaseTaskGenerator


class AudioCountingTaskGenerator(AudioBaseTaskGenerator):

    @property
    def task_name(self) -> str:
        return "counting"

    @property
    def answer_type(self) -> str:
        return "integer"

    def _generate(
        self,
        soundscape: AudioSoundscapeRecord,
        rng: np.random.Generator,
        sample_seed: int,
    ) -> AudioGeneratedSample:
        emitted = list(soundscape.emitted_labels)
        excluded = list(soundscape.excluded_classes)

        want_zero = bool(rng.random() < 0.5)
        if want_zero:
            pool = excluded or emitted
        else:
            pool = emitted or excluded
        if not pool:
            return self._create_invalid_sample(
                sample_seed,
                notes="No labels available for counting",
                soundscape=soundscape,
            )
        target = pool[int(rng.integers(0, len(pool)))]
        events = [ev for ev in soundscape.events if ev.label == target]
        count = len(events)

        question, answer = self.template_bank.sample(
            task="counting",
            rng=rng,
            **{"class": target},
            answer=count,
        )
        return self._build_sample(
            soundscape=soundscape,
            question=question,
            answer=answer,
            answer_value=str(count),
            sample_seed=sample_seed,
            target_label=target,
            target_event_indices=[ev.jams_index for ev in events] or None,
            metadata={"count": int(count)},
        )


__all__ = ["AudioCountingTaskGenerator"]
