# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Existence: "Does this recording contain {class}?" → boolean.

Balanced positive/negative draw via the Stage-1 controlled-exclusion hook.
Negatives come from soundscapes that *acoustically* exclude the target class
(class is in the JAMS ``excluded_classes`` sandbox), guaranteeing absence
even at 1 h contexts.
"""

from __future__ import annotations

import numpy as np

from src.datasets.audio_haystack.core.data_structures import (
    AudioGeneratedSample,
    AudioSoundscapeRecord,
)
from src.datasets.audio_haystack.loader import CLASS_NAMES
from src.datasets.audio_haystack.tasks.base_task import AudioBaseTaskGenerator


class AudioExistenceTaskGenerator(AudioBaseTaskGenerator):

    @property
    def task_name(self) -> str:
        return "existence"

    @property
    def answer_type(self) -> str:
        return "boolean"

    def _generate(
        self,
        soundscape: AudioSoundscapeRecord,
        rng: np.random.Generator,
        sample_seed: int,
    ) -> AudioGeneratedSample:
        target = CLASS_NAMES[int(rng.integers(0, len(CLASS_NAMES)))]
        is_positive = bool(rng.random() < 0.5)

        if is_positive:
            chosen = self.sampler.sample_with_label(target, rng)
            if chosen is None:
                chosen = self.sampler.sample_excluding_label(target, rng)
                if chosen is None:
                    return self._create_invalid_sample(
                        sample_seed,
                        notes=f"No pool for existence/{target}",
                        soundscape=soundscape,
                    )
                is_positive = False
        else:
            chosen = self.sampler.sample_excluding_label(target, rng)
            if chosen is None:
                chosen = self.sampler.sample_with_label(target, rng)
                if chosen is None:
                    return self._create_invalid_sample(
                        sample_seed,
                        notes=f"No pool for existence/{target}",
                        soundscape=soundscape,
                    )
                is_positive = True

        question, answer = self.template_bank.sample(
            task="existence",
            rng=rng,
            **{"class": target},
            answer=is_positive,
        )

        target_event_indices = (
            [ev.jams_index for ev in chosen.events if ev.label == target]
            if is_positive
            else []
        )

        return self._build_sample(
            soundscape=chosen,
            question=question,
            answer=answer,
            answer_value="true" if is_positive else "false",
            sample_seed=sample_seed,
            target_label=target,
            target_event_indices=target_event_indices or None,
            metadata={"is_positive": is_positive},
        )


__all__ = ["AudioExistenceTaskGenerator"]
