# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Comparison: "Which lasted longer — the first {A} or the first {B}?" → category.

Picks two distinct emitted classes, takes the *first* event of each, and
returns the class with the longer ``event_duration``. Rejects ties so the
answer is unambiguous.
"""

from __future__ import annotations

import numpy as np

from src.datasets.audio_haystack.core.data_structures import (
    AudioGeneratedSample,
    AudioSoundscapeRecord,
)
from src.datasets.audio_haystack.core.prompt_templates import pick_class_vocab
from src.datasets.audio_haystack.tasks.base_task import AudioBaseTaskGenerator


_TIE_TOLERANCE_S = 0.05


class AudioComparisonTaskGenerator(AudioBaseTaskGenerator):

    @property
    def task_name(self) -> str:
        return "comparison"

    @property
    def answer_type(self) -> str:
        return "category"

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

        # Pick a pair (a, b) such that |dur(first_a) - dur(first_b)| > tol.
        rng.shuffle(labels)
        chosen_pair: tuple[str, str] | None = None
        first_a = first_b = None
        for i in range(len(labels)):
            for j in range(len(labels)):
                if i == j:
                    continue
                la = labels[i]
                lb = labels[j]
                ev_a = next(ev for ev in soundscape.events if ev.label == la)
                ev_b = next(ev for ev in soundscape.events if ev.label == lb)
                if abs(ev_a.event_duration - ev_b.event_duration) > _TIE_TOLERANCE_S:
                    chosen_pair = (la, lb)
                    first_a, first_b = ev_a, ev_b
                    break
            if chosen_pair is not None:
                break

        if chosen_pair is None:
            return self._create_invalid_sample(
                sample_seed,
                notes="No (A, B) pair with distinct first-event durations",
                soundscape=soundscape,
            )

        class_a, class_b = chosen_pair
        winner = class_a if first_a.event_duration > first_b.event_duration else class_b
        winner_phrase = pick_class_vocab(winner, rng)

        question, _ = self.template_bank.sample(
            task="comparison",
            rng=rng,
            class_a=class_a,
            class_b=class_b,
            answer=winner_phrase,
        )
        return self._build_sample(
            soundscape=soundscape,
            question=question,
            answer=winner_phrase,
            answer_value=winner,
            sample_seed=sample_seed,
            target_label=winner,
            target_event_indices=[first_a.jams_index, first_b.jams_index],
            metadata={
                "class_a": class_a,
                "class_b": class_b,
                "a_duration": float(first_a.event_duration),
                "b_duration": float(first_b.event_duration),
            },
        )


__all__ = ["AudioComparisonTaskGenerator"]
