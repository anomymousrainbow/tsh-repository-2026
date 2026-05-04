# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Antecedent: "Which event preceded the Nth {class}?" → category.

Picks a non-first event E whose immediately preceding event has a *different*
label and starts within ``antecedent_silence_threshold_s`` seconds of E's
start. The answer is always the previous event's class — ``"background"`` is
intentionally NOT a possible answer because the question phrasing
("Which event preceded X?") expects a class name back.
"""

from __future__ import annotations

import numpy as np

from src.datasets.audio_haystack.core.data_structures import (
    AudioGeneratedSample,
    AudioSoundscapeRecord,
)
from src.datasets.audio_haystack.tasks.base_task import AudioBaseTaskGenerator, _ordinal


_DEFAULT_SILENCE_THRESHOLD_S = 5.0


class AudioAntecedentTaskGenerator(AudioBaseTaskGenerator):

    @property
    def task_name(self) -> str:
        return "antecedent"

    @property
    def answer_type(self) -> str:
        return "category"

    def _silence_threshold(self) -> float:
        return float(
            self.task_specific.get(
                "antecedent_silence_threshold_s", _DEFAULT_SILENCE_THRESHOLD_S
            )
        )

    def _generate(
        self,
        soundscape: AudioSoundscapeRecord,
        rng: np.random.Generator,
        sample_seed: int,
    ) -> AudioGeneratedSample:
        events = soundscape.events
        if len(events) < 2:
            return self._create_invalid_sample(
                sample_seed,
                notes=f"Need ≥2 events, have {len(events)}",
                soundscape=soundscape,
            )

        # Candidate target events: previous event has a *different* label AND
        # starts within the silence threshold. Equivalent to "the most recent
        # foreground sound right before this one was X" — a question with a
        # real-class answer the LLM can recover from the timeline.
        threshold = self._silence_threshold()
        candidates: list[int] = []
        for i in range(1, len(events)):
            prev = events[i - 1]
            cur = events[i]
            if prev.label == cur.label:
                continue
            gap = cur.event_time - prev.event_end
            if gap < threshold:
                candidates.append(i)
        if not candidates:
            return self._create_invalid_sample(
                sample_seed,
                notes="No event with a distinct, in-threshold antecedent",
                soundscape=soundscape,
            )

        idx = candidates[int(rng.integers(0, len(candidates)))]
        target_ev = events[idx]
        prev_ev = events[idx - 1]
        gap = target_ev.event_time - prev_ev.event_end
        answer_label = prev_ev.label

        same_class_before = sum(
            1 for ev in events[:idx] if ev.label == target_ev.label
        )
        n = same_class_before + 1

        question, _ = self.template_bank.sample(
            task="antecedent",
            rng=rng,
            nth=_ordinal(n),
            **{"class": target_ev.label},
            answer=answer_label,
        )

        from src.datasets.audio_haystack.core.prompt_templates import pick_class_vocab
        display_answer = pick_class_vocab(answer_label, rng)

        return self._build_sample(
            soundscape=soundscape,
            question=question,
            answer=display_answer,
            answer_value=answer_label,
            sample_seed=sample_seed,
            target_label=target_ev.label,
            target_event_indices=[prev_ev.jams_index, target_ev.jams_index],
            metadata={
                "ordinal": int(n),
                "antecedent_label": answer_label,
                "gap_seconds": float(gap),
            },
        )


__all__ = ["AudioAntecedentTaskGenerator"]
