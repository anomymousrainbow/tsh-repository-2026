# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Anomaly detection: "Does this recording contain a non-urban sound?" → boolean.

Two-pool sampling: positives draw from the anomaly-only pool (where every
soundscape contains exactly one out-of-vocabulary event from
``glass_breaking`` or ``crying_baby``); negatives draw from the normal pool
(where the urban-9 vocabulary is the only foreground source). The
50/50 mix at QA time keeps the task balanced even though the underlying
pool sizes are skewed (negatives outnumber positives ~4:1 by design).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from src.datasets.audio_haystack.core.data_structures import (
    AudioGeneratedSample,
    AudioSoundscapeRecord,
)
from src.datasets.audio_haystack.tasks.base_task import AudioBaseTaskGenerator


class AudioAnomalyDetectionTaskGenerator(AudioBaseTaskGenerator):

    @property
    def task_name(self) -> str:
        return "anomaly_detection"

    @property
    def answer_type(self) -> str:
        return "boolean"

    @classmethod
    def supports_context_length(cls, context_length_s: Optional[float]) -> bool:
        return context_length_s is not None and context_length_s > 0

    # ------------------------------------------------------------------
    # Two-pool draw
    # ------------------------------------------------------------------
    def _pick_soundscape(self, rng: np.random.Generator) -> AudioSoundscapeRecord:
        """50/50 across (anomaly pool, normal pool).

        When the anomaly pool is empty (e.g. the user disabled it), fall
        back to negative-only sampling so the run still produces (degraded)
        QA pairs rather than crashing.
        """
        want_positive = bool(rng.random() < 0.5)
        if want_positive and self.anomaly_sampler is not None:
            return self.anomaly_sampler.sample(rng)
        return self.sampler.sample(rng)

    def _generate(
        self,
        soundscape: AudioSoundscapeRecord,
        rng: np.random.Generator,
        sample_seed: int,
    ) -> AudioGeneratedSample:
        is_positive = soundscape.has_anomaly
        question, answer = self.template_bank.sample(
            task="anomaly_detection",
            rng=rng,
            answer=is_positive,
        )
        # No specific class is named in the question (the task is about the
        # *open-vocabulary* notion of anomaly), so target_label stays None
        # for negatives. For positives we surface the actual anomaly class
        # to help downstream auditing without leaking into the question.
        target_label = (
            soundscape.anomaly_events[0].label if is_positive else None
        )
        anomaly_jams_indices = None
        if is_positive:
            # Anomaly events are not stored with `jams_index` (we surface them
            # via the sandbox, not the JAMS event list). Emit None — the
            # verifier round-trips against `sandbox.anomalies` directly.
            anomaly_jams_indices = None

        return self._build_sample(
            soundscape=soundscape,
            question=question,
            answer=answer,
            answer_value="true" if is_positive else "false",
            sample_seed=sample_seed,
            target_label=target_label,
            target_event_indices=anomaly_jams_indices,
            metadata={
                "is_positive": bool(is_positive),
                "anomaly_label": target_label,
            },
        )


__all__ = ["AudioAnomalyDetectionTaskGenerator"]
