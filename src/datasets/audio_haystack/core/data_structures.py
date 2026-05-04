# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Core data structures for the Audio-Haystack QA pipeline.

Stage 1 already produced soundscape audio + JAMS. Stage 2 reads those and
derives QA pairs — there is no needle insertion here. Every soundscape is
described by a single :class:`AudioSoundscapeRecord`, and each foreground
event by an :class:`AudioEventRecord`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


# --------------------------------------------------------------------------- #
# Annotation primitives
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AudioEventRecord:
    """Single foreground event from a Scaper JAMS annotation.

    Times are seconds-from-start of the soundscape.
    ``jams_index`` is the position of this event in the original
    annotation's ``data`` list (background is index 0; foreground events
    follow). It is preserved so the verifier can round-trip an answer.
    """

    label: str
    event_time: float
    event_duration: float
    snr: float
    pitch_shift: Optional[float]
    time_stretch: Optional[float]
    source_file: str
    jams_index: int

    @property
    def event_end(self) -> float:
        return float(self.event_time) + float(self.event_duration)

    @property
    def source_basename(self) -> str:
        return Path(self.source_file).name

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "event_time": float(self.event_time),
            "event_duration": float(self.event_duration),
            "snr": float(self.snr),
            "pitch_shift": None if self.pitch_shift is None else float(self.pitch_shift),
            "time_stretch": None if self.time_stretch is None else float(self.time_stretch),
            "source_file": self.source_file,
            "jams_index": int(self.jams_index),
        }


@dataclass(frozen=True)
class AudioAnomalyEventRecord:
    """One out-of-vocabulary anomaly event from sandbox.audio_haystack.anomalies.

    Anomaly events also appear in the JAMS event list, but they're tracked
    separately here because:
      - they don't belong to the urban-9 vocabulary, so they're excluded
        from `emitted_labels` and from any label histogram computation;
      - the QA generator routes them only to anomaly_detection (positive
        side) and anomaly_localization, never to the other 8 tasks.
    """

    label: str
    event_time: float
    event_duration: float
    snr: float
    source_file: str

    @property
    def event_end(self) -> float:
        return float(self.event_time) + float(self.event_duration)

    @property
    def source_basename(self) -> str:
        return Path(self.source_file).name


@dataclass
class AudioSoundscapeRecord:
    """One soundscape and its parsed JAMS metadata.

    ``events`` are urban-vocabulary foreground events only, sorted by
    ``event_time``. Anomaly events live separately on ``anomaly_events``.
    ``audio_relpath`` is the path relative to ``audio_subroot`` (one of
    ``loader.SUBROOT_NORMAL`` / ``SUBROOT_ANOMALY``) so the runtime wrapper
    can resolve it against the right base dir.
    """

    context_seconds: int
    split: str
    idx: str
    soundscape_seed: int
    audio_path: Path
    audio_relpath: str
    audio_subroot: str
    events: List[AudioEventRecord]
    excluded_classes: List[str]
    included_classes: List[str]
    emitted_labels: List[str]
    anomaly_events: List[AudioAnomalyEventRecord] = field(default_factory=list)

    @property
    def duration_seconds(self) -> float:
        return float(self.context_seconds)

    @property
    def has_anomaly(self) -> bool:
        return len(self.anomaly_events) > 0

    def events_by_label(self) -> Dict[str, List[AudioEventRecord]]:
        out: Dict[str, List[AudioEventRecord]] = defaultdict(list)
        for ev in self.events:
            out[ev.label].append(ev)
        return dict(out)

    def label_counts(self) -> Dict[str, int]:
        out: Dict[str, int] = defaultdict(int)
        for ev in self.events:
            out[ev.label] += 1
        return dict(out)


# --------------------------------------------------------------------------- #
# Generation config carriers
# --------------------------------------------------------------------------- #


@dataclass
class AudioDifficultyConfig:
    """Per-task knobs (kept minimal; policy lives in generation/config.py)."""

    antecedent_silence_threshold_s: float = 5.0
    state_query_background_label: str = "background"
    task_specific: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "antecedent_silence_threshold_s": self.antecedent_silence_threshold_s,
            "state_query_background_label": self.state_query_background_label,
            "task_specific": dict(self.task_specific),
        }


@dataclass
class AudioTaskConfig:
    enabled: bool = True
    task_specific: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Generated (task-output) sample
# --------------------------------------------------------------------------- #


@dataclass
class AudioGeneratedSample:
    """Task output. Written to parquet by the generation orchestrator."""

    task_type: str
    question: str
    answer: str
    answer_type: str  # boolean | integer | category | time_range | mixed
    answer_value: str  # JSON-canonical form for grading

    audio_relpath: str
    audio_subroot: str  # SUBROOT_NORMAL or SUBROOT_ANOMALY (loader.py)
    context_length_seconds: int
    split: str
    soundscape_seed: int
    sample_seed: int

    target_label: Optional[str] = None
    target_event_indices: Optional[List[int]] = None

    is_valid: bool = True
    notes: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


__all__ = [
    "AudioAnomalyEventRecord",
    "AudioEventRecord",
    "AudioSoundscapeRecord",
    "AudioDifficultyConfig",
    "AudioTaskConfig",
    "AudioGeneratedSample",
]
