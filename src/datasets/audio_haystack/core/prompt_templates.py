# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Prompt templates for Audio-Haystack tasks.

Mirrors the LTAF/TS-Haystack template-bank shape: each task has 8–15 phrasing
variants, vocabulary maps a class code (``"dog_bark"``) to several natural
phrasings (``"a dog barking"``), and ``AudioPromptTemplateBank.sample(...)``
returns ``(question, answer_string)``.

Audio-specific rephrasings vs LTAF:
  - "activity" → "sound event" / "sound"
  - "ECG" / "accelerometer data" → "audio recording"
  - "patient performed" → "recording contains"
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np


CLASS_VOCAB: Dict[str, List[str]] = {
    # One canonical natural-language form per class — matches what the LLM
    # sees in the prompt vocab and what the classifier emits. Keeps templates
    # like "the first {class_name}" grammatical and makes evaluation an
    # exact-match game without per-question synonym roulette.
    "air_conditioner": ["air conditioner"],
    "car_horn": ["car horn"],
    "children_playing": ["children playing"],
    "dog_bark": ["dog bark"],
    "drilling": ["drilling"],
    "engine_idling": ["engine idling"],
    "jackhammer": ["jackhammer"],
    "siren": ["siren"],
    "street_music": ["street music"],
}


BACKGROUND_VOCAB: List[str] = [
    "background ambience",
    "ambient background",
    "no specific foreground sound",
    "background only",
]


def pick_class_vocab(label: str, rng: np.random.Generator) -> str:
    options = CLASS_VOCAB.get(label)
    if not options:
        return label.replace("_", " ")
    return options[int(rng.integers(0, len(options)))]


# --------------------------------------------------------------------------- #
# Templates per task (≥8 variants each)
# --------------------------------------------------------------------------- #


TEMPLATES_EXISTENCE: List[str] = [
    "Does this audio recording contain {class_name}?",
    "Is there {class_name} anywhere in this recording?",
    "Can you hear {class_name} in this audio clip?",
    "Did the recording capture {class_name}?",
    "Is {class_name} present somewhere in this audio?",
    "Does any portion of this audio include {class_name}?",
    "Was {class_name} detected in this recording?",
    "Is there at least one occurrence of {class_name} in this audio?",
    "Does this clip contain {class_name} at any point?",
    "Is {class_name} audible in this recording?",
]

TEMPLATES_LOCALIZATION: List[str] = [
    "When does the {nth} {class_name} occur in this recording?",
    "At what time range does the {nth} {class_name} appear?",
    "Identify the time range of the {nth} {class_name}.",
    "Locate the {nth} {class_name} in this audio.",
    "Give the start and end timestamps of the {nth} {class_name} event.",
    "What is the time span of the {nth} {class_name}?",
    "Where in the recording is the {nth} {class_name}?",
    "Report the time range for the {nth} {class_name} occurrence.",
    "Between which timestamps does the {nth} {class_name} fall?",
    "Find the {nth} instance of {class_name} and give its time range.",
]

TEMPLATES_COUNTING: List[str] = [
    "How many times does {class_name} occur in this audio?",
    "Count the {class_name} events in this recording.",
    "How many distinct {class_name} sounds appear in this clip?",
    "What is the number of {class_name} events in this audio?",
    "Report the count of {class_name} occurrences.",
    "How many {class_name} events are present in this recording?",
    "Give the total count of {class_name} sounds heard here.",
    "Enumerate the {class_name} events — how many are there?",
    "How many separate {class_name} segments are in this audio?",
    "Count every occurrence of {class_name} in this recording.",
]

TEMPLATES_ORDERING: List[str] = [
    "Did the first {class_a_name} occur before the first {class_b_name}?",
    "In this recording, did {class_a_name} happen earlier than {class_b_name}?",
    "Was the first {class_a_name} earlier than the first {class_b_name}?",
    "Does the first {class_a_name} precede the first {class_b_name}?",
    "Did {class_a_name} occur first, before {class_b_name}?",
    "Is the first {class_a_name} earlier in time than the first {class_b_name}?",
    "Compare timing — does the first {class_a_name} come before the first {class_b_name}?",
    "Ordering check: first {class_a_name} before first {class_b_name}?",
    "Did the recording capture {class_a_name} first, then {class_b_name}?",
    "In chronological order, is the first {class_a_name} prior to the first {class_b_name}?",
]

TEMPLATES_ANTECEDENT: List[str] = [
    "Which sound event immediately preceded the {nth} {class_name}?",
    "What sound came right before the {nth} {class_name}?",
    "Identify the event directly prior to the {nth} {class_name}.",
    "Before the {nth} {class_name}, which sound was present?",
    "What event preceded the {nth} {class_name} in this recording?",
    "Which sound transitioned into the {nth} {class_name}?",
    "What was the audio event just before the {nth} {class_name}?",
    "Name the antecedent sound to the {nth} {class_name}.",
    "Prior to the {nth} {class_name}, the recording captured which sound?",
    "Which event occurred immediately before the {nth} {class_name}?",
]

TEMPLATES_COMPARISON: List[str] = [
    # All variants must be "which" questions — the GT is the longer class's
    # name, not yes/no. Boolean-shaped variants like "Was the first X longer
    # than the first Y?" mislead the model into answering "Yes/No" and were
    # removed.
    "Which lasted longer in this recording — the first {class_a_name} or the first {class_b_name}?",
    "Between {class_a_name} and {class_b_name}, which had the longer initial event?",
    "Which sound event was longer, {class_a_name} or {class_b_name}?",
    "Identify the longer event between the first {class_a_name} and the first {class_b_name}.",
    "Of the first {class_a_name} and the first {class_b_name}, which had greater duration?",
    "Which event was more sustained — the first {class_a_name} or the first {class_b_name}?",
    "Compare the first {class_a_name} and first {class_b_name}: which lasted longer?",
    "Whose first occurrence was longer, {class_a_name} or {class_b_name}?",
]

TEMPLATES_MULTI_HOP: List[str] = [
    "What is the most frequent sound event in this recording, and how many times does it occur?",
    "Identify the dominant sound event by count and report how often it appears.",
    "Which sound event occurs most often in this audio, and what is its count?",
    "Name the sound event with the highest frequency and the number of occurrences.",
    "What sound event appears most frequently here, and how many times?",
    "Find the most common foreground event and its number of occurrences.",
    "Which class has the most events in this recording, and how many?",
    "Report the most frequent sound event together with its occurrence count.",
]

TEMPLATES_ANOMALY_DETECTION: List[str] = [
    "Does this recording contain any sound that does not belong to the standard urban-sound vocabulary?",
    "Is there an unusual or out-of-place sound in this recording?",
    "Can you hear any sound event that falls outside the normal urban classes?",
    "Does the audio include any anomalous sound — something that is not one of the standard urban events?",
    "Is there a sound in this clip that is not typical urban background?",
    "Do you detect any out-of-vocabulary sound event in this recording?",
    "Is there any unusual sound — one that is not part of the listed urban classes — in this audio?",
    "Does this clip contain a sound event that does not match the expected urban vocabulary?",
    "Anomaly check — is there any non-urban sound event in this recording?",
    "Is there at least one anomalous sound event present in this audio?",
]

TEMPLATES_ANOMALY_LOCALIZATION: List[str] = [
    "When does the anomalous sound event occur in this recording?",
    "At what time range does the unusual sound appear?",
    "Identify the time range of the out-of-vocabulary sound event.",
    "Locate the anomalous sound in this audio recording.",
    "Give the start and end timestamps of the unusual sound event.",
    "What is the time span of the non-urban sound event?",
    "Where in the recording is the anomalous sound?",
    "Report the time range of the out-of-vocabulary sound event.",
    "Between which timestamps does the anomalous event fall?",
    "Find the anomalous sound and give its time range.",
]

TEMPLATES_STATE_QUERY: List[str] = [
    "What sound event is heard at {timestamp} in this recording?",
    "At {timestamp}, which foreground event is active?",
    "Identify the sound event present at {timestamp}.",
    "Which event covers the moment {timestamp}?",
    "Name the sound event audible at {timestamp}.",
    "At time {timestamp}, what foreground event is occurring?",
    "What is happening at {timestamp} in this audio?",
    "Which sound class is present at {timestamp}?",
    "Report the foreground event active at {timestamp}.",
    "What event is heard at the {timestamp} mark?",
]


_TASK_TEMPLATES: Dict[str, List[str]] = {
    "existence": TEMPLATES_EXISTENCE,
    "localization": TEMPLATES_LOCALIZATION,
    "counting": TEMPLATES_COUNTING,
    "ordering": TEMPLATES_ORDERING,
    "antecedent": TEMPLATES_ANTECEDENT,
    "comparison": TEMPLATES_COMPARISON,
    "multi_hop": TEMPLATES_MULTI_HOP,
    "state_query": TEMPLATES_STATE_QUERY,
    "anomaly_detection": TEMPLATES_ANOMALY_DETECTION,
    "anomaly_localization": TEMPLATES_ANOMALY_LOCALIZATION,
}


# --------------------------------------------------------------------------- #
# Bank
# --------------------------------------------------------------------------- #


class AudioPromptTemplateBank:
    """Sample (question, answer) pairs from the per-task template registry."""

    BANK_VERSION: str = "1.0"

    def __init__(self) -> None:
        self._templates = _TASK_TEMPLATES

    def get_variants(self, task: str) -> List[str]:
        return list(self._templates.get(task, []))

    def sample(
        self,
        task: str,
        rng: np.random.Generator,
        **kwargs: Any,
    ) -> Tuple[str, str]:
        variants = self._templates.get(task)
        if not variants:
            question = "Answer the audio question."
        else:
            template = variants[int(rng.integers(0, len(variants)))]
            question = self._render(template, rng, **kwargs)
        return question, self._format_answer(kwargs.get("answer", ""))

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    @staticmethod
    def _format_answer(answer: Any) -> str:
        if isinstance(answer, bool):
            return "yes" if answer else "no"
        return str(answer)

    @staticmethod
    def _render(template: str, rng: np.random.Generator, **kwargs: Any) -> str:
        mapping: Dict[str, Any] = dict(kwargs)
        for key in ("class", "class_a", "class_b", "target", "anchor"):
            if key in mapping and isinstance(mapping[key], str):
                mapping.setdefault(f"{key}_name", pick_class_vocab(mapping[key], rng))
        try:
            return template.format(**mapping)
        except KeyError:
            from string import Formatter

            fmt = Formatter()
            missing = [
                name
                for _, name, _, _ in fmt.parse(template)
                if name and name not in mapping
            ]
            for m in missing:
                mapping[m] = mapping.get("class", "")
            return template.format(**mapping)


__all__ = [
    "AudioPromptTemplateBank",
    "CLASS_VOCAB",
    "BACKGROUND_VOCAB",
    "pick_class_vocab",
    "TEMPLATES_EXISTENCE",
    "TEMPLATES_LOCALIZATION",
    "TEMPLATES_COUNTING",
    "TEMPLATES_ORDERING",
    "TEMPLATES_ANTECEDENT",
    "TEMPLATES_COMPARISON",
    "TEMPLATES_MULTI_HOP",
    "TEMPLATES_STATE_QUERY",
    "TEMPLATES_ANOMALY_DETECTION",
    "TEMPLATES_ANOMALY_LOCALIZATION",
]
