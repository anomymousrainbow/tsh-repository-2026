# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Runtime dataset for Audio-Haystack QA samples.

Mirrors :class:`LTAFHaystackQADataset`: parquets carry the QA text and the
``audio_path`` (relative to the audio output root); audio is decoded lazily
via ``soundfile.read`` at ``__getitem__`` time. No sidecar memmap is used —
the WAV is already PCM_16/32 contiguous on disk.

The wrapper does **not** downsample. TSLM expects time series at 100–128 Hz
but raw audio is 16 kHz; the feature-extractor step is downstream of this
class (mel-spectrogram, wav2vec, raw resample), and is intentionally out of
scope for v1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Literal, Tuple

import numpy as np
import soundfile as sf
from datasets import Dataset

from src.datasets.audio_haystack.loader import (
    AUDIO_OUTPUT_ROOT,
    AUDIO_OUTPUT_ROOT_ANOMALIES,
    CLASS_NAMES,
    SOURCE_HZ,
    SUBROOT_ANOMALY,
    SUBROOT_NORMAL,
)
from src.datasets.audio_haystack.qa_loader import load_audio_haystack_splits
from src.datasets.audio_haystack.tasks.base_task import _seconds_to_timestamp
from src.datasets.qa_base import QADataset
from src.datasets.ts_haystack.utils.answer_evaluation import (
    evaluate_answer as evaluate_ts_haystack_answer,
    extract_final_answer,
)
from src.prompt.text_time_series_prompt import TextTimeSeriesPrompt


# Per-answer-type guidance appended to the post-prompt, mirroring the
# ts_haystack/sleep_psg_haystack contracts so the model's emit format
# matches what the answer-evaluator parses.
ANSWER_FORMAT_GUIDANCE = {
    "boolean":    "Answer with 'Yes' or 'No'.",
    "integer":    "Answer with a number.",
    "category":   "Answer with the exact sound event name (e.g. 'dog bark', 'children playing', 'engine idling'). 'background' is never a valid category answer.",
    "time_range": "Answer with the time range in the format 'HH:MM:SS.mmm to HH:MM:SS.mmm'.",
    "timestamp":  "Answer with the time in the format 'HH:MM:SS.mmm'.",
}

_CLASS_LIST_STR = ", ".join(c.replace("_", " ") for c in CLASS_NAMES)


class AudioHaystackQADataset(QADataset):
    """Runtime dataset for Audio-Haystack synthetic QA samples."""

    IOU_THRESHOLD = 0.25
    # State-query / localization timestamps are reported at HH:MM:SS.mmm.
    # Foreground events are 1–4 s long, so 0.5 s is a meaningful tolerance
    # for single-timestamp answers.
    TIMESTAMP_TOLERANCE_S = 0.5

    def __init__(
        self,
        split: Literal["train", "test", "validation"],
        EOS_TOKEN: str,
        tasks: list[str] | None = None,
        context_lengths_seconds: list[int | str] | None = None,
        format_sample_str: bool = False,
        time_series_format_function: Callable[[np.ndarray], str] | None = None,
        lazy_loading: bool = True,
        base_dir: str | Path | None = None,
        audio_root: str | Path | None = None,
        anomaly_audio_root: str | Path | None = None,
    ):
        self.tasks = tasks or ["all"]
        self.context_lengths_seconds = context_lengths_seconds or ["all"]
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.audio_root = (
            Path(audio_root) if audio_root is not None else AUDIO_OUTPUT_ROOT
        )
        self.anomaly_audio_root = (
            Path(anomaly_audio_root)
            if anomaly_audio_root is not None
            else AUDIO_OUTPUT_ROOT_ANOMALIES
        )
        super().__init__(
            split,
            EOS_TOKEN,
            format_sample_str,
            time_series_format_function,
            lazy_loading,
        )

    # ------------------------------------------------------------------
    # QADataset hooks
    # ------------------------------------------------------------------
    def _load_splits(self) -> Tuple[Dataset, Dataset, Dataset]:
        train, val, test = load_audio_haystack_splits(
            tasks=self.tasks,
            context_lengths_seconds=self.context_lengths_seconds,
            base_dir=self.base_dir,
        )
        return train, val, test

    def _dataset_cache_key(self) -> tuple[Any, ...]:
        tasks_key = tuple(sorted(str(task).strip() for task in self.tasks))
        context_key = tuple(
            sorted(self._normalize_context_key(v) for v in self.context_lengths_seconds)
        )
        return (
            tasks_key,
            context_key,
            str(self.base_dir) if self.base_dir is not None else None,
            str(self.audio_root),
        )

    @staticmethod
    def _normalize_context_key(value: int | str) -> str:
        if isinstance(value, (int, float)):
            return f"{int(value)}"
        raw = str(value).strip().lower()
        if not raw or raw == "all":
            return "all"
        return raw

    def _get_answer(self, row) -> str:
        return str(row.get("answer", ""))

    def _get_pre_prompt(self, row) -> str:
        if row.get("pre_prompt"):
            return str(row["pre_prompt"])
        question = str(
            row.get("question", "Analyze the audio recording and answer the question.")
        )
        ctx_s = int(row.get("context_length_seconds", 0))
        end_ts = _seconds_to_timestamp(float(ctx_s))
        return (
            f"You are given a long-context urban audio recording sampled at "
            f"{SOURCE_HZ} Hz (mono). The recording spans from 00:00:00.000 to "
            f"{end_ts}; all timestamps in the question and answer are relative "
            f"to that range.\n"
            f"Possible foreground sound events: {_CLASS_LIST_STR}.\n\n"
            f"Question: {question}"
        )

    def _get_post_prompt(self, row) -> str:
        if row.get("post_prompt"):
            return str(row["post_prompt"])
        answer_type = str(row.get("answer_type", "category")).strip().lower()
        guidance = ANSWER_FORMAT_GUIDANCE.get(answer_type, "Provide your answer.")
        return (
            f"\nInstructions:\n"
            f"- Listen for the foreground sound events in the recording.\n"
            f"- Reason step-by-step about when and how often each event occurs.\n"
            f"- {guidance}\n"
            f'- End your response with "Answer: <your answer>"'
        )

    def _get_text_time_series_prompt_list(self, row) -> list[TextTimeSeriesPrompt]:
        audio = self._load_audio(row)
        return [TextTimeSeriesPrompt("Audio waveform (16 kHz, mono)", audio)]

    # ------------------------------------------------------------------
    # Audio I/O
    # ------------------------------------------------------------------
    def _resolve_audio_path(self, row) -> Path:
        rel = row.get("audio_path")
        if not rel:
            raise KeyError("Audio-Haystack row missing 'audio_path'")
        # `audio_subroot` was added when the anomaly pool landed; legacy
        # parquets without it default to the normal pool.
        subroot = str(row.get("audio_subroot", SUBROOT_NORMAL) or SUBROOT_NORMAL)
        base = (
            self.anomaly_audio_root
            if subroot == SUBROOT_ANOMALY
            else self.audio_root
        )
        return base / Path(str(rel))

    def _load_audio(self, row) -> np.ndarray:
        path = self._resolve_audio_path(row)
        # Prefer a sibling float32 .npy memmap when present (written by
        # scripts/data/audio_haystack/convert_wavs_to_mmap.py). Avoids the
        # libsndfile PCM_32 -> float32 decode + I/O — ~35 s per 1 h WAV cold
        # vs ~1 ms via memmap. When absent, fall back to soundfile.
        npy_path = path.with_suffix(".npy")
        if npy_path.exists():
            mm = np.load(str(npy_path), mmap_mode="r")
            audio = np.asarray(mm, dtype=np.float32)
            if audio.ndim > 1:
                audio = audio.mean(axis=1).astype(np.float32, copy=False)
            return audio
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if sr != SOURCE_HZ:
            raise ValueError(
                f"Expected {SOURCE_HZ} Hz at {path}, got {sr}"
            )
        if audio.ndim > 1:
            audio = audio.mean(axis=1).astype(np.float32, copy=False)
        return audio

    # ------------------------------------------------------------------
    # Metadata wiring
    # ------------------------------------------------------------------
    @property
    def category_key(self) -> str:
        return "task_type"

    def _attach_metadata(self, sample: dict, row: dict) -> dict:
        for key in (
            "task_type",
            "answer_type",
            "context_length_seconds",
            "context_length_samples",
            "split",
            "audio_path",
            "audio_subroot",
            "target_label",
            "answer_value",
            "soundscape_seed",
            "sample_seed",
            "question",
        ):
            if key in row:
                sample[key] = row[key]
        sample["sample_rate"] = SOURCE_HZ
        return sample

    def _format_sample(self, row):
        sample = super()._format_sample(row)
        return self._attach_metadata(sample, row)

    def _format_sample_str(
        self,
        time_series_format_function: Callable[[np.ndarray], str] | None,
        row,
    ):
        sample = super()._format_sample_str(time_series_format_function, row)
        return self._attach_metadata(sample, row)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def extract_answer(self, prediction: str, sample: dict) -> str:
        answer_type = str(sample.get("answer_type", "category")).strip().lower()
        if "answer:" in prediction.lower():
            return extract_final_answer(prediction, answer_type)
        return prediction.strip()

    def evaluate_answer(self, prediction: str, sample: dict) -> dict:
        answer_type = str(sample.get("answer_type", "category")).strip().lower()
        ground_truth = str(sample.get("direct_answer") or sample.get("answer", ""))

        result = evaluate_ts_haystack_answer(
            ground_truth=ground_truth,
            prediction=prediction,
            answer_type=answer_type,
            iou_threshold=self.IOU_THRESHOLD,
            timestamp_tolerance_s=self.TIMESTAMP_TOLERANCE_S,
        )
        return {
            "correct": bool(result.get("correct", False)),
            "iou": result.get("iou"),
            "timestamp_error_s": result.get("timestamp_error_s"),
            "normalized_gt": result.get("normalized_gt"),
            "normalized_pred": result.get("normalized_pred"),
        }


__all__ = ["AudioHaystackQADataset"]
