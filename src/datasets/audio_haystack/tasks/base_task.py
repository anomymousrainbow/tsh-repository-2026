# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Abstract base for Audio-Haystack task generators.

Audio is the only TS-Haystack source domain whose needles are inserted at
Stage 1 (by Scaper). Stage 2 generators therefore *read* the JAMS — there is
no ``_insert_needle``, no style transfer, no signal-stat computation.

Concrete responsibilities of this base class:
  - context-length gating (``supports_context_length``)
  - per-(task, ctx, split) seed bookkeeping via the shared SeedManager
  - ``generate_dataset`` retry loop with deduplication
  - ``save_dataset`` that writes a parquet shard with stable schema
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.datasets.audio_haystack.core.data_structures import (
    AudioGeneratedSample,
    AudioSoundscapeRecord,
)
from src.datasets.audio_haystack.core.prompt_templates import AudioPromptTemplateBank
from src.datasets.audio_haystack.core.seed_manager import SeedManager
from src.datasets.audio_haystack.core.soundscape_sampler import SoundscapeSampler
from src.datasets.audio_haystack.loader import SOURCE_HZ, SUBROOT_NORMAL


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _seconds_to_timestamp(t: float) -> str:
    """Render a non-negative seconds value as ``HH:MM:SS.mmm``."""
    t = max(0.0, float(t))
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    ms = int(round((t - int(t)) * 1000))
    if ms == 1000:
        s += 1
        ms = 0
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _format_time_range(start_s: float, end_s: float) -> str:
    """Render ``[start, end]`` as ``"HH:MM:SS.mmm to HH:MM:SS.mmm"``.

    The "to" separator matches :data:`ANSWER_FORMAT_GUIDANCE` in
    ``audio_haystack.qa_dataset``; the answer-evaluator's time-range parser
    accepts either separator but training/teacher-forcing must match
    whatever the post-prompt instructs the model to emit.
    """
    return f"{_seconds_to_timestamp(start_s)} to {_seconds_to_timestamp(end_s)}"


class AudioBaseTaskGenerator(ABC):
    """Abstract base for Audio-Haystack task generators (read-only)."""

    def __init__(
        self,
        sampler: SoundscapeSampler,
        template_bank: AudioPromptTemplateBank,
        seed_manager: SeedManager,
        context_seconds: int,
        split: str,
        task_specific: Optional[Dict[str, Any]] = None,
        anomaly_sampler: Optional[SoundscapeSampler] = None,
    ):
        self.sampler = sampler
        self.template_bank = template_bank
        self.seed_manager = seed_manager
        self.context_seconds = int(context_seconds)
        self.split = str(split)
        self.task_specific: Dict[str, Any] = dict(task_specific or {})
        # Anomaly tasks need a separate sampler over the anomaly-only pool.
        # Non-anomaly tasks ignore this field.
        self.anomaly_sampler = anomaly_sampler

    # ------------------------------------------------------------------
    # Identity / gating
    # ------------------------------------------------------------------
    @property
    @abstractmethod
    def task_name(self) -> str: ...

    @property
    @abstractmethod
    def answer_type(self) -> str: ...

    @classmethod
    def supports_context_length(cls, context_length_s: Optional[float]) -> bool:
        return context_length_s is not None and context_length_s > 0

    # ------------------------------------------------------------------
    # Core entry point
    # ------------------------------------------------------------------
    @abstractmethod
    def _generate(
        self,
        soundscape: AudioSoundscapeRecord,
        rng: np.random.Generator,
        sample_seed: int,
    ) -> AudioGeneratedSample: ...

    def _pick_soundscape(self, rng: np.random.Generator) -> AudioSoundscapeRecord:
        """Default: uniform over the normal pool.

        Anomaly task generators override this to draw from the anomaly pool
        (or stratified across both pools) before delegating to ``_generate``.
        """
        return self.sampler.sample(rng)

    # ------------------------------------------------------------------
    # Helpers shared by concrete tasks
    # ------------------------------------------------------------------
    def _build_sample(
        self,
        soundscape: AudioSoundscapeRecord,
        question: str,
        answer: str,
        answer_value: str,
        sample_seed: int,
        target_label: Optional[str] = None,
        target_event_indices: Optional[List[int]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        notes: Optional[str] = None,
    ) -> AudioGeneratedSample:
        return AudioGeneratedSample(
            task_type=self.task_name,
            question=question,
            answer=str(answer),
            answer_type=self.answer_type,
            answer_value=str(answer_value),
            audio_relpath=soundscape.audio_relpath,
            audio_subroot=str(soundscape.audio_subroot),
            context_length_seconds=int(soundscape.context_seconds),
            split=str(soundscape.split),
            soundscape_seed=int(soundscape.soundscape_seed),
            sample_seed=int(sample_seed),
            target_label=target_label,
            target_event_indices=(
                [int(i) for i in target_event_indices]
                if target_event_indices is not None
                else None
            ),
            is_valid=True,
            notes=notes,
            metadata=dict(metadata or {}),
        )

    def _create_invalid_sample(
        self,
        sample_seed: int,
        notes: str,
        soundscape: Optional[AudioSoundscapeRecord] = None,
    ) -> AudioGeneratedSample:
        relpath = soundscape.audio_relpath if soundscape is not None else ""
        subroot = soundscape.audio_subroot if soundscape is not None else SUBROOT_NORMAL
        seed = int(soundscape.soundscape_seed) if soundscape is not None else 0
        return AudioGeneratedSample(
            task_type=self.task_name,
            question="",
            answer="",
            answer_type=self.answer_type,
            answer_value="",
            audio_relpath=relpath,
            audio_subroot=str(subroot),
            context_length_seconds=int(self.context_seconds),
            split=str(self.split),
            soundscape_seed=seed,
            sample_seed=int(sample_seed),
            target_label=None,
            target_event_indices=None,
            is_valid=False,
            notes=notes,
            metadata={},
        )

    # ------------------------------------------------------------------
    # Dataset generation loop
    # ------------------------------------------------------------------
    def _dedup_key(self, sample: AudioGeneratedSample) -> Tuple:
        return (sample.audio_relpath, sample.question, sample.answer)

    def generate_dataset(
        self,
        n_samples: int,
        retry_factor: float = 10.0,
        verbose: bool = True,
    ) -> List[AudioGeneratedSample]:
        max_seeds = max(int(n_samples * retry_factor), n_samples)
        seeds = self.seed_manager.get_sample_seeds(
            task=self.task_name,
            context_length=self.context_seconds,
            split=self.split,
            n_samples=max_seeds,
        )

        from tqdm import tqdm

        out: List[AudioGeneratedSample] = []
        seen: set = set()
        failures = 0
        duplicates = 0
        pbar = tqdm(total=n_samples, desc=f"  {self.task_name}/{self.split}", disable=not verbose)
        for seed in seeds:
            if len(out) >= n_samples:
                break
            rng = np.random.default_rng(seed)
            try:
                soundscape = self._pick_soundscape(rng)
            except ValueError:
                failures += 1
                continue
            if soundscape is None:
                failures += 1
                continue
            sample = self._generate(soundscape, rng, sample_seed=int(seed))
            if not sample.is_valid:
                failures += 1
                continue
            key = self._dedup_key(sample)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            out.append(sample)
            pbar.update(1)
        pbar.close()

        if verbose and len(out) < n_samples:
            print(
                f"  WARNING: {len(out)}/{n_samples} samples for "
                f"task={self.task_name} ctx={self.context_seconds}s split={self.split} "
                f"({failures} invalid, {duplicates} dups)"
            )
        return out

    def save_dataset(
        self,
        samples: List[AudioGeneratedSample],
        output_root: Path,
        context_dir: str,
    ) -> Path:
        import polars as pl

        task_dir = Path(output_root) / context_dir / self.task_name / self.split
        task_dir.mkdir(parents=True, exist_ok=True)
        output_path = task_dir / "data.parquet"

        if not samples:
            # Touch an empty parquet so the qa_loader's empty-shard skip works.
            pl.DataFrame(schema=_PARQUET_SCHEMA).write_parquet(output_path)
            return output_path

        ctx_samples = int(self.context_seconds) * SOURCE_HZ
        df = pl.DataFrame(
            {
                "audio_path": [s.audio_relpath for s in samples],
                "audio_subroot": [s.audio_subroot for s in samples],
                "context_length_seconds": [int(s.context_length_seconds) for s in samples],
                "context_length_samples": [ctx_samples for _ in samples],
                "split": [s.split for s in samples],
                "task_type": [s.task_type for s in samples],
                "question": [s.question for s in samples],
                "answer": [s.answer for s in samples],
                "answer_type": [s.answer_type for s in samples],
                "answer_value": [s.answer_value for s in samples],
                "target_label": [s.target_label or "" for s in samples],
                "target_event_indices": [
                    json.dumps(s.target_event_indices)
                    if s.target_event_indices is not None
                    else "null"
                    for s in samples
                ],
                "soundscape_seed": [int(s.soundscape_seed) for s in samples],
                "sample_seed": [int(s.sample_seed) for s in samples],
                "is_valid": [bool(s.is_valid) for s in samples],
                "notes": [s.notes or "" for s in samples],
                "metadata": [json.dumps(s.metadata) for s in samples],
            },
            schema=_PARQUET_SCHEMA,
        )
        df.write_parquet(output_path)
        return output_path


# Stable parquet schema — qa_loader reads these exact column names.
import polars as pl  # noqa: E402

_PARQUET_SCHEMA: Dict[str, Any] = {
    "audio_path": pl.Utf8,
    "audio_subroot": pl.Utf8,
    "context_length_seconds": pl.Int64,
    "context_length_samples": pl.Int64,
    "split": pl.Utf8,
    "task_type": pl.Utf8,
    "question": pl.Utf8,
    "answer": pl.Utf8,
    "answer_type": pl.Utf8,
    "answer_value": pl.Utf8,
    "target_label": pl.Utf8,
    "target_event_indices": pl.Utf8,
    "soundscape_seed": pl.Int64,
    "sample_seed": pl.Int64,
    "is_valid": pl.Boolean,
    "notes": pl.Utf8,
    "metadata": pl.Utf8,
}


__all__ = [
    "AudioBaseTaskGenerator",
    "_ordinal",
    "_seconds_to_timestamp",
    "_format_time_range",
]
