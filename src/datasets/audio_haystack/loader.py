# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Filesystem layout + thin readers for the Audio-Haystack soundscape pool.

The Stage-1 pool lives at::

    data/audio_haystack/output/<context_dir>/<split>/<idx>/{soundscape.wav,
                                                            soundscape.jams,
                                                            soundscape.txt}

with ``context_dir in {100s, 15min, 30min, 1h}`` and ``split in {train, val, test}``.

This module exposes:
- ``SOURCE_HZ`` (16000 Hz, mono PCM)
- ``CLASS_NAMES`` — the canonical 9 UrbanSound8K foreground classes
- ``CONTEXT_DIRS`` — context-seconds → directory name mapping
- ``load_soundscape(...)`` — read one (audio, JAMS, sandbox) triple
- ``walk_soundscapes(...)`` — iterate (idx, jams_path, audio_path) for a cell
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Tuple

import jams
import numpy as np
import soundfile as sf

AUDIO_OUTPUT_ROOT = Path("data/audio_haystack/output")
AUDIO_OUTPUT_ROOT_ANOMALIES = Path("data/audio_haystack/output_anomalies")

# Sentinel for the parquet `audio_subroot` column. Stage-2 wraps both pools
# behind a single QA shard, and the wrapper resolves audio paths against the
# right base dir at runtime.
SUBROOT_NORMAL = "normal"
SUBROOT_ANOMALY = "anomaly"

SOURCE_HZ = 16_000
N_CHANNELS = 1

CLASS_NAMES: tuple[str, ...] = (
    "air_conditioner",
    "car_horn",
    "children_playing",
    "dog_bark",
    "drilling",
    "engine_idling",
    "jackhammer",
    "siren",
    "street_music",
)

# Context-seconds → directory name. The Stage-1 pool already uses these names;
# qa_tasks output mirrors them for visual consistency.
CONTEXT_DIRS: dict[int, str] = {
    100: "100s",
    900: "15min",
    1800: "30min",
    3600: "1h",
}

DIR_TO_CONTEXT: dict[str, int] = {v: k for k, v in CONTEXT_DIRS.items()}


def context_seconds_to_dir(seconds: int | float) -> str:
    s = int(seconds)
    if s not in CONTEXT_DIRS:
        raise ValueError(
            f"Unknown context length {seconds!r}; expected one of {sorted(CONTEXT_DIRS)}"
        )
    return CONTEXT_DIRS[s]


def context_dir_to_seconds(dir_name: str) -> int:
    if dir_name not in DIR_TO_CONTEXT:
        raise ValueError(
            f"Unknown context dir {dir_name!r}; expected one of {sorted(DIR_TO_CONTEXT)}"
        )
    return DIR_TO_CONTEXT[dir_name]


def soundscape_dir(
    context_seconds: int,
    split: str,
    idx: str,
    output_root: Path | None = None,
) -> Path:
    root = Path(output_root) if output_root is not None else AUDIO_OUTPUT_ROOT
    return root / context_seconds_to_dir(context_seconds) / split / str(idx)


def walk_soundscapes(
    context_seconds: int,
    split: str,
    output_root: Path | None = None,
) -> Iterator[Tuple[str, Path, Path]]:
    """Yield ``(idx, jams_path, audio_path)`` for every soundscape in a cell."""
    root = Path(output_root) if output_root is not None else AUDIO_OUTPUT_ROOT
    cell = root / context_seconds_to_dir(context_seconds) / split
    if not cell.exists():
        return
    for child in sorted(cell.iterdir()):
        if not child.is_dir():
            continue
        jp = child / "soundscape.jams"
        wp = child / "soundscape.wav"
        if jp.exists() and wp.exists():
            yield child.name, jp, wp


def load_soundscape(
    context_seconds: int,
    split: str,
    idx: str,
    output_root: Path | None = None,
) -> Tuple[np.ndarray, jams.JAMS, dict]:
    """Load one ``(audio, jams, sandbox)`` triple from the Stage-1 pool.

    ``sandbox`` is the ``ann.sandbox.audio_haystack`` dict written at synthesis
    time. Audio comes back as a mono float32 ndarray at 16 kHz.
    """
    sd = soundscape_dir(context_seconds, split, idx, output_root=output_root)
    audio, sr = sf.read(str(sd / "soundscape.wav"), dtype="float32", always_2d=False)
    if sr != SOURCE_HZ:
        raise ValueError(f"Expected {SOURCE_HZ} Hz, got {sr} for {sd}")
    if audio.ndim > 1:
        # Defensive — Scaper writes mono but downstream still wants (L,).
        audio = audio.mean(axis=1).astype(np.float32, copy=False)
    jam = jams.load(str(sd / "soundscape.jams"))
    sandbox = read_audio_haystack_sandbox(jam)
    return audio, jam, sandbox


def read_audio_haystack_sandbox(jam: jams.JAMS) -> dict:
    """Extract the ``audio_haystack`` sandbox dict from the scaper annotation."""
    ann = jam.search(namespace="scaper")[0]
    sandbox = ann.sandbox
    if "audio_haystack" not in sandbox.keys():
        return {}
    raw = sandbox["audio_haystack"]
    return dict(raw)


__all__ = [
    "AUDIO_OUTPUT_ROOT",
    "AUDIO_OUTPUT_ROOT_ANOMALIES",
    "SUBROOT_NORMAL",
    "SUBROOT_ANOMALY",
    "SOURCE_HZ",
    "N_CHANNELS",
    "CLASS_NAMES",
    "CONTEXT_DIRS",
    "DIR_TO_CONTEXT",
    "context_seconds_to_dir",
    "context_dir_to_seconds",
    "soundscape_dir",
    "walk_soundscapes",
    "load_soundscape",
    "read_audio_haystack_sandbox",
]
