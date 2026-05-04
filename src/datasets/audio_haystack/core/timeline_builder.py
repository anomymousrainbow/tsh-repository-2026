# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Build :class:`AudioSoundscapeRecord` views by parsing Stage-1 JAMS files.

Two entry points:

- :func:`load_record` — parse one ``(idx, jams_path, audio_path)`` triple.
- :func:`build_pool` — walk a ``(context_seconds, split)`` cell and return
  every soundscape as an :class:`AudioSoundscapeRecord`.

The builder stays read-only. No on-disk caching: parsing 400 JAMS files for
the largest split takes well under a second; persisting a parquet sidecar
adds complexity without measurable benefit.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import jams

from src.datasets.audio_haystack.core.data_structures import (
    AudioAnomalyEventRecord,
    AudioEventRecord,
    AudioSoundscapeRecord,
)
from src.datasets.audio_haystack.loader import (
    AUDIO_OUTPUT_ROOT,
    AUDIO_OUTPUT_ROOT_ANOMALIES,
    CLASS_NAMES,
    SUBROOT_ANOMALY,
    SUBROOT_NORMAL,
    context_seconds_to_dir,
    read_audio_haystack_sandbox,
    walk_soundscapes,
)


def _parse_events(
    jam: jams.JAMS,
    anomaly_source_files: set[str],
) -> List[AudioEventRecord]:
    """Extract urban-vocabulary foreground events from the scaper annotation.

    Events whose ``source_file`` matches any anomaly entry from the sandbox
    are skipped — they're surfaced separately by :func:`_parse_anomalies`.
    Sorted by ``(event_time, event_duration)``.
    """
    ann = jam.search(namespace="scaper")[0]
    out: List[AudioEventRecord] = []
    for jams_index, obs in enumerate(ann.data):
        val = obs.value or {}
        if val.get("role") != "foreground":
            continue
        if str(val.get("source_file", "")) in anomaly_source_files:
            continue
        out.append(
            AudioEventRecord(
                label=str(val["label"]),
                event_time=float(val["event_time"]),
                event_duration=float(val["event_duration"]),
                snr=float(val.get("snr", 0.0)),
                pitch_shift=val.get("pitch_shift"),
                time_stretch=val.get("time_stretch"),
                source_file=str(val["source_file"]),
                jams_index=int(jams_index),
            )
        )
    out.sort(key=lambda e: (e.event_time, e.event_duration))
    return out


def _parse_anomalies(sandbox: dict) -> List[AudioAnomalyEventRecord]:
    """Read sandbox.audio_haystack.anomalies into typed records.

    Returns an empty list when the sandbox is missing the key (legacy
    soundscapes from before the anomaly path was added — i.e. the entire
    normal pool).
    """
    raw = sandbox.get("anomalies") or []
    out: List[AudioAnomalyEventRecord] = []
    for entry in raw:
        out.append(
            AudioAnomalyEventRecord(
                label=str(entry["label"]),
                event_time=float(entry["event_time"]),
                event_duration=float(entry["event_duration"]),
                snr=float(entry.get("snr", 0.0)),
                source_file=str(entry["source_file"]),
            )
        )
    return out


def _resolve_subroot(audio_subroot: str) -> Path:
    if audio_subroot == SUBROOT_ANOMALY:
        return AUDIO_OUTPUT_ROOT_ANOMALIES
    return AUDIO_OUTPUT_ROOT


def load_record(
    context_seconds: int,
    split: str,
    idx: str,
    jams_path: Path,
    audio_path: Path,
    output_root: Optional[Path] = None,
    audio_subroot: str = SUBROOT_NORMAL,
) -> AudioSoundscapeRecord:
    root = Path(output_root) if output_root is not None else _resolve_subroot(audio_subroot)
    jam = jams.load(str(jams_path))
    sandbox = read_audio_haystack_sandbox(jam)
    anomalies = _parse_anomalies(sandbox)
    anomaly_sources = {a.source_file for a in anomalies}
    events = _parse_events(jam, anomaly_sources)
    emitted = sandbox.get("emitted_labels")
    if emitted is None:
        emitted = sorted({e.label for e in events})
    excluded = list(sandbox.get("excluded_classes", []))
    included = list(sandbox.get("included_classes", list(CLASS_NAMES)))
    rel = audio_path.resolve().relative_to(root.resolve()).as_posix()
    return AudioSoundscapeRecord(
        context_seconds=int(sandbox.get("context_seconds", context_seconds)),
        split=str(sandbox.get("split", split)),
        idx=str(idx),
        soundscape_seed=int(sandbox.get("soundscape_seed", 0)),
        audio_path=audio_path,
        audio_relpath=rel,
        audio_subroot=audio_subroot,
        events=events,
        excluded_classes=sorted(excluded),
        included_classes=sorted(included),
        emitted_labels=sorted(emitted),
        anomaly_events=anomalies,
    )


def build_pool(
    context_seconds: int,
    split: str,
    output_root: Optional[Path] = None,
    audio_subroot: str = SUBROOT_NORMAL,
) -> List[AudioSoundscapeRecord]:
    """Walk one ``(context_seconds, split)`` cell and parse every soundscape.

    ``audio_subroot`` selects which pool to load from:
      - :data:`SUBROOT_NORMAL`  → ``data/audio_haystack/output/`` (clean pool)
      - :data:`SUBROOT_ANOMALY` → ``data/audio_haystack/output_anomalies/``
        (every soundscape contains exactly one anomaly event)
    """
    root = Path(output_root) if output_root is not None else _resolve_subroot(audio_subroot)
    out: List[AudioSoundscapeRecord] = []
    for idx, jp, wp in walk_soundscapes(context_seconds, split, output_root=root):
        out.append(
            load_record(
                context_seconds=context_seconds,
                split=split,
                idx=idx,
                jams_path=jp,
                audio_path=wp,
                output_root=root,
                audio_subroot=audio_subroot,
            )
        )
    return out


def cell_dir(
    context_seconds: int,
    split: str,
    output_root: Optional[Path] = None,
    audio_subroot: str = SUBROOT_NORMAL,
) -> Path:
    root = Path(output_root) if output_root is not None else _resolve_subroot(audio_subroot)
    return root / context_seconds_to_dir(context_seconds) / split


__all__ = ["load_record", "build_pool", "cell_dir"]
