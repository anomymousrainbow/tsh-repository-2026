# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Parquet shard loader for the Audio-Haystack runtime dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

from datasets import Dataset as HFDataset

from src.datasets.audio_haystack.loader import (
    CONTEXT_DIRS,
    DIR_TO_CONTEXT,
    context_seconds_to_dir,
)


ALL_CONTEXT_LENGTHS = "all"
DEFAULT_QA_ROOT = Path("data/audio_haystack/qa_tasks")


def _split_dir_candidates(split: str) -> list[str]:
    if split == "val":
        return ["val", "validation"]
    if split == "validation":
        return ["validation", "val"]
    return [split]


def _empty_split() -> HFDataset:
    return HFDataset.from_list([])


def _load_split(paths: Iterable[Path]) -> HFDataset:
    import pyarrow.parquet as _pq

    existing: list[str] = []
    for p in paths:
        if not p.exists():
            continue
        try:
            meta = _pq.read_metadata(p)
        except Exception:  # noqa: BLE001 — any parquet-read failure means skip
            continue
        if int(meta.num_rows) <= 0:
            continue
        existing.append(str(p))
    if not existing:
        return _empty_split()
    return HFDataset.from_parquet(existing, keep_in_memory=False, on_bad_files="error")


def _resolve_context_dir(root: Path, context: int | str) -> Path:
    if isinstance(context, str):
        c = context.strip()
        if not c:
            return root
        if c in DIR_TO_CONTEXT:
            return root / c
        try:
            return root / context_seconds_to_dir(int(c))
        except (ValueError, TypeError):
            return root / c
    return root / context_seconds_to_dir(int(context))


def get_available_tasks(base_dir: Path | None = None) -> List[str]:
    root = Path(base_dir) if base_dir is not None else DEFAULT_QA_ROOT
    if not root.exists():
        return []
    out: set[str] = set()
    for ctx_dir in root.iterdir():
        if not ctx_dir.is_dir():
            continue
        for task_dir in ctx_dir.iterdir():
            if task_dir.is_dir():
                out.add(task_dir.name)
    return sorted(out)


def get_available_context_lengths(base_dir: Path | None = None) -> List[int]:
    root = Path(base_dir) if base_dir is not None else DEFAULT_QA_ROOT
    if not root.exists():
        return []
    out: list[int] = []
    for ctx_dir in root.iterdir():
        if not ctx_dir.is_dir():
            continue
        if ctx_dir.name in DIR_TO_CONTEXT:
            out.append(DIR_TO_CONTEXT[ctx_dir.name])
    return sorted(out)


def load_audio_haystack_splits(
    tasks: list[str] | None = None,
    context_lengths_seconds: list[int | str] | None = None,
    base_dir: Path | None = None,
) -> tuple[HFDataset, HFDataset, HFDataset]:
    root = Path(base_dir) if base_dir is not None else DEFAULT_QA_ROOT

    if tasks is None or (len(tasks) == 1 and tasks[0] == "all") or ("all" in tasks):
        tasks = get_available_tasks(root)
    if context_lengths_seconds is None or (
        len(context_lengths_seconds) == 1
        and str(context_lengths_seconds[0]).strip().lower() == "all"
    ):
        context_lengths_seconds = get_available_context_lengths(root)

    if not root.exists() or not tasks or not context_lengths_seconds:
        return _empty_split(), _empty_split(), _empty_split()

    selected_tasks = sorted({str(t) for t in tasks if str(t).strip()})

    split_paths: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    for context in context_lengths_seconds:
        ctx_dir = _resolve_context_dir(root, context)
        for task_name in selected_tasks:
            for split in split_paths:
                for split_dir in _split_dir_candidates(split):
                    split_paths[split].append(ctx_dir / task_name / split_dir / "data.parquet")

    return (
        _load_split(split_paths["train"]),
        _load_split(split_paths["val"]),
        _load_split(split_paths["test"]),
    )


__all__ = [
    "ALL_CONTEXT_LENGTHS",
    "DEFAULT_QA_ROOT",
    "load_audio_haystack_splits",
    "get_available_tasks",
    "get_available_context_lengths",
]
