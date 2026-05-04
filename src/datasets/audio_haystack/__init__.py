# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Audio-Haystack: long-context urban audio QA benchmark.

Soundscapes are synthesised once (Stage 1) by Scaper from UrbanSound8K
foreground events over TUT scene backgrounds. Stage 2 (this module) reads
the resulting JAMS files and emits QA pairs for the standard TS-Haystack
task contract.

Public surface:
    - :class:`AudioHaystackQADataset` — runtime ``QADataset`` wrapper.
    - :func:`load_audio_haystack_splits` — parquet shard loader.
    - :data:`SOURCE_HZ`, :data:`CLASS_NAMES` — domain constants.
    - :data:`TASK_REGISTRY`, :func:`get_task_generator` — task lookups.
"""

from src.datasets.audio_haystack.loader import (
    AUDIO_OUTPUT_ROOT,
    CLASS_NAMES,
    SOURCE_HZ,
    load_soundscape,
)
from src.datasets.audio_haystack.qa_dataset import AudioHaystackQADataset
from src.datasets.audio_haystack.qa_loader import (
    ALL_CONTEXT_LENGTHS,
    DEFAULT_QA_ROOT,
    get_available_context_lengths,
    get_available_tasks,
    load_audio_haystack_splits,
)
from src.datasets.audio_haystack.tasks import (
    ACTIVE_TASKS,
    TASK_REGISTRY,
    get_task_generator,
    list_available_tasks,
)

__all__ = [
    "AudioHaystackQADataset",
    "ALL_CONTEXT_LENGTHS",
    "AUDIO_OUTPUT_ROOT",
    "CLASS_NAMES",
    "DEFAULT_QA_ROOT",
    "SOURCE_HZ",
    "TASK_REGISTRY",
    "ACTIVE_TASKS",
    "load_soundscape",
    "load_audio_haystack_splits",
    "get_available_tasks",
    "get_available_context_lengths",
    "get_task_generator",
    "list_available_tasks",
]
