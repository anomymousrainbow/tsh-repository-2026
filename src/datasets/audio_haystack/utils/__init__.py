# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Re-export TS-Haystack utilities for convenience inside audio_haystack.

The audio pipeline reuses the timestamp / answer-evaluation helpers
verbatim — there's no audio-specific behaviour.
"""

from src.datasets.ts_haystack.utils.answer_evaluation import (
    compute_time_range_iou,
    evaluate_answer,
    extract_final_answer,
    normalize_boolean,
    normalize_integer,
    parse_time_range,
)

__all__ = [
    "compute_time_range_iou",
    "evaluate_answer",
    "extract_final_answer",
    "normalize_boolean",
    "normalize_integer",
    "parse_time_range",
]
