# SPDX-License-Identifier: CC-BY-NC-4.0
"""
TS-Haystack AFLEC SFT QADataset implementation.

Extends the CoT QADataset to use multi-turn AFLEC traces (orchestrator +
classifier_results) as the training target instead of plain chain-of-thought
rationales.

The AFLEC trace is stored as a JSON string in the 'aflec_trace' column
and is flattened into a single string for SFT training via
``bout_utils.flatten_aflec_trace()``.

Usage:
    from src.datasets.ts_haystack.aflec_sft_dataset import TSHaystackAFLECSFTDataset

    dataset = TSHaystackAFLECSFTDataset(
        split="train",
        EOS_TOKEN=model.get_eos_token(),
        tasks=["existence"],
        context_lengths_seconds=[100],
    )
"""

from __future__ import annotations

import json
import os
from typing import Callable, List, Literal, Optional, Tuple, Union

import numpy as np
from datasets import Dataset

from src.datasets.constants import RAW_DATA
from src.datasets.ts_haystack.cot_qa_dataset import TSHaystackCoTQADataset
from src.datasets.ts_haystack.qa_loader import load_ts_haystack_splits
from src.datasets.ts_haystack.utils.answer_evaluation import evaluate_answer as evaluate_answer_fn
from src.models.ts_llm.aflec.bout_utils import (
    extract_answer_tag,
    flatten_aflec_trace,
)


# Directory for AFLEC SFT data (parquet files with aflec_trace column)
TS_HAYSTACK_AFLEC_SFT_DIR = os.path.join(RAW_DATA, "capture24", "ts_haystack", "aflec_sft")


class TSHaystackAFLECSFTDataset(TSHaystackCoTQADataset):
    """QADataset for AFLEC SFT training on TS-Haystack.

    Loads from the aflec_sft/ directory which contains the same columns as
    the CoT dataset plus an ``aflec_trace`` column (JSON string of multi-turn
    orchestrator + classifier_results conversation).

    The training target (``answer``) is the flattened AFLEC trace.
    Evaluation still uses ``<answer>`` tag extraction.

    Args:
        split: Dataset split ("train", "test", or "validation")
        EOS_TOKEN: End-of-sequence token from the model
        tasks: List of tasks or ["all"]
        context_lengths_seconds: List of context lengths in seconds or ["all"]
        format_sample_str: If True, format samples as strings
        time_series_format_function: Optional TS formatting function
        lazy_loading: If True (default), format samples on-demand
    """

    _cached_config: Optional[tuple] = None

    def __init__(
        self,
        split: Literal["train", "test", "validation"],
        EOS_TOKEN: str,
        tasks: List[str] = None,
        context_lengths_seconds: List[Union[str, float, int]] = None,
        format_sample_str: bool = False,
        time_series_format_function: Callable[[np.ndarray], str] | None = None,
        lazy_loading: bool = True,
        oracle_classifier: bool = False,
    ):
        self.oracle_classifier = oracle_classifier
        super().__init__(
            split=split,
            EOS_TOKEN=EOS_TOKEN,
            tasks=tasks,
            context_lengths_seconds=context_lengths_seconds,
            cot_small=False,
            format_sample_str=format_sample_str,
            time_series_format_function=time_series_format_function,
            lazy_loading=lazy_loading,
        )

    def _load_splits(self) -> Tuple[Dataset, Dataset, Dataset]:
        """Load from the aflec_sft/ directory with aflec_trace column."""
        return load_ts_haystack_splits(
            tasks=self.tasks,
            context_lengths_seconds=self.context_lengths_seconds,
            data_dir=TS_HAYSTACK_AFLEC_SFT_DIR,
            use_cot=True,  # loads rationale column too
            extra_columns=["aflec_trace"],
        )

    def _get_answer(self, row) -> str:
        """Return the flattened AFLEC trace as the training target.

        Falls back to the CoT rationale if no AFLEC trace is available.
        """
        aflec_trace = row.get("aflec_trace")
        if aflec_trace:
            if isinstance(aflec_trace, str):
                turns = json.loads(aflec_trace)
            else:
                turns = aflec_trace
            return flatten_aflec_trace(turns)
        # Fallback to CoT rationale
        return super()._get_answer(row)

    def _get_post_prompt(self, row) -> str:
        """AFLEC-specific instructions guiding the model to use <bout> tags."""
        base = (
            "\nInstructions:\n"
            "- Analyze the accelerometer data carefully.\n"
            "- Use <think>...</think> tags for your reasoning about signal patterns.\n"
            "- After </think>, emit <bout>START_TIME - END_TIME</bout> tags to classify time segments.\n"
            "- You will receive [Classifier results] with activity labels for each queried bout.\n"
        )
        if self.oracle_classifier:
            base += (
                "- The confidence score represents the fraction of the queried segment "
                "containing that activity. Any activity with confidence > 0 is present "
                "in the segment.\n"
            )
        base += (
            "- After receiving classifier results, continue reasoning and query more bouts if needed.\n"
            "- When ready, provide your final answer inside <answer>...</answer> tags after </think>."
        )
        task_type = row.get("task_type", "")
        if task_type in ("anomaly_detection", "anomaly_localization"):
            base += (
                "\n\nActivity regimes (for anomaly reasoning):\n"
                "  Sedentary: sleep, sitting, standing, vehicle\n"
                "  Active: walking, mixed-activity, bicycling, manual-work, sports, household-chores\n"
                "An anomaly is a cross-regime activity (e.g. sedentary in active background or vice versa). "
                "Activities within the same regime are NOT anomalous."
            )
        return base

    def extract_answer(self, prediction: str, sample: dict) -> str:
        """Extract answer from <answer> tags in AFLEC output."""
        answer = extract_answer_tag(prediction)
        if answer is not None:
            return answer
        # Fallback to CoT extraction
        return super().extract_answer(prediction, sample)

    def evaluate_answer(self, prediction: str, sample: dict) -> dict:
        """Evaluate using the extracted answer against ground truth."""
        ground_truth = sample.get("direct_answer") or sample.get("answer", "")
        ground_truth = ground_truth.replace(self.EOS_TOKEN, "").strip()
        answer_type = sample.get("answer_type", "category")
        return evaluate_answer_fn(ground_truth, prediction, answer_type, iou_threshold=0.25)

    def _format_sample(self, row):
        """Format sample, adding AFLEC-specific metadata."""
        sample = super()._format_sample(row)

        # Add recording timestamps for bout-to-index conversion at inference
        sample["recording_time_start"] = row.get("recording_time_start", "")
        sample["recording_time_end"] = row.get("recording_time_end", "")

        # Context length for timestamp-to-index and oracle segment construction
        sample["context_length_samples"] = row.get("context_length_samples", 0)

        # Pass needle/difficulty metadata for oracle classifier at evaluation
        sample["needles"] = row.get("needles", "[]")
        sample["difficulty_config"] = row.get("difficulty_config", "{}")

        return sample
