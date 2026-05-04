# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-FileCopyrightText: 2026 Anonymous Authors
#
# SPDX-License-Identifier: CC-BY-NC-4.0

"""
Capture-24 Curriculum QADataset for context length curriculum learning.

This module provides a QADataset subclass that loads Capture-24 classification data
for curriculum learning experiments with OpenTSLM-Flamingo. It supports:
- Single context length selection
- Sampling limits per split
- Stratified sampling for class balance
- WillettsSpecific2018 label scheme (10 classes)
"""

import random
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Tuple

import numpy as np
import polars as pl
import torch
from datasets import Dataset

from src.prompt.text_time_series_prompt import TextTimeSeriesPrompt
from src.datasets.qa_base import QADataset
from src.datasets.capture24.classification import CLASSIFICATION_DIR

# Axis labels matching HAR format
TIME_SERIES_LABELS = [
    "The following is the accelerometer data on the x-axis",
    "The following is the accelerometer data on the y-axis",
    "The following is the accelerometer data on the z-axis",
]

# WillettsSpecific2018 labels (10 classes)
WILLETTS_SPECIFIC_2018_LABELS = [
    "bicycling",
    "household-chores",
    "manual-work",
    "mixed-activity",
    "sitting",
    "sleep",
    "sports",
    "standing",
    "vehicle",
    "walking",
]

# Default data directory (reuse the canonical path from classification.py)
DEFAULT_DATA_DIR = Path(CLASSIFICATION_DIR)


def format_window_size(window_size_s: float) -> str:
    """Format window size for directory name (e.g., 2.56 -> '2_56s', 10 -> '10s')."""
    if window_size_s == int(window_size_s):
        return f"{int(window_size_s)}s"
    else:
        return f"{str(window_size_s).replace('.', '_')}s"


class Capture24CurriculumQADataset(QADataset):
    """
    QADataset subclass for Capture-24 curriculum learning on classification.

    Loads classification data for a specific context length with optional sampling
    and stratification for balanced training.

    Args:
        split: Dataset split to load ("train", "test", or "validation")
        EOS_TOKEN: End-of-sequence token for the model
        context_length_seconds: Window size in seconds (e.g., 2.56, 10, 30, 60, 300)
        effective_hz: Effective sampling frequency in Hz (default: 50)
        label_scheme: Label scheme to use (default: "WillettsSpecific2018")
        max_samples: Maximum samples to load (default: None = all)
        stratified: Whether to use stratified sampling (default: True)
        seed: Random seed for sampling (default: 42)
        data_dir: Directory containing classification data (default: auto-detected)
        format_sample_str: If True, format samples as strings (default: False)
        time_series_format_function: Optional function to format time series as strings

    Example:
        >>> dataset = Capture24CurriculumQADataset(
        ...     split="train",
        ...     EOS_TOKEN="",
        ...     context_length_seconds=2.56,
        ...     max_samples=70000,
        ...     stratified=True,
        ... )
        >>> print(f"Dataset size: {len(dataset)}")
    """

    # Class-level cache for loaded data (keyed by config tuple)
    _data_cache: Dict[tuple, Dict[str, Dataset]] = {}

    def __init__(
        self,
        split: Literal["train", "test", "validation"],
        EOS_TOKEN: str,
        context_length_seconds: float = 2.56,
        effective_hz: int = 50,
        label_scheme: str = "WillettsSpecific2018",
        max_samples: Optional[int] = None,
        stratified: bool = True,
        seed: int = 42,
        data_dir: Optional[Path] = None,
        format_sample_str: bool = False,
        time_series_format_function: Callable[[np.ndarray], str] | None = None,
    ):
        # Store config BEFORE calling super().__init__() because
        # _load_splits() is called in the parent constructor
        self.context_length_seconds = context_length_seconds
        self.effective_hz = effective_hz
        self.label_scheme = label_scheme
        self.max_samples = max_samples
        self.stratified = stratified
        self.seed = seed
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        self._split = split

        # Set random seed
        random.seed(seed)
        np.random.seed(seed)

        super().__init__(
            split, EOS_TOKEN, format_sample_str, time_series_format_function
        )

    def _get_cache_key(self) -> tuple:
        """Generate cache key for current configuration."""
        return (
            self.context_length_seconds,
            self.effective_hz,
            self.label_scheme,
            self.max_samples,
            self.stratified,
            self.seed,
            str(self.data_dir),
        )

    def _load_parquet(self, split: str) -> pl.DataFrame:
        """Load parquet file for a specific split."""
        # Map "validation" to "val" for filesystem
        fs_split = "val" if split == "validation" else split

        window_str = format_window_size(self.context_length_seconds)
        data_path = (
            self.data_dir
            / f"{window_str}_{self.effective_hz}hz"
            / self.label_scheme
            / fs_split
            / "data.parquet"
        )

        if not data_path.exists():
            raise FileNotFoundError(
                f"Classification data not found at {data_path}. "
                f"Ensure the data has been generated for context_length={self.context_length_seconds}s"
            )

        return pl.read_parquet(data_path)

    def _stratified_sample(
        self, df: pl.DataFrame, max_samples: int
    ) -> pl.DataFrame:
        """Perform stratified sampling to maintain class balance."""
        labels = df["label"].to_list()
        indices_by_label = defaultdict(list)

        for idx, label in enumerate(labels):
            indices_by_label[label].append(idx)

        num_classes = len(indices_by_label)
        samples_per_class = max_samples // num_classes
        remaining = max_samples % num_classes

        selected_indices = []
        for i, (label, indices) in enumerate(sorted(indices_by_label.items())):
            # Distribute remaining samples to first few classes
            n_samples = samples_per_class + (1 if i < remaining else 0)

            if len(indices) <= n_samples:
                selected_indices.extend(indices)
            else:
                random.shuffle(indices)
                selected_indices.extend(indices[:n_samples])

        return df[selected_indices]

    def _random_sample(self, df: pl.DataFrame, max_samples: int) -> pl.DataFrame:
        """Perform random sampling."""
        if len(df) <= max_samples:
            return df

        indices = list(range(len(df)))
        random.shuffle(indices)
        return df[indices[:max_samples]]

    def _load_splits(self) -> Tuple[Dataset, Dataset, Dataset]:
        """
        Load the Capture-24 classification dataset splits.

        Returns:
            Tuple of (train, validation, test) HuggingFace Dataset objects
        """
        cache_key = self._get_cache_key()

        # Check cache
        if cache_key in self.__class__._data_cache:
            cached = self.__class__._data_cache[cache_key]
            return (cached["train"], cached["validation"], cached["test"])

        datasets = {}

        for split in ["train", "validation", "test"]:
            try:
                df = self._load_parquet(split)
                original_count = len(df)

                # Apply sampling if needed
                if self.max_samples is not None and len(df) > self.max_samples:
                    if self.stratified:
                        df = self._stratified_sample(df, self.max_samples)
                    else:
                        df = self._random_sample(df, self.max_samples)

                # Rename columns to match QADataset expected format
                df_renamed = df.rename({
                    "x": "x_axis",
                    "y": "y_axis",
                    "z": "z_axis",
                }).select(["x_axis", "y_axis", "z_axis", "label"])

                # Convert to HuggingFace Dataset
                pandas_df = df_renamed.to_pandas()
                hf_dataset = Dataset.from_pandas(pandas_df)
                datasets[split] = hf_dataset

                print(
                    f"  [{self.context_length_seconds}s] Loaded {split}: "
                    f"{len(hf_dataset)}/{original_count} samples"
                )

            except FileNotFoundError as e:
                print(f"Warning: {split} split not found: {e}")
                # Create empty dataset with correct schema
                import pandas as pd
                empty_df = pd.DataFrame({
                    "x_axis": pd.Series(dtype=object),
                    "y_axis": pd.Series(dtype=object),
                    "z_axis": pd.Series(dtype=object),
                    "label": pd.Series(dtype=str),
                })
                datasets[split] = Dataset.from_pandas(empty_df)

        # Cache the loaded data
        self.__class__._data_cache[cache_key] = datasets

        return (datasets["train"], datasets["validation"], datasets["test"])

    def _get_answer(self, row) -> str:
        """Return the label as the answer."""
        return row["label"]

    def _get_pre_prompt(self, _row) -> str:
        """Return the instruction text before the time series."""
        activities = ", ".join(WILLETTS_SPECIFIC_2018_LABELS)
        return f"""You are given accelerometer data in all three dimensions from a wrist-worn sensor. Your task is to classify the human activity being performed.

Available activity classes: {activities}

Analyze the patterns in the accelerometer data and determine which activity the person is performing."""

    def _get_post_prompt(self, _row) -> str:
        """Return the instruction text after the time series."""
        return """Based on the accelerometer data above, what activity is the person performing?

Answer with just the activity class name:"""

    def _get_text_time_series_prompt_list(self, row) -> List[TextTimeSeriesPrompt]:
        """
        Convert the time series data into TextTimeSeriesPrompt objects.

        Args:
            row: Dataset row containing x_axis, y_axis, z_axis

        Returns:
            List of TextTimeSeriesPrompt objects, one per axis
        """
        series = torch.tensor(
            [
                row["x_axis"],
                row["y_axis"],
                row["z_axis"],
            ],
            dtype=torch.float32,
        )

        # Normalize the data (matching HAR-CoT format)
        means = series.mean(dim=1, keepdim=True)
        stds = series.std(dim=1, keepdim=True)

        # Handle zero or very small standard deviations
        min_std = 1e-6
        stds = torch.clamp(stds, min=min_std)

        series_norm = (series - means) / stds

        prompts = []
        for time_series_label, time_series, mean, std in zip(
            TIME_SERIES_LABELS,
            series_norm.tolist(),
            means.squeeze().tolist(),
            stds.squeeze().tolist()
        ):
            # Include mean and std in the label for context
            text_prompt = f"{time_series_label}, it has mean {mean:.4f} and std {std:.4f}:"
            prompts.append(TextTimeSeriesPrompt(text_prompt, time_series))

        return prompts

    def get_labels(self) -> List[str]:
        """Return the list of class labels."""
        return WILLETTS_SPECIFIC_2018_LABELS

    def get_num_classes(self) -> int:
        """Return the number of classes."""
        return len(WILLETTS_SPECIFIC_2018_LABELS)

    def get_label_distribution(self) -> Dict[str, int]:
        """Get the label distribution for the current split."""
        if self._lazy_loading:
            labels = self._raw_dataset["label"]
        else:
            labels = [item.get("label", item.get("answer", "")) for item in self.dataset]

        distribution = defaultdict(int)
        for label in labels:
            distribution[label] += 1

        return dict(distribution)

    def _format_sample(self, row):
        """
        Format a sample for training, including raw data.

        Overrides the base class method to include raw accelerometer data
        and label in the formatted sample.
        """
        sample = super()._format_sample(row)
        sample["label"] = row["label"]
        sample["x_axis"] = row["x_axis"]
        sample["y_axis"] = row["y_axis"]
        sample["z_axis"] = row["z_axis"]
        return sample

    @classmethod
    def clear_cache(cls):
        """Clear the data cache to free memory."""
        cls._data_cache.clear()
        # Also clear parent class caches if they exist
        if hasattr(cls, "_raw_loaded"):
            delattr(cls, "_raw_loaded")
        if hasattr(cls, "_raw_train"):
            delattr(cls, "_raw_train")
        if hasattr(cls, "_raw_val"):
            delattr(cls, "_raw_val")
        if hasattr(cls, "_raw_test"):
            delattr(cls, "_raw_test")


def get_available_context_lengths(
    data_dir: Optional[Path] = None,
    label_scheme: str = "WillettsSpecific2018",
) -> List[float]:
    """
    Get list of available context lengths from the data directory.

    Args:
        data_dir: Directory containing classification data
        label_scheme: Label scheme to check for

    Returns:
        List of available context lengths in seconds
    """
    data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR

    if not data_dir.exists():
        return []

    context_lengths = []
    for subdir in sorted(data_dir.iterdir()):
        if subdir.is_dir() and not subdir.name.startswith("."):
            # Parse context length from directory name (e.g., "2_56s_50hz" or "10s_50hz")
            name = subdir.name
            if "_" in name:
                parts = name.split("_")
                if len(parts) >= 2:
                    size_part = parts[0]
                    if parts[1].startswith("56"):  # Handle 2_56s case
                        size_part = f"{parts[0]}.{parts[1].replace('s', '')}"
                        hz_part = parts[2] if len(parts) > 2 else ""
                    else:
                        size_part = parts[0].replace("s", "")
                        hz_part = parts[1]

                    try:
                        ctx_len = float(size_part)
                        # Check if label scheme exists
                        label_dir = subdir / label_scheme
                        if label_dir.exists():
                            context_lengths.append(ctx_len)
                    except ValueError:
                        continue

    return sorted(context_lengths)


if __name__ == "__main__":
    print("=" * 60)
    print("Capture-24 Curriculum QADataset Demo")
    print("=" * 60)

    # Check available context lengths
    print("\nAvailable context lengths:")
    available = get_available_context_lengths()
    print(f"  {available}")

    # Test loading a dataset
    context_length = 2.56
    max_samples = 1000

    print(f"\nLoading dataset:")
    print(f"  Context length: {context_length}s")
    print(f"  Max samples: {max_samples}")
    print(f"  Stratified: True")

    try:
        dataset = Capture24CurriculumQADataset(
            split="train",
            EOS_TOKEN="",
            context_length_seconds=context_length,
            max_samples=max_samples,
            stratified=True,
        )

        print(f"\nDataset loaded successfully!")
        print(f"  Size: {len(dataset)}")
        print(f"  Labels: {dataset.get_labels()}")

        # Show label distribution
        dist = dataset.get_label_distribution()
        print(f"\nLabel distribution:")
        for label, count in sorted(dist.items()):
            print(f"  {label}: {count} ({100*count/len(dataset):.1f}%)")

        # Show sample
        if len(dataset) > 0:
            sample = dataset[0]
            print(f"\nSample keys: {list(sample.keys())}")
            print(f"Answer: {sample['answer']}")
            if "time_series" in sample:
                for i, ts in enumerate(sample["time_series"]):
                    print(f"  Axis {i}: length={len(ts)}")

    except FileNotFoundError as e:
        print(f"\nDataset not found: {e}")

    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)
