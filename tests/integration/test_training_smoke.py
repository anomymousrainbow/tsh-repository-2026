# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Integration smoke tests: train refactored models end-to-end on har_cot.

These tests verify that forward pass, backward pass, validation generation,
and checkpointing all work post-refactor. They are slow (~2-5 min per model)
and require a GPU with the har_cot dataset downloaded.

Run with:
    .venv/bin/python3 -m pytest tests/integration/test_training_smoke.py -v -m integration
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PYTHON = str(PROJECT_ROOT / ".venv" / "bin" / "python3")
MAIN = str(PROJECT_ROOT / "main.py")

SMOKE_CONFIGS = [
    "configs/tests/smoke_chatts.yaml",
    "configs/tests/smoke_itformer.yaml",
    "configs/tests/smoke_deep_fusion.yaml",
    "configs/tests/smoke_mamba_fusion.yaml",
    "configs/tests/smoke_flamingo_mamba.yaml",
]


def _unique_run_name(config_path: str) -> str:
    """Generate a unique run name from config path + uuid."""
    stem = Path(config_path).stem
    return f"test_{stem}_{uuid.uuid4().hex[:8]}"


@pytest.mark.integration
@pytest.mark.parametrize("config_path", SMOKE_CONFIGS, ids=[Path(c).stem for c in SMOKE_CONFIGS])
def test_training_smoke(config_path: str, tmp_path: Path):
    """Train a model for 2 epochs on har_cot and verify outputs."""
    run_name = _unique_run_name(config_path)
    # Output will be at results/har_cot/<run_name>
    output_dir = PROJECT_ROOT / "results" / "har_cot" / run_name

    try:
        result = subprocess.run(
            [
                PYTHON,
                MAIN,
                "--config",
                config_path,
                "--no-wandb",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=600,  # 10 min timeout
            env={
                **dict(__import__("os").environ),
                # Override run_name via env — but since we can't, we'll check
                # the default run_name from the config and clean up
                "TSLM_RUN_NAME": run_name,
            },
        )

        # Print stdout/stderr for debugging on failure
        if result.returncode != 0:
            print("STDOUT:", result.stdout[-3000:] if len(result.stdout) > 3000 else result.stdout)
            print("STDERR:", result.stderr[-3000:] if len(result.stderr) > 3000 else result.stderr)

        assert result.returncode == 0, f"Training failed with exit code {result.returncode}"

        # The run_name comes from the config (e.g. smoke_deep_fusion)
        # Find the actual output directory
        config_stem = Path(config_path).stem
        har_cot_dir = PROJECT_ROOT / "results" / "har_cot"
        # Look for directories matching the config name pattern
        candidates = sorted(har_cot_dir.glob(f"{config_stem}*"))
        assert len(candidates) >= 1, f"No output directory found matching {config_stem}* in {har_cot_dir}"
        actual_output_dir = candidates[-1]  # Take the most recent

        # --- Verify history.json ---
        history_path = actual_output_dir / "history.json"
        assert history_path.exists(), f"history.json not found at {history_path}"

        with open(history_path) as f:
            history = json.load(f)

        # train_loss is non-empty and finite
        assert len(history["train_loss"]) > 0, "train_loss is empty"
        for loss in history["train_loss"]:
            assert math.isfinite(loss), f"Non-finite train_loss: {loss}"

        # val_loss is non-empty and finite
        assert len(history["val_loss"]) > 0, "val_loss is empty"
        for loss in history["val_loss"]:
            assert math.isfinite(loss), f"Non-finite val_loss: {loss}"

        # best_val_loss is finite
        assert math.isfinite(history["best_val_loss"]), "best_val_loss is not finite"

        # test_loss is finite
        assert math.isfinite(history["test_loss"]), "test_loss is not finite"

        # --- Verify output_logs ---
        output_logs_dir = actual_output_dir / "output_logs"
        val_logs = list(output_logs_dir.glob("val_epoch_*.json"))
        assert len(val_logs) > 0, "No validation output logs found"

        test_logs = list(output_logs_dir.glob("test_epoch_*.json"))
        assert len(test_logs) > 0, "No test output logs found"

        # --- Verify checkpoint ---
        checkpoint_path = actual_output_dir / "checkpoints" / "best_model.pt"
        assert checkpoint_path.exists(), f"Best model checkpoint not found at {checkpoint_path}"

    finally:
        # Clean up: remove the output directory
        if output_dir.exists():
            shutil.rmtree(output_dir, ignore_errors=True)
        # Also clean up the actual output dir (config-named)
        config_stem = Path(config_path).stem
        har_cot_dir = PROJECT_ROOT / "results" / "har_cot"
        for d in har_cot_dir.glob(f"{config_stem}*"):
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
