#!/usr/bin/env python3
"""
Curriculum training orchestrator for TSLM-Bench.

Loops over curriculum stages, calling ``train()`` for each. Each stage is a
full training run (train + val + test) that produces its own W&B run and
checkpoint directory.

Usage:
    python scripts/curriculum_train.py --config configs/curriculum/flamingo_chronos2_qwen.yaml
    python scripts/curriculum_train.py --config configs/curriculum/flamingo_chronos2_qwen.yaml --no-wandb
    python scripts/curriculum_train.py --config configs/curriculum/flamingo_chronos2_qwen.yaml --resume-stage 1
"""

import argparse
import copy
import json
import time
from datetime import datetime
from pathlib import Path

from src.utils.config import ExperimentConfig, load_yaml, merge_configs

from scripts.train import train


def _clear_dataset_caches() -> None:
    """Clear class-level caches on dataset classes so fresh data is loaded.

    Resets cache attributes to their default values rather than deleting them,
    since dataset classes check these attributes directly (not with hasattr).
    """
    from src.datasets.registry import DATASET_REGISTRY

    for cls in DATASET_REGISTRY.values():
        # _cached_config: Optional[tuple] = None — guards against config mismatch
        if "_cached_config" in cls.__dict__:
            cls._cached_config = None

        # _raw_loaded: bool — set by QADataset base class on first load
        if hasattr(cls, "_raw_loaded"):
            try:
                delattr(cls, "_raw_loaded")
            except (AttributeError, TypeError):
                pass

        # _data_cache: dict — used by curriculum_dataset
        if "_data_cache" in cls.__dict__ and isinstance(cls._data_cache, dict):
            cls._data_cache.clear()

        # clear_cache() classmethod — some datasets provide their own
        if hasattr(cls, "clear_cache") and callable(cls.clear_cache):
            try:
                cls.clear_cache()
            except Exception:
                pass


def _find_best_checkpoint(run_name: str, output_dir: Path, dataset_name: str) -> str | None:
    """Find best_model.pt from a previous stage's output directory."""
    best_path = output_dir / dataset_name / run_name / "checkpoints" / "best_model.pt"
    if best_path.exists():
        return str(best_path)
    return None


def build_stage_config(
    base_dict: dict,
    stage: dict,
    base_run_name: str,
    resume_from: str | None,
    wandb_group: str | None,
) -> ExperimentConfig:
    """Build an ExperimentConfig for a single curriculum stage.

    Deep-merges stage overrides into a copy of the base config dict, then
    sets runtime fields for resume and naming.
    """
    stage_name = stage["name"]
    stage_overrides = {k: v for k, v in stage.items() if k != "name"}

    # Deep-merge stage overrides into base config
    stage_dict = merge_configs(copy.deepcopy(base_dict), stage_overrides)

    # Set stage-specific runtime fields
    stage_dict.setdefault("runtime", {})
    stage_dict["runtime"]["run_name"] = f"{base_run_name}_{stage_name}"

    if resume_from:
        stage_dict["runtime"]["resume_from"] = resume_from
        stage_dict["runtime"]["resume_weights_only"] = True

    # Set wandb group so all stages are grouped together
    if wandb_group:
        stage_dict.setdefault("training", {}).setdefault("logging", {}).setdefault("wandb", {})
        stage_dict["training"]["logging"]["wandb"]["group"] = wandb_group

    return ExperimentConfig.from_dict(stage_dict)


def curriculum_train(config_path: str, no_wandb: bool = False, resume_stage: int = 0) -> dict:
    """Run curriculum training.

    Args:
        config_path: Path to curriculum YAML config.
        no_wandb: Disable W&B logging.
        resume_stage: Skip stages before this index (0-based). The script
            discovers the best checkpoint from stage ``resume_stage - 1``
            to resume from.

    Returns:
        Summary dictionary with per-stage results.
    """
    raw_config = load_yaml(config_path)

    # Extract curriculum section
    curriculum = raw_config.pop("curriculum", {})
    if not curriculum.get("enabled", False):
        raise ValueError("curriculum.enabled must be true in the config")

    stages = curriculum.get("stages", [])
    if not stages:
        raise ValueError("curriculum.stages must be a non-empty list")

    initial_checkpoint = curriculum.get("initial_checkpoint")
    wandb_group = curriculum.get("wandb_group")

    # The remaining dict (without 'curriculum') is the base experiment config
    base_dict = raw_config
    base_run_name = base_dict.get("runtime", {}).get("run_name", base_dict.get("name", "curriculum"))
    dataset_name = base_dict.get("dataset", {}).get("name", "ts_haystack_cot")
    output_dir = Path(base_dict.get("runtime", {}).get("output_dir", "results"))

    # Apply --no-wandb override
    if no_wandb:
        base_dict.setdefault("training", {}).setdefault("logging", {}).setdefault("wandb", {})
        base_dict["training"]["logging"]["wandb"]["enabled"] = False

    print("=" * 70)
    print("CURRICULUM TRAINING")
    print("=" * 70)
    print(f"  Config: {config_path}")
    print(f"  Stages: {len(stages)}")
    for i, s in enumerate(stages):
        marker = " <-- resume" if i == resume_stage and resume_stage > 0 else ""
        print(f"    [{i}] {s['name']}{marker}")
    if initial_checkpoint:
        print(f"  Initial checkpoint: {initial_checkpoint}")
    if wandb_group:
        print(f"  W&B group: {wandb_group}")
    print()

    # Track results
    results = {
        "config_path": config_path,
        "start_time": datetime.now().isoformat(),
        "stages": [],
    }

    prev_checkpoint = initial_checkpoint

    for stage_idx, stage in enumerate(stages):
        stage_name = stage["name"]

        # Skip completed stages when resuming
        if stage_idx < resume_stage:
            # Try to find the checkpoint from this stage for chain continuity
            run_name = f"{base_run_name}_{stage_name}"
            found = _find_best_checkpoint(run_name, output_dir, dataset_name)
            if found:
                prev_checkpoint = found
                print(f"[Stage {stage_idx}] {stage_name} — SKIPPED (found checkpoint: {found})")
            else:
                print(f"[Stage {stage_idx}] {stage_name} — SKIPPED (no checkpoint found)")
            results["stages"].append({
                "name": stage_name,
                "status": "skipped",
                "checkpoint": found,
            })
            continue

        print("=" * 70)
        print(f"[Stage {stage_idx}/{len(stages) - 1}] {stage_name}")
        print("=" * 70)

        # Clear dataset caches so fresh data is loaded for this stage
        _clear_dataset_caches()

        # Build stage config
        stage_config = build_stage_config(
            base_dict=base_dict,
            stage=stage,
            base_run_name=base_run_name,
            resume_from=prev_checkpoint,
            wandb_group=wandb_group,
        )

        stage_start = time.time()

        try:
            history = train(stage_config)
            stage_time = time.time() - stage_start

            # Find best checkpoint from this stage
            stage_run_name = f"{base_run_name}_{stage_name}"
            best_ckpt = _find_best_checkpoint(stage_run_name, output_dir, dataset_name)
            prev_checkpoint = best_ckpt

            stage_result = {
                "name": stage_name,
                "status": "completed",
                "checkpoint": best_ckpt,
                "time_seconds": stage_time,
                "best_epoch": history.get("best_epoch"),
                "best_val_loss": history.get("best_val_loss"),
                "test_loss": history.get("test_loss"),
            }
            # Include any test metric
            for key in history:
                if key.startswith("test_") and key != "test_loss":
                    stage_result[key] = history[key]

            results["stages"].append(stage_result)

            print(f"\n[Stage {stage_idx}] {stage_name} — COMPLETED in {stage_time:.1f}s")
            print(f"  Best val loss: {history.get('best_val_loss', 'N/A')}")
            print(f"  Checkpoint: {best_ckpt}")

        except Exception as e:
            stage_time = time.time() - stage_start
            print(f"\n[Stage {stage_idx}] {stage_name} — FAILED: {e}")
            results["stages"].append({
                "name": stage_name,
                "status": "failed",
                "error": str(e),
                "time_seconds": stage_time,
            })
            raise

    results["end_time"] = datetime.now().isoformat()

    # Save curriculum summary
    summary_dir = output_dir / dataset_name
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = summary_dir / f"curriculum_summary_{base_run_name}.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nCurriculum summary saved to: {summary_path}")

    # Print final summary
    print("\n" + "=" * 70)
    print("CURRICULUM TRAINING COMPLETE")
    print("=" * 70)
    for sr in results["stages"]:
        status = sr["status"].upper()
        extra = ""
        if sr["status"] == "completed":
            extra = f" — val_loss={sr.get('best_val_loss', 'N/A')}"
        print(f"  {sr['name']}: {status}{extra}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Curriculum training for TSLM-Bench")
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to curriculum YAML config",
    )
    parser.add_argument(
        "--no-wandb", action="store_true",
        help="Disable W&B logging",
    )
    parser.add_argument(
        "--resume-stage", type=int, default=0,
        help="Resume from this stage index (0-based), skipping earlier stages",
    )
    args = parser.parse_args()

    curriculum_train(args.config, no_wandb=args.no_wandb, resume_stage=args.resume_stage)


if __name__ == "__main__":
    main()
