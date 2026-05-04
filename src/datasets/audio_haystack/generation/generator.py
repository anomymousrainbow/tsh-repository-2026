#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Audio-Haystack Stage-2 generation orchestrator.

For each ``(context_seconds, split, task)``:

  1. Skip if the task's ``supports_context_length`` returns False.
  2. Build the soundscape pool for ``(context_seconds, split)`` if not cached.
  3. Instantiate the task generator and run ``generate_dataset``.
  4. Write the parquet shard at
     ``<output_dir>/<context_dir>/<task>/<split>/data.parquet``.

The per-(task, ctx, split) sample target is
``len(pool) * n_qa_per_soundscape``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from src.datasets.audio_haystack.core.prompt_templates import AudioPromptTemplateBank
from src.datasets.audio_haystack.core.seed_manager import SeedManager
from src.datasets.audio_haystack.core.soundscape_sampler import SoundscapeSampler
from src.datasets.audio_haystack.core.timeline_builder import build_pool
from src.datasets.audio_haystack.generation.config import (
    DEFAULT_CONFIG_PATH,
    AudioGenerationConfig,
)
from src.datasets.audio_haystack.loader import (
    SUBROOT_ANOMALY,
    SUBROOT_NORMAL,
    context_seconds_to_dir,
)
from src.datasets.audio_haystack.tasks import (
    ACTIVE_TASKS,
    get_task_generator,
    list_available_tasks,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Audio-Haystack QA shards from the Stage-1 soundscape pool."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Generation YAML config (default: bundled).",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help='Task names to generate. Use "all" for the eight active tasks.',
    )
    parser.add_argument(
        "--contexts",
        type=int,
        nargs="*",
        default=None,
        help="Override context lengths (seconds).",
    )
    parser.add_argument(
        "--splits",
        nargs="*",
        default=None,
        help="Override splits.",
    )
    parser.add_argument(
        "--max-samples-per-cell",
        type=int,
        default=None,
        help="Cap samples per (task, ctx, split). Useful for smoke runs.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Output root for parquet shards (default: from config).",
    )
    parser.add_argument(
        "--audio-output-root",
        type=Path,
        default=None,
        help="Stage-1 normal-pool root (default: from config).",
    )
    parser.add_argument(
        "--anomaly-audio-output-root",
        type=Path,
        default=None,
        help="Stage-1 anomaly-pool root (default: from config). Pass an empty "
             "string to disable the anomaly tasks.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = AudioGenerationConfig.from_yaml(args.config)
    if args.output_root is not None:
        cfg.output_dir = args.output_root
    if args.audio_output_root is not None:
        cfg.audio_output_root = args.audio_output_root
    if args.anomaly_audio_output_root is not None:
        cfg.anomaly_audio_output_root = args.anomaly_audio_output_root

    enabled = cfg.get_enabled_tasks() or list(ACTIVE_TASKS)
    if args.tasks:
        if any(t == "all" for t in args.tasks):
            requested = list(ACTIVE_TASKS)
        else:
            requested = [t for t in args.tasks if t]
        available = set(list_available_tasks())
        unknown = sorted(set(requested) - available)
        if unknown:
            raise ValueError(f"Unknown tasks: {unknown}. Available: {sorted(available)}")
        enabled = requested

    contexts = list(args.contexts) if args.contexts else list(cfg.context_lengths_seconds)
    splits = list(args.splits) if args.splits else list(cfg.splits)

    template_bank = AudioPromptTemplateBank()
    seed_manager = SeedManager(master_seed=cfg.seed)

    print("Audio-Haystack Stage-2 generator")
    print(f"  config       = {args.config}")
    print(f"  tasks        = {enabled}")
    print(f"  contexts (s) = {contexts}")
    print(f"  splits       = {splits}")
    print(f"  audio root   = {cfg.audio_output_root}")
    print(f"  anomaly root = {cfg.anomaly_audio_output_root}")
    print(f"  output       = {cfg.output_dir}")
    print(f"  n_qa/scape   = {cfg.n_qa_per_soundscape}")

    if args.dry_run:
        print("[DRY RUN] no generation performed.")
        return

    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    all_stats: List[Dict] = []

    anomaly_task_names = {"anomaly_detection", "anomaly_localization"}

    for ctx_s in contexts:
        ctx_dir_name = context_seconds_to_dir(ctx_s)
        for split in splits:
            try:
                pool = build_pool(
                    ctx_s,
                    split,
                    output_root=cfg.audio_output_root,
                    audio_subroot=SUBROOT_NORMAL,
                )
            except Exception as exc:  # noqa: BLE001 — surface and continue
                print(f"  [skip] pool build failed for ctx={ctx_s}s split={split}: {exc}")
                continue
            if not pool:
                print(f"  [skip] empty pool for ctx={ctx_s}s split={split}")
                continue
            sampler = SoundscapeSampler(pool)

            anomaly_sampler = None
            anom_root = cfg.anomaly_audio_output_root
            if anom_root is not None:
                try:
                    anom_pool = build_pool(
                        ctx_s,
                        split,
                        output_root=anom_root,
                        audio_subroot=SUBROOT_ANOMALY,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(
                        f"  [warn] anomaly pool build failed for ctx={ctx_s}s split={split}: {exc}"
                    )
                    anom_pool = []
                if anom_pool:
                    anomaly_sampler = SoundscapeSampler(anom_pool)

            n_target = max(1, cfg.n_qa_per_soundscape * sampler.n_soundscapes)
            if args.max_samples_per_cell is not None:
                n_target = min(n_target, max(0, int(args.max_samples_per_cell)))

            for task_name in enabled:
                TaskClass = get_task_generator(task_name)
                if not TaskClass.supports_context_length(ctx_s):
                    continue
                task_cfg = cfg.get_task_config(task_name)

                # Anomaly tasks need a non-empty anomaly pool; skip cleanly
                # if it's missing rather than emitting a degraded shard.
                if task_name in anomaly_task_names and anomaly_sampler is None:
                    print(
                        f"  [skip] {task_name} ctx={ctx_s}s split={split}: anomaly pool empty"
                    )
                    continue

                output_path = (
                    cfg.output_dir / ctx_dir_name / task_name / split / "data.parquet"
                )
                if output_path.exists() and not args.overwrite:
                    print(f"  [skip] {output_path} exists (use --overwrite to rebuild)")
                    continue

                generator = TaskClass(
                    sampler=sampler,
                    template_bank=template_bank,
                    seed_manager=seed_manager,
                    context_seconds=ctx_s,
                    split=split,
                    task_specific=task_cfg.task_specific,
                    anomaly_sampler=anomaly_sampler,
                )
                samples = generator.generate_dataset(n_samples=n_target, verbose=False)
                saved_path = generator.save_dataset(
                    samples=samples,
                    output_root=cfg.output_dir,
                    context_dir=ctx_dir_name,
                )
                print(
                    f"  [{task_name:22}][{ctx_dir_name:>5}][{split:5}] "
                    f"target={n_target:5d}, generated={len(samples):5d} → {saved_path}"
                )
                all_stats.append(
                    {
                        "task": task_name,
                        "context_length_seconds": int(ctx_s),
                        "split": split,
                        "target": int(n_target),
                        "generated": int(len(samples)),
                        "path": str(saved_path),
                    }
                )

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(args.config),
        "seed": cfg.seed,
        "n_qa_per_soundscape": cfg.n_qa_per_soundscape,
        "tasks": enabled,
        "context_lengths_seconds": contexts,
        "splits": splits,
        "audio_output_root": str(cfg.audio_output_root),
        "output_dir": str(cfg.output_dir),
        "per_shard_stats": all_stats,
        "prompt_bank_version": AudioPromptTemplateBank.BANK_VERSION,
    }
    meta_path = cfg.output_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Generation complete. Metadata written to {meta_path}")


if __name__ == "__main__":
    sys.exit(main())
