#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-4.0
"""
GRPO training script for AFLEC.

Loads an SFT-trained AFLEC model, creates a frozen reference copy, and runs
Group Relative Policy Optimization with real classifier calls during rollouts.

Usage:
    python3 scripts/train_grpo.py --config configs/grpo/aflec_chronos2_qwen.yaml

Prerequisites:
    - SFT-trained AFLEC model (from main.py --config configs/ts_haystack_full/aflec_chronos2_qwen.yaml)
    - Trained HAR classifier (from scripts/train_classifier.py)
"""

from __future__ import annotations

import argparse
import json
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.datasets.registry import get_dataset_class
from src.models.registry import get_model_class
from src.training.grpo import GRPOTrainer, aflec_reward
from src.training.logging import ExperimentLogger
from src.utils.config import ExperimentConfig


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    parser = argparse.ArgumentParser(description="GRPO training for AFLEC")
    parser.add_argument("--config", type=str, required=True, help="Path to GRPO YAML config")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging")
    args = parser.parse_args()

    config = ExperimentConfig.from_yaml(args.config)
    if args.no_wandb:
        config.training.logging.wandb.enabled = False

    device = get_device()
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)

    output_dir = Path(config.runtime.output_dir) / config.runtime.run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("AFLEC GRPO Training")
    print("=" * 60)
    print(f"Config: {args.config}")
    print(f"Device: {device}")
    print(f"Output: {output_dir}")

    # ---- Load policy model ----
    print("\nLoading policy model...")
    model_cls = get_model_class(config.model.architecture)
    policy = model_cls.from_config(config, device).to(device)

    # Load SFT checkpoint
    resume_from = config.runtime.resume_from
    if resume_from:
        print(f"Loading SFT checkpoint: {resume_from}")
        policy.load_from_file(resume_from)
    else:
        print("Warning: No resume_from specified — starting from scratch")

    # Configure LoRA / trainable params
    from scripts.train import configure_training_mode
    param_groups = configure_training_mode(policy, config)

    trainable_params = sum(p.numel() for group in param_groups.values() for p in group)
    total_params = sum(p.numel() for p in policy.parameters())
    print(f"Trainable: {trainable_params:,} / {total_params:,}")

    # ---- Create frozen reference model ----
    print("\nCreating frozen reference model...")
    ref = deepcopy(policy)
    ref.requires_grad_(False)
    ref.eval()

    # ---- Load dataset ----
    print("\nLoading dataset...")
    dataset_cls = get_dataset_class(config.dataset.name)
    eos_token = policy.get_eos_token()

    train_ds = dataset_cls(
        split="train", EOS_TOKEN=eos_token,
        **config.dataset.extra_kwargs,
    )
    val_ds = dataset_cls(
        split="validation", EOS_TOKEN=eos_token,
        **config.dataset.extra_kwargs,
    )
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=config.training.batch_size, shuffle=True,
        num_workers=config.training.dataloader.num_workers,
        collate_fn=lambda x: x,  # keep as list of dicts
    )

    # ---- GRPO config ----
    grpo_config = config.model.extra_kwargs.get("grpo", {})
    if not grpo_config:
        # Fallback: check top-level config
        grpo_config = getattr(config, "grpo", {})
        if not isinstance(grpo_config, dict):
            grpo_config = {}

    group_size = grpo_config.get("group_size", 4)
    kl_coeff = grpo_config.get("kl_coeff", 0.1)
    temperature = grpo_config.get("temperature", 0.7)
    max_new_tokens = grpo_config.get("max_new_tokens", 1000)
    reward_weights = grpo_config.get("reward_weights")

    print(f"\nGRPO config:")
    print(f"  group_size={group_size}, kl_coeff={kl_coeff}, temperature={temperature}")
    print(f"  max_new_tokens={max_new_tokens}")
    if reward_weights:
        print(f"  reward_weights={reward_weights}")

    trainer = GRPOTrainer(
        policy_model=policy,
        ref_model=ref,
        reward_fn=aflec_reward,
        group_size=group_size,
        kl_coeff=kl_coeff,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        reward_weights=reward_weights,
    )

    # ---- Optimizer ----
    lr = config.training.learning_rate.get("default", 1e-5)
    optimizer = torch.optim.AdamW(
        [p for group in param_groups.values() for p in group if p.requires_grad],
        lr=lr,
        weight_decay=config.training.weight_decay,
    )

    # ---- Logger ----
    logger = ExperimentLogger(config, output_dir)

    # ---- Training loop ----
    num_epochs = config.training.num_epochs
    global_step = 0
    best_reward = -float("inf")

    print(f"\nTraining for {num_epochs} epochs...")
    for epoch in range(1, num_epochs + 1):
        epoch_metrics = {"loss": 0, "mean_reward": 0, "kl": 0}
        n_steps = 0

        for batch_samples in tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}"):
            # Prepare batch for the policy model
            batch = policy.prepare_batch(batch_samples, training=False)

            metrics = trainer.train_step(batch, batch_samples, optimizer)
            global_step += 1
            n_steps += 1

            for k in epoch_metrics:
                epoch_metrics[k] += metrics.get(k, 0)

            if global_step % 10 == 0:
                print(
                    f"  step {global_step}: "
                    f"loss={metrics['loss']:.4f}, "
                    f"reward={metrics['mean_reward']:.3f}, "
                    f"kl={metrics['kl']:.4f}"
                )

            logger.log_step(metrics, global_step, prefix="grpo")

        # Epoch summary
        for k in epoch_metrics:
            epoch_metrics[k] /= max(n_steps, 1)

        print(
            f"\nEpoch {epoch}: "
            f"avg_loss={epoch_metrics['loss']:.4f}, "
            f"avg_reward={epoch_metrics['mean_reward']:.3f}, "
            f"avg_kl={epoch_metrics['kl']:.4f}"
        )

        logger.log_epoch(epoch_metrics, epoch, prefix="grpo")

        # Save best
        if epoch_metrics["mean_reward"] > best_reward:
            best_reward = epoch_metrics["mean_reward"]
            save_path = output_dir / "best_model.pt"
            policy.store_to_file(str(save_path))
            print(f"  New best reward: {best_reward:.3f} — saved to {save_path}")

    # Save final
    final_path = output_dir / "final_model.pt"
    policy.store_to_file(str(final_path))

    results = {
        "best_reward": best_reward,
        "final_step": global_step,
        "config": args.config,
    }
    with open(output_dir / "grpo_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nGRPO training complete. Best reward: {best_reward:.3f}")
    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
