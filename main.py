#!/usr/bin/env python3
"""TSLM-Bench entry point.

Routes to curriculum training or standard training based on config contents.

Usage:
    python main.py --config configs/experiments/ts_haystack_llama.yaml
    python main.py --config configs/experiments/ts_haystack_llama.yaml --no-wandb
    python main.py --config configs/curriculum/flamingo_chronos2_qwen.yaml
    python main.py --config configs/curriculum/flamingo_chronos2_qwen.yaml --resume-stage 1
"""

import argparse
import sys

from src.utils.config import load_yaml


def main():
    # Minimal parse to peek at config and decide routing
    parser = argparse.ArgumentParser(description="TSLM-Bench entry point")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--resume-stage", type=int, default=0)
    args = parser.parse_args()

    # Peek at raw YAML to check for curriculum mode
    raw = load_yaml(args.config)
    curriculum = raw.get("curriculum", {})
    is_curriculum = isinstance(curriculum, dict) and curriculum.get("enabled", False)

    if is_curriculum:
        from scripts.curriculum_train import curriculum_train
        curriculum_train(args.config, no_wandb=args.no_wandb, resume_stage=args.resume_stage)
    else:
        from scripts.train import main as train_main
        # Reconstruct sys.argv for train.py's argparse
        sys.argv = ["main.py", "--config", args.config]
        if args.no_wandb:
            sys.argv.append("--no-wandb")
        train_main()


if __name__ == "__main__":
    main()
