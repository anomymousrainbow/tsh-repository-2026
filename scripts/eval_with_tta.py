#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Test-time augmentation (TTA) eval for the LTAF rhythm classifier.

For each test bout, evaluate the model on `n_views` random window-start
offsets, average softmax probabilities, then argmax. Each view uses a
different `base_seed` so the dataset draws different window positions.

This is the recommended evaluation for `RhythmResNet1D` (HF model
`rmxjck/ltaf-ecg-rhythm-classifier`): adds ~4 pp test macro F1 over
single-view eval at the cost of `n_views`× the inference compute.

Usage:
    .venv/bin/python3 scripts/eval_with_tta.py \
        --checkpoint results/ecg_classifier/sweep/c6_resnet1d_w10_e30_wide/best_classifier.pt \
        --window-seconds 10 --n-views 7 \
        --output results/ecg_classifier/sweep/c6_resnet1d_w10_e30_wide_tta.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader

from src.datasets.ltaf_haystack.loader import SOURCE_HZ
from src.datasets.ltaf_haystack.rhythm_classifier_dataset import (
    EcgRhythmsClassifierDataset,
    load_split_manifest,
)
from src.models.ts_llm.ecg_rhythm_scratch import RHYTHM_CLASS_NAMES_6, RhythmResNet1D


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--window-seconds", type=float, default=10.0)
    ap.add_argument("--n-views", type=int, default=7,
                    help="Number of random-offset views to average. 7 is the "
                         "production sweet spot; >16 plateaus.")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--output", type=str, required=True)
    ap.add_argument("--classes", type=str, nargs="+", default=RHYTHM_CLASS_NAMES_6)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    classes = list(args.classes)
    print(f"Classes ({len(classes)}): {classes}")

    model = RhythmResNet1D.load(args.checkpoint, device=device)
    model.eval()
    encoder_window = int(round(args.window_seconds * SOURCE_HZ))
    print(f"Loaded {model.__class__.__name__}: {model.num_classes} classes, "
          f"{sum(p.numel() for p in model.parameters()):,} params")

    test_records = load_split_manifest()["test"]

    all_probs = []
    labels = None
    for view in range(args.n_views):
        ds = EcgRhythmsClassifierDataset(
            test_records, window_seconds=args.window_seconds,
            encoder_window=encoder_window,
            base_seed=44 + view * 100, classes=classes,
        )
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
        probs_list, labels_list = [], []
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            probs_list.append(F.softmax(logits, dim=-1).cpu())
            labels_list.append(y.cpu())
        probs = torch.cat(probs_list, dim=0).numpy()
        labels_view = torch.cat(labels_list, dim=0).numpy()
        all_probs.append(probs)
        if labels is None:
            labels = labels_view
        v_f1 = float(f1_score(labels, probs.argmax(-1),
                              labels=list(range(len(classes))),
                              average="macro", zero_division=0))
        print(f"  view {view}: F1 = {v_f1:.4f}")

    avg = np.mean(all_probs, axis=0)
    preds = avg.argmax(-1)
    label_range = list(range(len(classes)))
    metrics = {
        "checkpoint": str(args.checkpoint),
        "n_views": args.n_views,
        "kept_classes": classes,
        "n_test": int(len(preds)),
        "accuracy": float((preds == labels).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, labels=label_range, average="macro", zero_division=0)),
        "per_class_f1": dict(zip(classes,
                                  f1_score(labels, preds, labels=label_range,
                                           average=None, zero_division=0).tolist())),
        "support_per_class": dict(zip(classes,
                                      [int((labels == i).sum()) for i in label_range])),
        "confusion_matrix": confusion_matrix(labels, preds, labels=label_range).tolist(),
    }
    print(f"\nTTA-{args.n_views} ensemble:")
    print(f"  acc = {metrics['accuracy']:.4f}")
    print(f"  bal = {metrics['balanced_accuracy']:.4f}")
    print(f"  F1   = {metrics['macro_f1']:.4f}")
    for c, f in metrics["per_class_f1"].items():
        print(f"    {c:6s}: F1={f:.4f}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
