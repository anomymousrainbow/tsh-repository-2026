#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-4.0
"""HTF beat classifier pretrained on LTAF + CPSC2021 + AFDB combined.

Eval is on LTAF held-out test (same as the LTAF-only HTF) so the metrics
are directly comparable.

Usage:
    .venv/bin/python scripts/train_ecg_beat_htf_multicorpus.py \
        --epochs 10 --batch-size 256 --lr 1e-3 \
        --corpora ltaf cpsc2021 afdb \
        --output-dir results/ecg_classifier/beats_htf_multicorpus
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.datasets.ltaf_haystack.rhythm_classifier_dataset import SPLIT_MANIFEST
from src.datasets.multi_corpus_beats import (
    MultiCorpusBeatsDataset,
    list_corpus_records,
)
from src.models.ts_llm.ecg_beat_htf import (
    BEAT_CLASS_NAMES,
    EcgBeatHTFClassifier,
)
from scripts.train_ecg_beat_htf import evaluate, train_one_epoch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", type=str, nargs="+",
                    default=["ltaf", "cpsc2021", "afdb"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--history-k", type=int, default=5)
    ap.add_argument("--negative-k", type=float, default=2.0)
    ap.add_argument("--time-channels", type=int, default=32)
    ap.add_argument("--freq-channels", type=int, default=32)
    ap.add_argument("--head-hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--class-weight-power", type=float, default=0.5)
    ap.add_argument("--class-weight-cap", type=float, default=10.0)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}, output: {output_dir}")

    with open(SPLIT_MANIFEST) as f:
        split = json.load(f)
    ltaf_train = split["train"]
    ltaf_val = split.get("validation", [])
    ltaf_test = split.get("test", [])
    print(f"LTAF: train={len(ltaf_train)}, val={len(ltaf_val)}, test={len(ltaf_test)}")

    # Train pool: LTAF train + LTAF val + ALL CPSC2021 + ALL AFDB.
    # Val/test stay on LTAF only (apples-to-apples with LTAF-only HTF).
    train_pool = {}
    for c in args.corpora:
        rids = list_corpus_records(c)
        if c == "ltaf":
            keep = set(ltaf_train + ltaf_val)
            rids = [r for r in rids if r in keep]
        train_pool[c] = rids
        print(f"  {c}: {len(rids)} records for train")

    print("\nBuilding train (multi-corpus)...")
    train_ds = MultiCorpusBeatsDataset(
        train_pool, history_k=args.history_k,
        negative_k=args.negative_k, base_seed=args.seed,
    )
    print(f"  Train entries: {len(train_ds)}")
    print(f"  Class counts: {dict(Counter(train_ds.labels.tolist()))}")

    print("\nBuilding val (LTAF only)...")
    val_ds = MultiCorpusBeatsDataset(
        {"ltaf": ltaf_val}, history_k=args.history_k,
        negative_k=args.negative_k, base_seed=args.seed + 1,
    )
    print(f"  Val entries: {len(val_ds)}")

    print("\nBuilding test (LTAF only)...")
    test_ds = MultiCorpusBeatsDataset(
        {"ltaf": ltaf_test}, history_k=args.history_k,
        negative_k=args.negative_k, base_seed=args.seed + 2,
    )
    print(f"  Test entries: {len(test_ds)}")

    num_classes = len(BEAT_CLASS_NAMES)
    label_counts = Counter(train_ds.labels.tolist())
    total = sum(label_counts.values())
    raw = [total / (num_classes * max(1, label_counts.get(i, 0))) for i in range(num_classes)]
    dampened = [w ** args.class_weight_power for w in raw]
    final = [min(args.class_weight_cap, w) for w in dampened]
    class_weights = torch.tensor(final, dtype=torch.float32).to(device)
    print(f"  class weights: {final}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True,
                            persistent_workers=args.num_workers > 0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True,
                             persistent_workers=args.num_workers > 0)

    model = EcgBeatHTFClassifier(
        num_classes=num_classes, class_names=BEAT_CLASS_NAMES,
        n_channels=2, window_samples=256,
        history_k=args.history_k, history_use_labels=True,
        time_base_channels=args.time_channels, freq_base_channels=args.freq_channels,
        head_hidden=args.head_hidden, dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nHTF params: {n_params:,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_f1 = -1.0
    best_epoch = 0
    history = []
    print("\nTraining...")
    for epoch in range(1, args.epochs + 1):
        train_ds.set_epoch(epoch)
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                     max_grad_norm=args.max_grad_norm)
        val = evaluate(model, val_loader, criterion, device, num_classes)
        scheduler.step()
        elapsed = time.time() - t0
        history.append({"epoch": epoch, "train_loss": train_loss, "val": val, "elapsed_s": elapsed})
        print(f"Epoch {epoch:3d}/{args.epochs} | train_loss={train_loss:.4f} | "
              f"val_acc={val['accuracy']:.4f} | val_bal={val['balanced_accuracy']:.4f} | "
              f"val_f1={val['macro_f1']:.4f} | per-class={[round(x,3) for x in val['per_class_f1']]} | "
              f"{elapsed:.1f}s", flush=True)
        if val["macro_f1"] > best_val_f1:
            best_val_f1 = val["macro_f1"]; best_epoch = epoch
            model.save(output_dir / "best_classifier.pt")

    print(f"\nBest val macro F1: {best_val_f1:.4f} at epoch {best_epoch}")

    print("\nLTAF test eval (best ckpt)...")
    best = EcgBeatHTFClassifier.load(output_dir / "best_classifier.pt", device=device)
    test = evaluate(best, test_loader, criterion, device, num_classes)
    print(f"\nTest Results (LTAF):")
    print(f"  Accuracy:          {test['accuracy']:.4f}")
    print(f"  Balanced Accuracy: {test['balanced_accuracy']:.4f}")
    print(f"  Macro F1:          {test['macro_f1']:.4f}")
    for name, f1 in zip(BEAT_CLASS_NAMES, test["per_class_f1"]):
        print(f"    {name}: F1={f1:.4f}")

    results = {
        "args": vars(args), "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "test_metrics": test, "history": history,
        "class_names": BEAT_CLASS_NAMES, "n_params": n_params,
        "corpora_record_counts": {c: len(rids) for c, rids in train_pool.items()},
    }
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults -> {output_dir}/results.json")


if __name__ == "__main__":
    main()
