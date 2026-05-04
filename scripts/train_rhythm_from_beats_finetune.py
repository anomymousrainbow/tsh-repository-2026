#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Fine-tune a multi-corpus-pretrained RhythmFromBeats on LTAF 6-class.

Loads the binary-pretrained checkpoint, swaps the head (binary → 6-class
keeping shared backbone), and fine-tunes on LTAF train+val.

Usage:
    .venv/bin/python scripts/train_rhythm_from_beats_finetune.py \
        --htf-checkpoint results/ecg_classifier/beats_htf_multicorpus/best_classifier.pt \
        --pretrained results/ecg_classifier/sweep/c2_rhythm_from_beats_pretrain/best_classifier.pt \
        --epochs 30 --batch-size 32 --lr 5e-4 \
        --output-dir results/ecg_classifier/sweep/c6_rhythm_from_beats_v2_ft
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
from src.models.ts_llm.ecg_beat_htf import EcgBeatHTFClassifier
from src.models.ts_llm.rhythm_from_beats import RhythmFromBeats
from scripts.train_rhythm_from_beats import (
    RhythmFromBeatsDataset,
    _embed_beats,
    evaluate,
    train_one_epoch,
)


def _load_pretrained_backbone(model: RhythmFromBeats, ckpt_path: str) -> int:
    """Copy `input_proj`, `pos_embed`, `blocks.*`, `norm.*` weights from the
    pretrained checkpoint. Skip `head.*` (it's a different output dim)."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    pre_sd = ckpt["state_dict"]
    cur_sd = model.state_dict()
    transferred = 0; skipped = []
    for k, v in pre_sd.items():
        if k.startswith("head."):
            skipped.append(k); continue
        if k in cur_sd and cur_sd[k].shape == v.shape:
            cur_sd[k] = v; transferred += 1
        else:
            skipped.append(k)
    model.load_state_dict(cur_sd)
    print(f"  transferred {transferred} backbone tensors, skipped {len(skipped)} (head)")
    return transferred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--htf-checkpoint", required=True)
    ap.add_argument("--pretrained", required=True,
                    help="Path to multi-corpus pretrained RhythmFromBeats checkpoint")
    ap.add_argument("--window-seconds", type=float, default=10.0)
    ap.add_argument("--max-beats", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-2)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--head-hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--class-weight-power", type=float, default=0.5)
    ap.add_argument("--class-weight-cap", type=float, default=10.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--use-val-as-train", action="store_true")
    ap.add_argument("--classes", type=str, nargs="+",
                    default=["NSR", "AFIB", "SBR", "AB", "SVTA", "B"])
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--freeze-backbone-epochs", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}, output: {output_dir}")

    with open(SPLIT_MANIFEST) as f:
        split = json.load(f)
    train_records = split["train"]
    val_records = split.get("validation", [])
    test_records = split.get("test", [])
    if args.use_val_as_train:
        train_records = train_records + val_records
        val_records = train_records[-8:]
        train_records = train_records[:-8]
        print("** using train+val merged for training **")
    print(f"Train: {len(train_records)}, val: {len(val_records)}, test: {len(test_records)}")

    classes = list(args.classes)
    num_classes = len(classes)

    print("\nLoading frozen HTF from", args.htf_checkpoint)
    htf = EcgBeatHTFClassifier.load(args.htf_checkpoint, device=device)
    for p in htf.parameters(): p.requires_grad = False
    htf.eval()
    print(f"  HTF params: {sum(p.numel() for p in htf.parameters()):,} (frozen)")

    print("\nBuilding train...")
    train_ds = RhythmFromBeatsDataset(
        train_records, window_seconds=args.window_seconds,
        max_beats=args.max_beats, base_seed=args.seed, classes=classes,
    )
    print(f"  Train bouts: {len(train_ds)}")
    print("Building val...")
    val_ds = RhythmFromBeatsDataset(
        val_records, window_seconds=args.window_seconds,
        max_beats=args.max_beats, base_seed=args.seed + 1, classes=classes,
    )
    print(f"  Val bouts: {len(val_ds)}")

    label_counts = Counter(train_ds.labels.tolist())
    total = sum(label_counts.values())
    raw = [total / (num_classes * max(1, label_counts.get(i, 0))) for i in range(num_classes)]
    dampened = [w ** args.class_weight_power for w in raw]
    final = [min(args.class_weight_cap, w) for w in dampened]
    class_weights = torch.tensor(final, dtype=torch.float32).to(device)
    print(f"  Class counts: {dict(zip(classes, [label_counts.get(i,0) for i in range(num_classes)]))}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    model = RhythmFromBeats(
        num_classes=num_classes, class_names=classes,
        beat_feat_dim=576, rr_extra_dim=1,
        d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
        max_beats=args.max_beats, dropout=args.dropout,
        head_hidden=args.head_hidden,
    ).to(device)
    _load_pretrained_backbone(model, args.pretrained)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params:,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_f1 = -1.0
    best_epoch = 0
    history = []
    print("\nFine-tuning on LTAF 6-class...")
    for epoch in range(1, args.epochs + 1):
        if epoch <= args.freeze_backbone_epochs:
            for nm, p in model.named_parameters():
                p.requires_grad = nm.startswith("head.")
        elif epoch == args.freeze_backbone_epochs + 1:
            for p in model.parameters(): p.requires_grad = True
            print(f"  unfroze backbone at epoch {epoch}")

        train_ds.set_epoch(epoch)
        t0 = time.time()
        train_loss = train_one_epoch(model, htf, train_loader, criterion, optimizer, device,
                                     max_grad_norm=args.max_grad_norm)
        val = evaluate(model, htf, val_loader, criterion, device, num_classes)
        scheduler.step()
        elapsed = time.time() - t0
        history.append({"epoch": epoch, "train_loss": train_loss, "val": val, "elapsed_s": elapsed})
        print(f"Epoch {epoch:3d}/{args.epochs} | train_loss={train_loss:.4f} | "
              f"val_acc={val['accuracy']:.4f} | val_bal={val['balanced_accuracy']:.4f} | "
              f"val_f1={val['macro_f1']:.4f} | per-class={[round(x,2) for x in val['per_class_f1']]} | "
              f"{elapsed:.1f}s", flush=True)
        if val["macro_f1"] > best_val_f1:
            best_val_f1 = val["macro_f1"]; best_epoch = epoch
            model.save(output_dir / "best_classifier.pt")

    print(f"\nBest val macro F1: {best_val_f1:.4f} at epoch {best_epoch}")

    print("\nBuilding test...")
    test_ds = RhythmFromBeatsDataset(
        test_records, window_seconds=args.window_seconds,
        max_beats=args.max_beats, base_seed=args.seed + 2, classes=classes,
    )
    print(f"  Test bouts: {len(test_ds)}")
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)
    best = RhythmFromBeats.load(output_dir / "best_classifier.pt", device=device)
    test = evaluate(best, htf, test_loader, criterion, device, num_classes)
    print(f"\nTest Results:")
    print(f"  Accuracy:          {test['accuracy']:.4f}")
    print(f"  Balanced Accuracy: {test['balanced_accuracy']:.4f}")
    print(f"  Macro F1:          {test['macro_f1']:.4f}")
    for name, f1 in zip(classes, test["per_class_f1"]):
        print(f"    {name:6s}: F1={f1:.4f}")

    results = {
        "args": vars(args), "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "test_metrics": test, "history": history,
        "class_names": classes, "n_params": n_params,
    }
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults -> {output_dir}/results.json")


if __name__ == "__main__":
    main()
