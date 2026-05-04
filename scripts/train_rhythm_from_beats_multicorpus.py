#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Pretrain RhythmFromBeats on a binary {NSR, AFIB} task across all
beat-annotated corpora, then optionally fine-tune on LTAF 6-class.

Stage 1 (this script): binary pretrain on LTAF train+val + CPSC2021 +
AFDB + Icentia. The HTF embedder is frozen and assumed to be the
multi-corpus checkpoint.

Stage 2 (`scripts/train_rhythm_from_beats_finetune.py`): swap the
binary head for a 6-class head and fine-tune on LTAF only.

Usage:
    .venv/bin/python scripts/train_rhythm_from_beats_multicorpus.py \
        --htf-checkpoint results/ecg_classifier/beats_htf_multicorpus/best_classifier.pt \
        --epochs 10 --batch-size 32 --lr 5e-4 \
        --output-dir results/ecg_classifier/sweep/c2_rhythm_from_beats_pretrain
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
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.datasets.ltaf_haystack.rhythm_classifier_dataset import SPLIT_MANIFEST
from src.datasets.multi_corpus_rhythms import (
    MultiCorpusRhythmFromBeatsDataset,
    list_corpus_rhythm_records,
)
from src.models.ts_llm.ecg_beat_htf import EcgBeatHTFClassifier
from src.models.ts_llm.rhythm_from_beats import RhythmFromBeats
from scripts.train_rhythm_from_beats import _embed_beats


def evaluate(model, htf, loader, criterion, device, num_classes):
    model.eval(); htf.eval()
    total = 0.0; n = 0
    preds, labs = [], []
    with torch.no_grad():
        for sigs, rr_h, lab_h, rr_e, mask, y in tqdm(loader, desc="  eval", leave=False):
            sigs = sigs.to(device); rr_h = rr_h.to(device); lab_h = lab_h.to(device)
            rr_e = rr_e.to(device); mask = mask.to(device)
            y = y.to(device, dtype=torch.long)
            beat_feats = _embed_beats(htf, sigs, rr_h, lab_h, mask)
            logits = model(beat_feats, rr_e, mask)
            loss = criterion(logits, y)
            total += loss.item(); n += 1
            preds.extend(logits.argmax(-1).cpu().tolist()); labs.extend(y.cpu().tolist())
    p, l = np.array(preds), np.array(labs)
    rng = list(range(num_classes))
    return {
        "loss": total / max(n, 1),
        "accuracy": float((p == l).mean()) if len(p) else 0.0,
        "balanced_accuracy": float(balanced_accuracy_score(l, p)) if len(p) else 0.0,
        "macro_f1": float(f1_score(l, p, labels=rng, average="macro", zero_division=0)) if len(p) else 0.0,
        "per_class_f1": f1_score(l, p, labels=rng, average=None, zero_division=0).tolist() if len(p) else [],
        "confusion_matrix": confusion_matrix(l, p, labels=rng).tolist() if len(p) else [],
    }


def train_one_epoch(model, htf, loader, criterion, optimizer, device, max_grad_norm=1.0):
    model.train(); htf.eval()
    total = 0.0; n = 0
    for sigs, rr_h, lab_h, rr_e, mask, y in tqdm(loader, desc="  train", leave=False):
        sigs = sigs.to(device); rr_h = rr_h.to(device); lab_h = lab_h.to(device)
        rr_e = rr_e.to(device); mask = mask.to(device)
        y = y.to(device, dtype=torch.long)
        with torch.no_grad():
            beat_feats = _embed_beats(htf, sigs, rr_h, lab_h, mask)
        logits = model(beat_feats, rr_e, mask)
        loss = criterion(logits, y)
        optimizer.zero_grad(); loss.backward()
        if max_grad_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        total += loss.item(); n += 1
    return total / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--htf-checkpoint", required=True)
    ap.add_argument("--corpora", type=str, nargs="+",
                    default=["ltaf", "cpsc2021", "afdb", "icentia"])
    ap.add_argument("--icentia-records", type=int, default=2000,
                    help="cap on Icentia records (avoid overwhelming the others)")
    ap.add_argument("--max-bouts-per-record", type=int, default=200)
    ap.add_argument("--window-seconds", type=float, default=10.0)
    ap.add_argument("--max-beats", type=int, default=32)
    ap.add_argument("--min-beats", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=10)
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
    ap.add_argument("--classes", type=str, nargs="+",
                    default=["NSR", "AFIB"])
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}, output: {output_dir}")

    classes = list(args.classes)
    num_classes = len(classes)

    # Build per-corpus train pools.
    with open(SPLIT_MANIFEST) as f:
        split = json.load(f)
    ltaf_train = split["train"]
    ltaf_val = split.get("validation", [])
    ltaf_test = split.get("test", [])
    train_pool = {}
    for c in args.corpora:
        rids = list_corpus_rhythm_records(c)
        if c == "ltaf":
            keep = set(ltaf_train + ltaf_val)
            rids = [r for r in rids if r in keep]
        elif c == "icentia" and args.icentia_records > 0:
            random.Random(0).shuffle(rids)
            rids = rids[:args.icentia_records]
        train_pool[c] = rids
        print(f"  {c}: {len(rids)} records for train")

    print("\nLoading frozen HTF from", args.htf_checkpoint)
    htf = EcgBeatHTFClassifier.load(args.htf_checkpoint, device=device)
    for p in htf.parameters(): p.requires_grad = False
    htf.eval()
    print(f"  HTF params: {sum(p.numel() for p in htf.parameters()):,} (frozen)")

    print("\nBuilding train (multi-corpus, binary)...")
    train_ds = MultiCorpusRhythmFromBeatsDataset(
        train_pool, classes=classes,
        window_seconds=args.window_seconds, max_beats=args.max_beats,
        min_beats=args.min_beats,
        max_bouts_per_record=args.max_bouts_per_record,
        base_seed=args.seed,
    )
    print(f"  Train bouts: {len(train_ds)}")
    print(f"  Class counts: {dict(Counter(train_ds.labels.tolist()))}")

    print("\nBuilding val (LTAF only)...")
    val_ds = MultiCorpusRhythmFromBeatsDataset(
        {"ltaf": ltaf_val}, classes=classes,
        window_seconds=args.window_seconds, max_beats=args.max_beats,
        min_beats=args.min_beats, base_seed=args.seed + 1,
    )
    print(f"  Val bouts: {len(val_ds)}")

    print("\nBuilding test (LTAF only)...")
    test_ds = MultiCorpusRhythmFromBeatsDataset(
        {"ltaf": ltaf_test}, classes=classes,
        window_seconds=args.window_seconds, max_beats=args.max_beats,
        min_beats=args.min_beats, base_seed=args.seed + 2,
    )
    print(f"  Test bouts: {len(test_ds)}")

    label_counts = Counter(train_ds.labels.tolist())
    total = sum(label_counts.values())
    raw = [total / (num_classes * max(1, label_counts.get(i, 0))) for i in range(num_classes)]
    dampened = [w ** args.class_weight_power for w in raw]
    final = [min(args.class_weight_cap, w) for w in dampened]
    class_weights = torch.tensor(final, dtype=torch.float32).to(device)
    print(f"  class weights: {final}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    model = RhythmFromBeats(
        num_classes=num_classes, class_names=classes,
        beat_feat_dim=576, rr_extra_dim=1,
        d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
        max_beats=args.max_beats, dropout=args.dropout,
        head_hidden=args.head_hidden,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nRhythmFromBeats params: {n_params:,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_f1 = -1.0
    best_epoch = 0
    history = []
    print("\nMulti-corpus binary pretrain (HTF frozen)...")
    for epoch in range(1, args.epochs + 1):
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
              f"val_f1={val['macro_f1']:.4f} | per-class={[round(x,3) for x in val['per_class_f1']]} | "
              f"{elapsed:.1f}s", flush=True)
        if val["macro_f1"] > best_val_f1:
            best_val_f1 = val["macro_f1"]; best_epoch = epoch
            model.save(output_dir / "best_classifier.pt")

    print(f"\nBest val macro F1 (binary): {best_val_f1:.4f} at epoch {best_epoch}")

    print("\nLTAF test eval (binary, best ckpt)...")
    best = RhythmFromBeats.load(output_dir / "best_classifier.pt", device=device)
    test = evaluate(best, htf, test_loader, criterion, device, num_classes)
    print(f"\nTest Results (LTAF, binary):")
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
        "corpus_record_counts": {c: len(rs) for c, rs in train_pool.items()},
    }
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults -> {output_dir}/results.json")


if __name__ == "__main__":
    main()
