#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Test-time augmentation for `RhythmFromBeats`.

For each test bout, evaluate the model on `n_views` random window-start
offsets (re-rolled via different `base_seed` values), average softmax,
then argmax. The HTF embedder is frozen and re-runs per view. Same
recipe as `scripts/eval_with_tta.py` but for the beat-embedding model.

Usage:
    .venv/bin/python scripts/eval_with_tta_rfb.py \
        --htf-checkpoint results/ecg_classifier/beats_htf_multicorpus/best_classifier.pt \
        --checkpoint results/ecg_classifier/sweep/c6_rhythm_from_beats_v2_ft/best_classifier.pt \
        --n-views 7 \
        --output results/ecg_classifier/sweep/c6_rhythm_from_beats_v2_ft_tta.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.datasets.ltaf_haystack.rhythm_classifier_dataset import load_split_manifest
from src.models.ts_llm.ecg_beat_htf import EcgBeatHTFClassifier
from src.models.ts_llm.rhythm_from_beats import RhythmFromBeats
from scripts.train_rhythm_from_beats import RhythmFromBeatsDataset, _embed_beats


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--htf-checkpoint", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--window-seconds", type=float, default=10.0)
    ap.add_argument("--max-beats", type=int, default=32)
    ap.add_argument("--n-views", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--output", required=True)
    ap.add_argument("--classes", type=str, nargs="+",
                    default=["NSR", "AFIB", "SBR", "AB", "SVTA", "B"])
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    classes = list(args.classes)
    print(f"Classes ({len(classes)}): {classes}")

    htf = EcgBeatHTFClassifier.load(args.htf_checkpoint, device=device)
    htf.eval()
    model = RhythmFromBeats.load(args.checkpoint, device=device)
    model.eval()
    print(f"Loaded HTF + RhythmFromBeats ({sum(p.numel() for p in model.parameters()):,} head params)")

    test_records = load_split_manifest()["test"]

    all_probs, labels_ref = [], None
    for view in range(args.n_views):
        ds = RhythmFromBeatsDataset(
            test_records, window_seconds=args.window_seconds,
            max_beats=args.max_beats, base_seed=44 + view * 100, classes=classes,
            min_beats=0,  # ensure all views have the SAME bout count
        )
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
        probs_list, labels_list = [], []
        for sigs, rr_h, lab_h, rr_e, mask, y in tqdm(loader, desc=f"  view {view}", leave=False):
            sigs = sigs.to(device); rr_h = rr_h.to(device); lab_h = lab_h.to(device)
            rr_e = rr_e.to(device); mask = mask.to(device)
            beat_feats = _embed_beats(htf, sigs, rr_h, lab_h, mask)
            logits = model(beat_feats, rr_e, mask)
            probs_list.append(F.softmax(logits, dim=-1).cpu())
            labels_list.append(y)
        probs = torch.cat(probs_list, dim=0).numpy()
        labels_view = torch.cat(labels_list, dim=0).numpy()
        all_probs.append(probs)
        if labels_ref is None:
            labels_ref = labels_view
        v_f1 = float(f1_score(labels_ref, probs.argmax(-1),
                              labels=list(range(len(classes))),
                              average="macro", zero_division=0))
        print(f"  view {view}: F1 = {v_f1:.4f}")

    avg = np.mean(all_probs, axis=0)
    preds = avg.argmax(-1)
    label_range = list(range(len(classes)))
    metrics = {
        "checkpoint": str(args.checkpoint),
        "htf_checkpoint": str(args.htf_checkpoint),
        "n_views": args.n_views,
        "kept_classes": classes,
        "n_test": int(len(preds)),
        "accuracy": float((preds == labels_ref).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(labels_ref, preds)),
        "macro_f1": float(f1_score(labels_ref, preds, labels=label_range, average="macro", zero_division=0)),
        "per_class_f1": dict(zip(classes,
                                  f1_score(labels_ref, preds, labels=label_range,
                                           average=None, zero_division=0).tolist())),
        "support_per_class": dict(zip(classes,
                                      [int((labels_ref == i).sum()) for i in label_range])),
        "confusion_matrix": confusion_matrix(labels_ref, preds, labels=label_range).tolist(),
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
