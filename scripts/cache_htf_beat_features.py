#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Pre-compute and cache HTF beat features for fast RhythmFromBeats training.

For every (corpus, record) we want to use, run the frozen HTF embedder
on EVERY beat and save the 576-d "fused" feature + RR-to-prev + the
beat sample index to a single .npz file. Subsequent training scripts
load these features directly (no per-step HTF forward passes).

Output layout: ``data/<corpus>/htf_features/<rid>.npz`` with keys

  features      : (n_beats, 576)        float16
  beat_samples  : (n_beats,)            int64
  rr_history    : (n_beats, K)          float16  — for inspection only
  label_history : (n_beats, K)          int8

The rhythm dataset reads the features by record and slices the per-bout
window the same way as before.

Usage:
    .venv/bin/python scripts/cache_htf_beat_features.py \
        --htf-checkpoint results/ecg_classifier/beats_htf_multicorpus/best_classifier.pt \
        --corpora ltaf cpsc2021 afdb mitdb svdb nsrdb incartdb ltdb icentia \
        --batch-size 1024 --num-workers 4
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from src.datasets.multi_corpus_beats import (
    CORPUS_PATHS,
    NESTED_LAYOUT_CORPORA,
    list_corpus_records,
    signal_path,
    beat_path,
    HALF,
    WINDOW_SAMPLES,
    SOURCE_HZ,
    _zscore,
)
from src.models.ts_llm.ecg_beat_htf import EcgBeatHTFClassifier, BEAT_CLASS_NAMES
from src.models.ts_llm.rhythm_from_beats import htf_fused_features


HISTORY_K = 5
BEAT_LABEL_TO_IDX = {n: i for i, n in enumerate(BEAT_CLASS_NAMES)}


def list_all_records(corpus: str) -> list[str]:
    """List every record in a corpus that has both signal + beat parquet,
    even if no beats are in {N,A,V} (we still want to cache R-peaks for
    rhythm-from-beats use). Falls back to `list_corpus_records` for
    consistency."""
    return list_corpus_records(corpus)


def _build_record_index(corpus: str, rid: str):
    """Return (signal_path, beat_samples sorted, beat_labels (-1 unknown), total_samples)."""
    spath = signal_path(corpus, rid)
    bpath = beat_path(corpus, rid)
    mm = np.load(str(spath), mmap_mode="r")
    if mm.ndim != 2 or mm.shape[1] != 2:
        return None
    total = int(mm.shape[0])
    bdf = pd.read_parquet(bpath, columns=["sample", "symbol"])
    bsamples = bdf["sample"].to_numpy(dtype=np.int64)
    order = np.argsort(bsamples, kind="mergesort")
    bsamples = bsamples[order]
    blabels = np.array([
        BEAT_LABEL_TO_IDX[s] if s in BEAT_LABEL_TO_IDX else -1
        for s in bdf["symbol"].to_numpy()[order]
    ], dtype=np.int64)
    # Drop beats whose 2-s window doesn't fit. Keep all symbols (incl
    # unknown labels) so the rhythm dataset still has them as anchors.
    valid = (bsamples >= HALF) & (bsamples <= total - HALF)
    bsamples = bsamples[valid]; blabels = blabels[valid]
    return str(spath), bsamples, blabels, total


class _BeatWindowDataset(Dataset):
    """Iterate over (signal_window, rr_history, label_history) for one record."""
    def __init__(self, spath: str, bsamples: np.ndarray, blabels: np.ndarray, total: int):
        self.spath = spath
        self.bsamples = bsamples
        self.blabels = blabels
        self.total = total

    def __len__(self): return len(self.bsamples)

    def __getitem__(self, i: int):
        sample = int(self.bsamples[i])
        bs_start = sample - HALF
        bs_end = bs_start + WINDOW_SAMPLES
        cs, ce = max(0, bs_start), min(self.total, bs_end)
        mm = np.load(self.spath, mmap_mode="r")
        chunk = np.asarray(mm[cs:ce]).astype(np.float32, copy=False)
        sig = np.ascontiguousarray(chunk.T)
        sig = _zscore(sig)
        target = np.zeros((2, WINDOW_SAMPLES), dtype=np.float32)
        target[:, cs - bs_start: cs - bs_start + sig.shape[1]] = sig
        # Build history.
        rr = np.zeros(HISTORY_K, dtype=np.float32)
        lab = -np.ones(HISTORY_K, dtype=np.int64)
        for k in range(HISTORY_K):
            prev_pos = i - 1 - k
            if prev_pos < 0: break
            next_pos = prev_pos + 1
            v = (int(self.bsamples[next_pos]) - int(self.bsamples[prev_pos])) / SOURCE_HZ
            if v <= 0 or v > 3.0: v = 0.0
            rr[k] = v
            lab[k] = int(self.blabels[prev_pos]) if self.blabels[prev_pos] >= 0 else -1
        return (
            torch.from_numpy(target).float(),
            torch.from_numpy(rr).float(),
            torch.from_numpy(lab).long(),
        )


def _vectorized_history(bsamples: np.ndarray, blabels: np.ndarray,
                        history_k: int = HISTORY_K) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized RR/label history for all beats.

    rr_history[i, k] = (bsamples[i-k] - bsamples[i-k-1]) / SOURCE_HZ
    label_history[i, k] = blabels[i-k-1]; -1 if out of range or unknown.
    """
    n = bsamples.size
    rr = np.zeros((n, history_k), dtype=np.float32)
    lab = -np.ones((n, history_k), dtype=np.int64)
    # Pad bsamples and blabels to handle out-of-range lookups.
    for k in range(history_k):
        # For beat i, history index k looks at the (k+1)-th preceding beat.
        next_pos = np.arange(n) - k         # i-k
        prev_pos = next_pos - 1             # i-k-1
        valid = prev_pos >= 0
        if not valid.any():
            continue
        idx_v = np.where(valid)[0]
        np_pos = next_pos[valid]
        pp_pos = prev_pos[valid]
        diffs = (bsamples[np_pos] - bsamples[pp_pos]) / SOURCE_HZ
        diffs = np.where((diffs > 0) & (diffs <= 3.0), diffs, 0.0).astype(np.float32)
        rr[idx_v, k] = diffs
        prev_labels = blabels[pp_pos]
        # blabels has -1 for unknown; keep -1.
        lab[idx_v, k] = prev_labels
    return rr, lab


def _stack_beat_windows(sig: np.ndarray, bsamples: np.ndarray) -> np.ndarray:
    """Vectorized stack of (n_beats, 2, WINDOW_SAMPLES) z-scored windows.

    sig is the full record (L, 2). For each beat sample, slice [-HALF, +HALF)
    around the R-peak. Edge beats are clipped + zero-padded.
    """
    L, C = sig.shape
    n = bsamples.size
    # Build index array (n, WINDOW_SAMPLES); clip out-of-range indices.
    offsets = np.arange(WINDOW_SAMPLES, dtype=np.int64) - HALF  # (W,)
    idxs = bsamples[:, None] + offsets[None, :]                  # (n, W)
    in_range = (idxs >= 0) & (idxs < L)
    idxs_clipped = np.clip(idxs, 0, L - 1)
    # Gather signal: (n, W, C).
    out = sig[idxs_clipped]                                      # (n, W, 2)
    # Zero out-of-range samples.
    out = np.where(in_range[:, :, None], out, 0.0).astype(np.float32, copy=False)
    # Transpose to (n, 2, W).
    out = np.transpose(out, (0, 2, 1)).copy()
    # Per-window z-score on valid samples only is a bit complex; standard
    # z-score is fine since out-of-range padding (0.0) is rare and the
    # stem is BatchNorm-robust.
    mean = out.mean(axis=-1, keepdims=True)
    std = out.std(axis=-1, keepdims=True)
    out = (out - mean) / (std + 1e-6)
    return out


def cache_record(htf, corpus: str, rid: str, batch_size: int, num_workers: int,
                 device: str, overwrite: bool = False) -> tuple[bool, int]:
    """Vectorized: load full record once, slice all windows, batched HTF forward."""
    out_dir = Path(f"data/{corpus}/htf_features")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{rid}.npz"
    if out.exists() and not overwrite:
        try:
            arr = np.load(str(out))
            return True, int(arr["features"].shape[0])
        except Exception:
            pass
    info = _build_record_index(corpus, rid)
    if info is None:
        return False, 0
    spath, bsamples, blabels, total = info
    if bsamples.size == 0:
        return False, 0
    # Load full signal into memory once (fast: ~10 MB for an Icentia record).
    sig_full = np.asarray(np.load(spath, mmap_mode="r")).astype(np.float32, copy=False)
    if sig_full.ndim != 2 or sig_full.shape[1] != 2:
        return False, 0
    # Stack all beat windows at once → (n_beats, 2, 256) z-scored.
    windows = _stack_beat_windows(sig_full, bsamples)
    # Vectorized history.
    rr_hist, lab_hist = _vectorized_history(bsamples, blabels, HISTORY_K)
    # Batched GPU forward. Float32 to preserve full discriminative
    # precision of the HTF embeddings (fp16 caused a ~5 pp F1 regression
    # on LTAF rhythm fine-tune in v3).
    feats = np.empty((bsamples.size, 576), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, bsamples.size, batch_size):
            e = min(bsamples.size, s + batch_size)
            sig_t = torch.from_numpy(windows[s:e]).to(device, non_blocking=True)
            rr_t = torch.from_numpy(rr_hist[s:e]).to(device, non_blocking=True)
            lab_t = torch.from_numpy(lab_hist[s:e]).to(device, non_blocking=True)
            f = htf_fused_features(htf, sig_t, rr_t, lab_t)
            feats[s:e] = f.cpu().numpy()
    np.savez(str(out),
             features=feats,
             beat_samples=bsamples.astype(np.int64),
             beat_labels=blabels.astype(np.int8),
             total_samples=np.int64(total))
    return True, feats.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--htf-checkpoint", required=True)
    ap.add_argument("--corpora", type=str, nargs="+",
                    default=["ltaf", "cpsc2021", "afdb", "mitdb", "svdb",
                             "nsrdb", "incartdb", "ltdb", "icentia"])
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-records", type=int, default=0,
                    help="0 = all records per corpus")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Loading HTF from {args.htf_checkpoint}")
    htf = EcgBeatHTFClassifier.load(args.htf_checkpoint, device=device)
    htf.eval()

    for corpus in args.corpora:
        if corpus == "icentia":
            # Icentia uses the auto-detected R-peaks at
            # data/icentia/training/<rid>_beats.parquet (no NESTED_LAYOUT
            # entry here because we want to enumerate by parquet, not dir).
            files = sorted(Path("data/icentia/training").glob("*_beats.parquet"))
            rids = [f.stem.replace("_beats", "") for f in files]
        else:
            rids = list_all_records(corpus)
        if args.max_records > 0:
            rids = rids[: args.max_records]
        print(f"\n=== {corpus}: {len(rids)} records ===")
        if not rids:
            continue
        n_ok = 0; total_beats = 0
        for rid in tqdm(rids, desc=corpus):
            ok, n = cache_record(
                htf, corpus, rid,
                batch_size=args.batch_size, num_workers=args.num_workers,
                device=device, overwrite=args.overwrite,
            )
            if ok:
                n_ok += 1; total_beats += n
        print(f"  cached {n_ok}/{len(rids)} records, {total_beats:,} beats")


if __name__ == "__main__":
    main()
