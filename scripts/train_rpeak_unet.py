#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Train a 1D U-Net R-peak detector on combined GT-annotated corpora.

Strategy:
- Sample random 8-s windows (1024 samples @ 128 Hz) from any (corpus,
  record) with ground-truth R-peaks. Build a Gaussian-blurred binary
  mask as the target.
- BCE-with-logits loss, AdamW, cosine schedule.
- Per-epoch eval on a held-out chunk: sens / PPV / F1 with ±150 ms
  tolerance.

Usage:
    .venv/bin/python scripts/train_rpeak_unet.py \
        --corpora ltaf cpsc2021 afdb mitdb svdb ltdb nsrdb incartdb \
        --epochs 30 --batch-size 64 --lr 1e-3 \
        --output-dir results/rpeak_unet
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from src.models.ts_llm.rpeak_unet import RPeakUNet


SOURCE_HZ = 128
WINDOW_S = 8
WINDOW_SAMPLES = WINDOW_S * SOURCE_HZ  # 1024


def _signal_path(corpus: str, rid: str) -> Path:
    if corpus == "cpsc2021":
        return Path(f"data/cpsc2021/training/{rid}.npy")
    if corpus == "ltaf":
        return Path(f"data/ltafdb/training/{rid}/{rid}.npy")
    return Path(f"data/{corpus}/training/{rid}/{rid}.npy")


def _beat_path(corpus: str, rid: str) -> Path:
    if corpus == "ltaf":
        return Path(f"data/ltafdb/ltaf_haystack/beat_timelines/{rid}.parquet")
    return Path(f"data/{corpus}/training/{rid}_beats.parquet")


def list_records(corpus: str) -> List[str]:
    if corpus == "ltaf":
        d = Path("data/ltafdb/training")
        return sorted(p.name for p in d.iterdir() if p.is_dir()
                      and (p / f"{p.name}.npy").exists()
                      and (Path("data/ltafdb/ltaf_haystack/beat_timelines") /
                           f"{p.name}.parquet").exists())
    if corpus == "cpsc2021":
        out = []
        for f in Path("data/cpsc2021/training").glob("*.npy"):
            rid = f.stem
            if Path(f"data/cpsc2021/training/{rid}_beats.parquet").exists():
                out.append(rid)
        return sorted(out)
    base = Path(f"data/{corpus}/training")
    if not base.exists():
        return []
    out = []
    for d in base.iterdir():
        if d.is_dir() and (d / f"{d.name}.npy").exists():
            if Path(f"data/{corpus}/training/{d.name}_beats.parquet").exists():
                out.append(d.name)
    return sorted(out)


def _zscore(chunk: np.ndarray) -> np.ndarray:
    mean = chunk.mean(axis=-1, keepdims=True)
    std = chunk.std(axis=-1, keepdims=True)
    return ((chunk - mean) / (std + 1e-6)).astype(np.float32, copy=False)


def _make_target(peaks_in_window: np.ndarray, length: int, sigma: float = 2.0) -> np.ndarray:
    """Gaussian-blurred binary mask centered on each peak position."""
    target = np.zeros(length, dtype=np.float32)
    if peaks_in_window.size == 0:
        return target
    radius = int(sigma * 4)
    grid = np.arange(-radius, radius + 1)
    bump = np.exp(-(grid ** 2) / (2 * sigma ** 2)).astype(np.float32)
    for p in peaks_in_window:
        lo = max(0, p - radius); hi = min(length, p + radius + 1)
        bump_lo = lo - (p - radius); bump_hi = bump_lo + (hi - lo)
        target[lo:hi] = np.maximum(target[lo:hi], bump[bump_lo:bump_hi])
    return target


class RPeakDataset(Dataset):
    """Random 8-s windows with R-peak masks. Re-rolls per epoch."""

    def __init__(
        self,
        corpus_records: Dict[str, List[str]],
        n_windows_per_epoch: int,
        base_seed: int = 42,
        min_peaks: int = 4,
    ):
        self.n_windows = int(n_windows_per_epoch)
        self.base_seed = int(base_seed)
        self.min_peaks = int(min_peaks)
        # Cache: (corpus, rid) → (signal_path, sorted GT peaks, total_samples).
        self._records: List[Tuple[str, str, np.ndarray, int]] = []
        for corpus, rids in corpus_records.items():
            for rid in tqdm(rids, desc=f"index {corpus}", leave=False):
                spath = _signal_path(corpus, rid)
                bpath = _beat_path(corpus, rid)
                if not spath.exists() or not bpath.exists():
                    continue
                try:
                    mm = np.load(str(spath), mmap_mode="r")
                    if mm.ndim != 2 or mm.shape[1] != 2: continue
                    total = int(mm.shape[0])
                    bdf = pd.read_parquet(bpath, columns=["sample"])
                    peaks = np.sort(bdf["sample"].to_numpy(dtype=np.int64))
                    peaks = peaks[(peaks >= 0) & (peaks < total)]
                except Exception:
                    continue
                if peaks.size < self.min_peaks: continue
                self._records.append((str(spath), rid, peaks, total))
        if not self._records:
            raise RuntimeError("No records indexed")
        self.entries: List[Tuple[int, int]] = []  # (record_idx, window_start)
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        rng = np.random.default_rng(self.base_seed * 1_000_003 + epoch)
        rec_idxs = rng.integers(0, len(self._records), size=self.n_windows)
        starts = []
        for ri in rec_idxs:
            _, _, _, total = self._records[ri]
            if total <= WINDOW_SAMPLES:
                starts.append(0)
            else:
                starts.append(int(rng.integers(0, total - WINDOW_SAMPLES + 1)))
        self.entries = list(zip(rec_idxs.tolist(), starts))

    def __len__(self): return len(self.entries)

    def __getitem__(self, idx: int):
        ri, ws = self.entries[idx]
        spath, _, peaks, total = self._records[ri]
        we = ws + WINDOW_SAMPLES
        mm = np.load(spath, mmap_mode="r")
        chunk = np.asarray(mm[ws:we]).astype(np.float32, copy=False)
        sig = np.ascontiguousarray(chunk.T)
        sig = _zscore(sig)
        if sig.shape[1] < WINDOW_SAMPLES:
            sig = np.pad(sig, ((0, 0), (0, WINDOW_SAMPLES - sig.shape[1])))
        # Find peaks in [ws, we) and shift to local coords.
        lo = np.searchsorted(peaks, ws, side="left")
        hi = np.searchsorted(peaks, we, side="right")
        local = peaks[lo:hi] - ws
        target = _make_target(local, WINDOW_SAMPLES, sigma=2.0)
        return torch.from_numpy(sig).float(), torch.from_numpy(target).float()


def _evaluate_signal(model: RPeakUNet, signal: np.ndarray, peaks: np.ndarray,
                     tol_samples: int, device: str) -> tuple[int, int, int]:
    det = model.predict_peaks(signal, threshold=0.5,
                              nms_radius=tol_samples,
                              device=device,
                              chunk_samples=WINDOW_SAMPLES * 8)
    return _match(peaks, det, tol_samples)


def _match(gt: np.ndarray, det: np.ndarray, tol: int) -> tuple[int, int, int]:
    if det.size == 0: return 0, 0, len(gt)
    if gt.size == 0: return 0, len(det), 0
    gt = np.sort(gt); det = np.sort(det)
    matched_gt = np.zeros(len(gt), dtype=bool)
    matched_det = np.zeros(len(det), dtype=bool)
    j = 0
    for i, g in enumerate(gt):
        while j < len(det) and det[j] < g - tol: j += 1
        best_k = -1; best_d = tol + 1
        k = j
        while k < len(det) and det[k] <= g + tol:
            if not matched_det[k]:
                d = abs(det[k] - g)
                if d < best_d: best_d = d; best_k = k
            k += 1
        if best_k >= 0:
            matched_gt[i] = True; matched_det[best_k] = True
    return int(matched_gt.sum()), int((~matched_det).sum()), int((~matched_gt).sum())


def evaluate_held_out(model: RPeakUNet, eval_specs: List[Tuple[str, str, np.ndarray, int]],
                      tol_samples: int, device: str, eval_seconds: int = 300) -> dict:
    """Quick eval: take first `eval_seconds` of each held-out record, score."""
    by_corpus: dict = {}
    for corpus, rid, peaks, spath in eval_specs:
        mm = np.load(spath, mmap_mode="r")
        win = min(eval_seconds * SOURCE_HZ, mm.shape[0])
        sig = np.asarray(mm[:win]).astype(np.float32).T  # (2, L)
        sig = _zscore(sig)
        gt_local = peaks[(peaks >= 0) & (peaks < win)]
        if gt_local.size < 5: continue
        tp, fp, fn = _evaluate_signal(model, sig, gt_local, tol_samples, device)
        d = by_corpus.setdefault(corpus, {"tp": 0, "fp": 0, "fn": 0, "records": 0})
        d["tp"] += tp; d["fp"] += fp; d["fn"] += fn; d["records"] += 1
    out = {}
    tot = {"tp": 0, "fp": 0, "fn": 0, "records": 0}
    for corpus, d in by_corpus.items():
        n_gt = d["tp"] + d["fn"]
        sens = d["tp"] / max(1, n_gt); ppv = d["tp"] / max(1, d["tp"] + d["fp"])
        f1 = (2 * d["tp"]) / max(1, 2 * d["tp"] + d["fp"] + d["fn"])
        out[corpus] = {"sens": sens, "ppv": ppv, "f1": f1, "n_records": d["records"], "n_gt": int(n_gt)}
        for k in ("tp", "fp", "fn", "records"): tot[k] += d[k]
    n_gt_t = tot["tp"] + tot["fn"]
    out["overall"] = {
        "sens": tot["tp"] / max(1, n_gt_t),
        "ppv": tot["tp"] / max(1, tot["tp"] + tot["fp"]),
        "f1": (2 * tot["tp"]) / max(1, 2 * tot["tp"] + tot["fp"] + tot["fn"]),
        "n_records": tot["records"], "n_gt": int(n_gt_t),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", type=str, nargs="+",
                    default=["ltaf", "cpsc2021", "afdb", "mitdb", "svdb",
                             "ltdb", "nsrdb", "incartdb"])
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--base-channels", type=int, default=32)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--kernel", type=int, default=7)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--n-windows-per-epoch", type=int, default=20000)
    ap.add_argument("--tolerance-ms", type=float, default=150.0)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}, output: {output_dir}")

    # Per-corpus train/val record split.
    train_pool: Dict[str, List[str]] = {}
    val_specs: List[Tuple[str, str, np.ndarray, str]] = []
    for c in args.corpora:
        rids = list_records(c)
        if not rids:
            print(f"  {c}: 0 records — skip"); continue
        random.Random(args.seed * 31 + hash(c) % 1000).shuffle(rids)
        n_val = max(1, int(len(rids) * args.val_fraction))
        val_rids = rids[:n_val]
        train_rids = rids[n_val:]
        train_pool[c] = train_rids
        # Pre-load val GT once.
        for rid in val_rids:
            try:
                bdf = pd.read_parquet(_beat_path(c, rid), columns=["sample"])
                peaks = np.sort(bdf["sample"].to_numpy(dtype=np.int64))
                if peaks.size >= 5:
                    val_specs.append((c, rid, peaks, str(_signal_path(c, rid))))
            except Exception:
                pass
        print(f"  {c}: {len(train_rids)} train, {len(val_rids)} val")

    print("\nBuilding train dataset...")
    train_ds = RPeakDataset(train_pool, args.n_windows_per_epoch, base_seed=args.seed)
    print(f"  Train pool: {len(train_ds._records)} records, {len(train_ds)} windows/epoch")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=args.num_workers > 0)

    model = RPeakUNet(n_channels=2, base_channels=args.base_channels,
                      depth=args.depth, kernel=args.kernel,
                      dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nRPeakUNet params: {n_params:,}")

    # BCE with positive weighting (positives are rare ~1-2%).
    pos_weight = torch.tensor([10.0]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    tol_samples = int(round(args.tolerance_ms * SOURCE_HZ / 1000.0))

    best_val_f1 = -1.0; best_epoch = 0
    history = []
    print("\nTraining...")
    for epoch in range(1, args.epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        t0 = time.time()
        total = 0.0; n = 0
        for sig, tgt in tqdm(train_loader, desc=f"  epoch {epoch}", leave=False):
            sig = sig.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True).unsqueeze(1)
            logits = model(sig)
            loss = criterion(logits, tgt)
            optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item(); n += 1
        train_loss = total / max(n, 1)
        # Quick eval.
        model.eval()
        val_metrics = evaluate_held_out(model, val_specs, tol_samples, device)
        scheduler.step()
        elapsed = time.time() - t0
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val": val_metrics, "elapsed_s": elapsed})
        ov = val_metrics.get("overall", {})
        print(f"Epoch {epoch:3d}/{args.epochs} | train_loss={train_loss:.4f} | "
              f"val_F1={ov.get('f1', 0):.4f} sens={ov.get('sens', 0):.4f} ppv={ov.get('ppv', 0):.4f} | "
              f"{elapsed:.1f}s", flush=True)
        if ov.get("f1", 0) > best_val_f1:
            best_val_f1 = ov["f1"]; best_epoch = epoch
            model.save(output_dir / "best.pt")

    print(f"\nBest val F1: {best_val_f1:.4f} at epoch {best_epoch}")
    results = {"args": vars(args), "best_epoch": best_epoch,
               "best_val_f1": best_val_f1, "history": history,
               "n_params": n_params}
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {output_dir}/results.json")


if __name__ == "__main__":
    main()
