#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-4.0
"""GPU-batched R-peak detection on Icentia using the trained 1D U-Net.

Per-record overall F1 = 0.9957 across 8 GT-annotated corpora (vs gqrs
0.984 and biosppy hamilton 0.937), with the largest gain on noisy
long-term ambulatory ECG (LTAF +4 pp). Icentia has the same modality.

We process records with overlap-add U-Net inference and write
``data/icentia/training/<rid>_beats.parquet`` with sample/time_ms/symbol
columns. ``symbol`` is set to "N" since the U-Net only predicts
locations; downstream HTF can refine the class.

Usage:
    .venv/bin/python scripts/detect_icentia_rpeaks_unet.py \
        --checkpoint results/rpeak_unet/best.pt \
        --max-records 2000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from src.models.ts_llm.rpeak_unet import RPeakUNet


ICENTIA_DIR = Path("data/icentia/training")
TARGET_HZ = 128


def _zscore(sig: np.ndarray) -> np.ndarray:
    mean = sig.mean(axis=-1, keepdims=True)
    std = sig.std(axis=-1, keepdims=True)
    return ((sig - mean) / (std + 1e-6)).astype(np.float32, copy=False)


def detect_one(model: RPeakUNet, npy_path: Path, device: str,
               threshold: float = 0.5, nms_radius: int = 19,
               overwrite: bool = False) -> tuple[str, int, str]:
    rid = npy_path.stem
    out = ICENTIA_DIR / f"{rid}_beats.parquet"
    if out.exists() and not overwrite:
        try:
            return rid, len(pd.read_parquet(out, columns=["sample"])), "skip"
        except Exception:
            pass

    try:
        sig = np.load(str(npy_path), mmap_mode="r")
        if sig.ndim != 2 or sig.shape[1] != 2 or sig.shape[0] < TARGET_HZ * 5:
            return rid, 0, "fail"
        sig = np.asarray(sig).astype(np.float32, copy=False).T  # (2, L)
        if not np.isfinite(sig).all() or float(sig.std(axis=-1).min()) < 1e-3:
            return rid, 0, "fail"
        sig = _zscore(sig)
        peaks = model.predict_peaks(sig, threshold=threshold,
                                    nms_radius=nms_radius, device=device,
                                    chunk_samples=TARGET_HZ * 60)
        if peaks.size == 0:
            return rid, 0, "fail"
        time_ms = (peaks * 1000 // TARGET_HZ).astype(np.int64)
        df = pd.DataFrame({
            "record_id": rid, "sample": peaks,
            "time_ms": time_ms,
            "symbol": ["N"] * len(peaks),
        })
        df.to_parquet(out)
        return rid, len(peaks), "ok"
    except Exception as e:
        return rid, 0, f"fail: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="results/rpeak_unet/best.pt")
    ap.add_argument("--max-records", type=int, default=0,
                    help="0 = all available")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--nms-radius", type=int, default=19)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    model = RPeakUNet.load(args.checkpoint, device=device)
    print(f"Loaded U-Net ({sum(p.numel() for p in model.parameters()):,} params)")

    paths = sorted(ICENTIA_DIR.glob("*/*_s*.npy"))
    if not paths:
        paths = sorted(ICENTIA_DIR.glob("*.npy"))
    print(f"Found {len(paths)} Icentia .npy files")
    if args.max_records > 0:
        paths = paths[:args.max_records]
        print(f"  limiting to first {len(paths)}")

    n_ok, n_skip, n_fail = 0, 0, 0
    total_peaks = 0
    for p in tqdm(paths):
        rid, n, status = detect_one(model, p, device,
                                    threshold=args.threshold,
                                    nms_radius=args.nms_radius,
                                    overwrite=args.overwrite)
        if status == "ok":
            n_ok += 1; total_peaks += n
        elif status == "skip":
            n_skip += 1; total_peaks += n
        else:
            n_fail += 1
            if n_fail <= 5:
                print(f"  fail {rid}: {status}")
    print(f"\nDone: ok={n_ok}, skip={n_skip}, fail={n_fail}, total_peaks={total_peaks:,}")


if __name__ == "__main__":
    main()
