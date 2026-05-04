#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Benchmark R-peak detectors against ground-truth annotations.

For each (corpus, record) we have signal + ground-truth R-peak samples,
run each detector and compute sensitivity / PPV / F1 with the AAMI EC57
tolerance window (default ±150 ms ≈ ±19 samples @ 128 Hz).

Detectors evaluated:
- biosppy `hamilton_segmenter`         (Hamilton & Tompkins) — what we use on Icentia
- biosppy `Pan_Tompkins_Plus_Plus_segmenter` (Pan-Tompkins++ enhanced)
- wfdb `xqrs_detect`                   (Pan-Tompkins-like, Chen et al.)
- wfdb `gqrs_detect`                   (Goldberger)

Per-record we run on lead 0, capped at `--seconds-per-record` to keep
runtime bounded (default 60 s).

Output: a CSV `results/rpeak_benchmark.csv` and a printed summary table.

Usage:
    .venv/bin/python scripts/benchmark_rpeak_detectors.py \
        --corpora ltaf cpsc2021 afdb mitdb svdb ltdb nsrdb incartdb \
        --max-records-per-corpus 30 --seconds-per-record 60
"""

from __future__ import annotations

import argparse
import csv
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SOURCE_HZ = 128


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


def list_records(corpus: str) -> list[str]:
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


def detect_hamilton(sig: np.ndarray, fs: int) -> np.ndarray:
    from biosppy.signals import ecg as bio_ecg
    res = bio_ecg.hamilton_segmenter(signal=sig, sampling_rate=fs)
    return np.asarray(res["rpeaks"], dtype=np.int64)


def detect_pan_tompkins_pp(sig: np.ndarray, fs: int) -> np.ndarray:
    from biosppy.signals import ecg as bio_ecg
    res = bio_ecg.Pan_Tompkins_Plus_Plus_segmenter(signal=sig, sampling_rate=fs)
    return np.asarray(res["rpeaks"], dtype=np.int64)


def detect_xqrs(sig: np.ndarray, fs: int) -> np.ndarray:
    import wfdb.processing as wp
    return np.asarray(wp.xqrs_detect(sig, fs=fs, verbose=False), dtype=np.int64)


def detect_gqrs(sig: np.ndarray, fs: int) -> np.ndarray:
    import wfdb.processing as wp
    return np.asarray(wp.gqrs_detect(sig, fs=fs), dtype=np.int64)


DETECTORS = {
    "hamilton (biosppy)": detect_hamilton,
    "pan_tompkins_pp (biosppy)": detect_pan_tompkins_pp,
    "xqrs (wfdb)": detect_xqrs,
    "gqrs (wfdb)": detect_gqrs,
}


def evaluate_detection(gt: np.ndarray, det: np.ndarray, tol_samples: int) -> tuple[int, int, int]:
    """Compute (TP, FP, FN) with greedy nearest-neighbour matching within tolerance."""
    if det.size == 0:
        return 0, 0, len(gt)
    if gt.size == 0:
        return 0, len(det), 0
    gt = np.sort(gt); det = np.sort(det)
    matched_gt = np.zeros(len(gt), dtype=bool)
    matched_det = np.zeros(len(det), dtype=bool)
    j = 0
    for i, g in enumerate(gt):
        # Advance j until det[j] is within tolerance lower bound.
        while j < len(det) and det[j] < g - tol_samples:
            j += 1
        # Try det[j] then det[j+1] for nearest match within tolerance.
        best_k = -1; best_d = tol_samples + 1
        k = j
        while k < len(det) and det[k] <= g + tol_samples:
            if not matched_det[k]:
                d = abs(det[k] - g)
                if d < best_d:
                    best_d = d; best_k = k
            k += 1
        if best_k >= 0:
            matched_gt[i] = True; matched_det[best_k] = True
    tp = int(matched_gt.sum())
    fn = int((~matched_gt).sum())
    fp = int((~matched_det).sum())
    return tp, fp, fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", type=str, nargs="+",
                    default=["ltaf", "cpsc2021", "afdb", "mitdb", "svdb",
                             "ltdb", "nsrdb", "incartdb"])
    ap.add_argument("--detectors", type=str, nargs="+",
                    default=list(DETECTORS.keys()))
    ap.add_argument("--max-records-per-corpus", type=int, default=30)
    ap.add_argument("--seconds-per-record", type=float, default=60.0)
    ap.add_argument("--tolerance-ms", type=float, default=150.0)
    ap.add_argument("--output-csv", type=str,
                    default="results/rpeak_benchmark.csv")
    args = ap.parse_args()

    tol_samples = int(round(args.tolerance_ms * SOURCE_HZ / 1000.0))
    win_samples = int(round(args.seconds_per_record * SOURCE_HZ))
    print(f"Tolerance: ±{tol_samples} samples (~±{args.tolerance_ms} ms)")
    print(f"Window per record: {win_samples} samples ({args.seconds_per_record} s)\n")

    rows = []
    # Per-(corpus, detector) running totals.
    agg: dict[tuple[str, str], dict[str, float]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0, "elapsed_s": 0.0, "records": 0}
    )

    for corpus in args.corpora:
        rids = list_records(corpus)
        if not rids:
            print(f"=== {corpus}: no records — skip ===")
            continue
        if args.max_records_per_corpus > 0:
            rids = rids[: args.max_records_per_corpus]
        print(f"=== {corpus}: {len(rids)} records ===")
        for rid in rids:
            try:
                mm = np.load(str(_signal_path(corpus, rid)), mmap_mode="r")
                sig = np.asarray(mm[:win_samples, 0]).astype(np.float64, copy=False)
                if sig.size < SOURCE_HZ * 5 or float(np.std(sig)) < 1e-3:
                    continue
                bdf = pd.read_parquet(_beat_path(corpus, rid),
                                      columns=["sample"])
                gt = bdf["sample"].to_numpy(dtype=np.int64)
                gt = gt[(gt >= 0) & (gt < win_samples)]
                if gt.size < 5:
                    continue
            except Exception as e:
                print(f"  skip {corpus}/{rid}: {e}")
                continue

            for det_name in args.detectors:
                fn_det = DETECTORS[det_name]
                t0 = time.time()
                try:
                    det = fn_det(sig, SOURCE_HZ)
                except Exception as e:
                    print(f"  {det_name} fail {corpus}/{rid}: {e}")
                    continue
                el = time.time() - t0
                tp, fp, fn = evaluate_detection(gt, det, tol_samples)
                rows.append({
                    "corpus": corpus, "record": rid, "detector": det_name,
                    "n_gt": len(gt), "n_det": len(det),
                    "tp": tp, "fp": fp, "fn": fn,
                    "sens": tp / max(1, tp + fn),
                    "ppv": tp / max(1, tp + fp),
                    "f1": (2 * tp) / max(1, 2 * tp + fp + fn),
                    "elapsed_s": el,
                })
                a = agg[(corpus, det_name)]
                a["tp"] += tp; a["fp"] += fp; a["fn"] += fn
                a["elapsed_s"] += el; a["records"] += 1

    # Save per-record CSV.
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_csv, "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    print(f"\nPer-record CSV → {args.output_csv}")

    # Summary table.
    print(f"\n{'='*100}")
    print(f"{'CORPUS':<12} {'DETECTOR':<28} {'#REC':>5} {'#GT':>8} "
          f"{'SENS':>7} {'PPV':>7} {'F1':>7} {'AVG-S':>7}")
    print('='*100)
    for (corpus, det), v in sorted(agg.items()):
        n_gt = v["tp"] + v["fn"]
        sens = v["tp"] / max(1, n_gt)
        ppv = v["tp"] / max(1, v["tp"] + v["fp"])
        f1 = (2 * v["tp"]) / max(1, 2 * v["tp"] + v["fp"] + v["fn"])
        avg_s = v["elapsed_s"] / max(1, v["records"])
        print(f"{corpus:<12} {det:<28} {v['records']:>5} {int(n_gt):>8} "
              f"{sens:>7.4f} {ppv:>7.4f} {f1:>7.4f} {avg_s:>7.2f}")

    # Cross-corpus averages per detector.
    print(f"\n{'='*100}")
    print(f"{'DETECTOR':<28} {'#REC':>5} {'#GT':>8} {'SENS':>7} {'PPV':>7} {'F1':>7}")
    print('='*100)
    by_det: dict[str, dict[str, float]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0, "records": 0}
    )
    for (corpus, det), v in agg.items():
        d = by_det[det]
        d["tp"] += v["tp"]; d["fp"] += v["fp"]; d["fn"] += v["fn"]
        d["records"] += v["records"]
    for det, v in sorted(by_det.items()):
        n_gt = v["tp"] + v["fn"]
        sens = v["tp"] / max(1, n_gt)
        ppv = v["tp"] / max(1, v["tp"] + v["fp"])
        f1 = (2 * v["tp"]) / max(1, 2 * v["tp"] + v["fp"] + v["fn"])
        print(f"{det:<28} {v['records']:>5} {int(n_gt):>8} "
              f"{sens:>7.4f} {ppv:>7.4f} {f1:>7.4f}")


if __name__ == "__main__":
    main()
