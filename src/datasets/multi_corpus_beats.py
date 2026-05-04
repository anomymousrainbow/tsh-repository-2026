# SPDX-License-Identifier: CC-BY-NC-4.0
"""Multi-corpus beat dataset for HTF pretraining.

Combines LTAF + CPSC2021 + AFDB beat annotations under the unified
{N, A, V} taxonomy. Each entry yields a (signal, rr_history,
label_history, label) tuple compatible with `EcgBeatHTFClassifier`.

All corpora are 2-channel ECG resampled to 128 Hz. Per-corpus paths:

- LTAF:     data/ltafdb/training/<rid>/<rid>.npy
            data/ltafdb/ltaf_haystack/beat_timelines/<rid>.parquet
- CPSC2021: data/cpsc2021/training/<rid>.npy
            data/cpsc2021/training/<rid>_beats.parquet
- AFDB:     data/afdb/training/<rid>.npy
            data/afdb/training/<rid>_beats.parquet

Beat-symbol filter: keep only N, A, V (Q/+/F/etc dropped).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from src.models.ts_llm.ecg_beat_htf import BEAT_CLASS_NAMES


SOURCE_HZ = 128
WINDOW_SECONDS = 2
WINDOW_SAMPLES = WINDOW_SECONDS * SOURCE_HZ  # 256
HALF = WINDOW_SAMPLES // 2

CORPUS_PATHS = {
    "ltaf": {
        "signal_dir": Path("data/ltafdb/training"),
        "beat_dir": Path("data/ltafdb/ltaf_haystack/beat_timelines"),
        "signal_pattern": "{rid}/{rid}.npy",
        "beat_pattern": "{rid}.parquet",
    },
    "cpsc2021": {
        "signal_dir": Path("data/cpsc2021/training"),
        "beat_dir": Path("data/cpsc2021/training"),
        "signal_pattern": "{rid}.npy",
        "beat_pattern": "{rid}_beats.parquet",
    },
    "afdb": {
        "signal_dir": Path("data/afdb/training"),
        "beat_dir": Path("data/afdb/training"),
        "signal_pattern": "{rid}/{rid}.npy",
        "beat_pattern": "{rid}_beats.parquet",
    },
    # MIT-BIH-family beat-annotated databases (downloaded via
    # scripts/download_physionet_beats.py).
    "mitdb": {
        "signal_dir": Path("data/mitdb/training"),
        "beat_dir": Path("data/mitdb/training"),
        "signal_pattern": "{rid}/{rid}.npy",
        "beat_pattern": "{rid}_beats.parquet",
    },
    "svdb": {
        "signal_dir": Path("data/svdb/training"),
        "beat_dir": Path("data/svdb/training"),
        "signal_pattern": "{rid}/{rid}.npy",
        "beat_pattern": "{rid}_beats.parquet",
    },
    "nsrdb": {
        "signal_dir": Path("data/nsrdb/training"),
        "beat_dir": Path("data/nsrdb/training"),
        "signal_pattern": "{rid}/{rid}.npy",
        "beat_pattern": "{rid}_beats.parquet",
    },
    "incartdb": {
        "signal_dir": Path("data/incartdb/training"),
        "beat_dir": Path("data/incartdb/training"),
        "signal_pattern": "{rid}/{rid}.npy",
        "beat_pattern": "{rid}_beats.parquet",
    },
    "ltdb": {
        "signal_dir": Path("data/ltdb/training"),
        "beat_dir": Path("data/ltdb/training"),
        "signal_pattern": "{rid}/{rid}.npy",
        "beat_pattern": "{rid}_beats.parquet",
    },
    # Icentia uses U-Net detected R-peaks under
    # data/icentia/training/<rid>/<rid>.npy + <rid>_beats.parquet (flat).
    "icentia": {
        "signal_dir": Path("data/icentia/training"),
        "beat_dir": Path("data/icentia/training"),
        "signal_pattern": "{rid}/{rid}.npy",
        "beat_pattern": "{rid}_beats.parquet",
    },
}

# Datasets whose signal layout is `<signal_dir>/<rid>/<rid>.npy` (must
# enumerate by directory rather than by glob "*.npy").
NESTED_LAYOUT_CORPORA = {"ltaf", "afdb", "mitdb", "svdb", "nsrdb",
                         "incartdb", "ltdb", "icentia"}


def list_corpus_records(corpus: str) -> List[str]:
    """Return record IDs that have BOTH a signal .npy and a beats parquet."""
    cfg = CORPUS_PATHS[corpus]
    out = []
    if corpus == "ltaf":
        for d in cfg["signal_dir"].iterdir():
            if d.is_dir() and (d / f"{d.name}.npy").exists():
                if (cfg["beat_dir"] / f"{d.name}.parquet").exists():
                    out.append(d.name)
    elif corpus in NESTED_LAYOUT_CORPORA:
        if not cfg["signal_dir"].exists():
            return []
        for d in cfg["signal_dir"].iterdir():
            if d.is_dir() and (d / f"{d.name}.npy").exists():
                if (cfg["beat_dir"] / f"{d.name}_beats.parquet").exists():
                    out.append(d.name)
    else:
        for f in cfg["signal_dir"].glob("*.npy"):
            rid = f.stem
            if (cfg["beat_dir"] / f"{rid}_beats.parquet").exists():
                out.append(rid)
    return sorted(out)


def signal_path(corpus: str, rid: str) -> Path:
    cfg = CORPUS_PATHS[corpus]
    return cfg["signal_dir"] / cfg["signal_pattern"].format(rid=rid)


def beat_path(corpus: str, rid: str) -> Path:
    cfg = CORPUS_PATHS[corpus]
    return cfg["beat_dir"] / cfg["beat_pattern"].format(rid=rid)


def _zscore(chunk: np.ndarray) -> np.ndarray:
    mean = chunk.mean(axis=-1, keepdims=True)
    std = chunk.std(axis=-1, keepdims=True)
    return ((chunk - mean) / (std + 1e-6)).astype(np.float32, copy=False)


class MultiCorpusBeatsDataset(Dataset):
    """Beat windows from several corpora under the {N, A, V} taxonomy.

    Args:
        corpus_records: dict {corpus_name: [rid, ...]} listing which records
            from each corpus to include.
        history_k: number of preceding RR/labels to attach to each beat.
        negative_k: per-record N:non-N target ratio (float). Set to a large
            number (e.g. 10.0) to keep ~all N beats.
        base_seed: epoch RNG seed.
    """

    def __init__(
        self,
        corpus_records: Dict[str, List[str]],
        history_k: int = 5,
        negative_k: float = 2.0,
        base_seed: int = 42,
    ):
        self.class_names = list(BEAT_CLASS_NAMES)
        self.label_to_idx = {n: i for i, n in enumerate(self.class_names)}
        self.history_k = int(history_k)
        self.negative_k = float(negative_k)
        self.base_seed = int(base_seed)

        # Per-record cache: {(corpus, rid): (samples_arr, labels_arr (-1 for non-NAV),
        #                                    total_samples, signal_path)}
        self.beat_meta: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, int, str]] = {}
        # Per-record (corpus, rid, pos_idx, neg_idx) — ALWAYS-keep + downsample-target.
        self._record_pos_neg: List[Tuple[str, str, np.ndarray, np.ndarray]] = []

        for corpus, rids in corpus_records.items():
            for rid in tqdm(rids, desc=f"index {corpus}", leave=False):
                spath = signal_path(corpus, rid)
                bpath = beat_path(corpus, rid)
                if not spath.exists() or not bpath.exists():
                    continue
                try:
                    mm = np.load(str(spath), mmap_mode="r")
                    if mm.ndim != 2 or mm.shape[1] != 2:
                        continue
                    total_samples = int(mm.shape[0])
                    df = pd.read_parquet(bpath, columns=["sample", "symbol"]).sort_values("sample")
                except Exception as e:
                    print(f"  skip {corpus}/{rid}: {e}")
                    continue
                samples = df["sample"].to_numpy(dtype=np.int64)
                symbols = df["symbol"].to_numpy()
                labels = np.full(len(samples), -1, dtype=np.int8)
                for sym, idx in self.label_to_idx.items():
                    labels[symbols == sym] = idx
                # Beats whose 2-s window fits in the recording AND are N/A/V.
                valid = (
                    (samples >= HALF)
                    & (samples <= total_samples - HALF)
                    & (labels >= 0)
                )
                vidx = np.flatnonzero(valid)
                if vidx.size == 0:
                    continue
                vlbl = labels[vidx]
                pos_mask = vlbl != self.label_to_idx["N"]
                pos_idx = vidx[pos_mask]
                neg_idx = vidx[~pos_mask]
                self.beat_meta[(corpus, rid)] = (samples, labels, total_samples, str(spath))
                self._record_pos_neg.append((corpus, rid, pos_idx, neg_idx))

        self.entries: List[Tuple[str, str, int, int]] = []
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        rng = np.random.default_rng(self.base_seed * 1_000_003 + epoch)
        entries: List[Tuple[str, str, int, int]] = []
        for corpus, rid, pos_idx, neg_idx in self._record_pos_neg:
            samples, labels, _, _ = self.beat_meta[(corpus, rid)]
            for bi in pos_idx:
                entries.append((corpus, rid, int(bi), int(labels[bi])))
            n_target = int(round(self.negative_k * pos_idx.size))
            if n_target > 0 and neg_idx.size > 0:
                if n_target >= neg_idx.size:
                    picks = neg_idx
                else:
                    picks = rng.choice(neg_idx, size=n_target, replace=False)
                for bi in picks:
                    entries.append((corpus, rid, int(bi), int(labels[bi])))
        self.entries = entries

    @property
    def labels(self) -> np.ndarray:
        return np.array([e[3] for e in self.entries], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.entries)

    def _history(self, corpus: str, rid: str, beat_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        samples, labels, _, _ = self.beat_meta[(corpus, rid)]
        rr = np.zeros(self.history_k, dtype=np.float32)
        lbl = np.full(self.history_k, -1, dtype=np.int64)
        for k in range(self.history_k):
            prev_pos = beat_idx - 1 - k
            if prev_pos < 0:
                break
            next_pos = prev_pos + 1
            rr_v = (int(samples[next_pos]) - int(samples[prev_pos])) / SOURCE_HZ
            if rr_v <= 0 or rr_v > 3.0:
                rr_v = 0.0
            rr[k] = rr_v
            lbl[k] = int(labels[prev_pos])
        return rr, lbl

    def __getitem__(self, idx: int):
        corpus, rid, beat_idx, label = self.entries[idx]
        samples, _, total, spath = self.beat_meta[(corpus, rid)]
        center = int(samples[beat_idx])
        ws = center - HALF
        we = ws + WINDOW_SAMPLES
        ws_c = max(0, ws); we_c = min(total, we)
        mm = np.load(spath, mmap_mode="r")
        chunk = np.asarray(mm[ws_c:we_c]).astype(np.float32, copy=False)
        sig = np.ascontiguousarray(chunk.T)
        sig = _zscore(sig)
        if sig.shape[1] < WINDOW_SAMPLES:
            target = np.zeros((2, WINDOW_SAMPLES), dtype=np.float32)
            offset = ws_c - ws
            target[:, offset:offset + sig.shape[1]] = sig
            sig = target
        elif sig.shape[1] > WINDOW_SAMPLES:
            sig = sig[:, :WINDOW_SAMPLES]
        rr, lbl = self._history(corpus, rid, beat_idx)
        return (
            torch.from_numpy(sig).float(),
            torch.from_numpy(rr).float(),
            torch.from_numpy(lbl).long(),
            int(label),
        )
