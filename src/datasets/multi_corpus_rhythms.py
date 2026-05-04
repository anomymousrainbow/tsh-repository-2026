# SPDX-License-Identifier: CC-BY-NC-4.0
"""Multi-corpus rhythm dataset for RhythmFromBeats pretraining.

For each rhythm bout in each corpus, slice the per-beat windows that fall
inside the bout and yield the (signals, rr_history, label_history,
rr_extra, valid_mask, label) tuple expected by the rhythm head.

Supported corpora and their layout:

- LTAF: signal `data/ltafdb/training/<rid>/<rid>.npy`,
        beats  `data/ltafdb/ltaf_haystack/beat_timelines/<rid>.parquet`,
        rhythms `data/ltafdb/ltaf_haystack/timelines/<rid>.parquet`
- AFDB: signal `data/afdb/training/<rid>/<rid>.npy`,
        beats  `data/afdb/training/<rid>_beats.parquet`,
        rhythms `data/afdb/training/<rid>_rhythms.parquet`
- CPSC2021: signal `data/cpsc2021/training/<rid>.npy`,
        beats  `data/cpsc2021/training/<rid>_beats.parquet`,
        labels (one per record): `data/cpsc2021/labels.csv`
            mapping {NSR -> NSR, AFIB -> AFIB, PAF -> AFIB}
- Icentia: signal `data/icentia/training/<rid>/<rid>.npy`,
        beats  `data/icentia/training/<rid>_beats.parquet` (R-peaks detected
            via biosppy; symbols are all "N"),
        rhythms `data/icentia/training/<rid>_rhythms.parquet`

Each instance is a 10-s rhythm bout (configurable). The HTF embedder
expects per-beat 2-s windows + RR/label history; padding policy:
``min_beats`` controls minimum beats per bout, ``max_beats`` truncates.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from src.models.ts_llm.ecg_beat_htf import BEAT_CLASS_NAMES


SOURCE_HZ = 128
BEAT_WINDOW_S = 2.0
BEAT_WINDOW_SAMPLES = int(BEAT_WINDOW_S * SOURCE_HZ)  # 256
HALF_BEAT = BEAT_WINDOW_SAMPLES // 2
HISTORY_K = 5
BEAT_LABEL_TO_IDX = {n: i for i, n in enumerate(BEAT_CLASS_NAMES)}  # N=0,A=1,V=2

# CPSC2021 record-level → unified rhythm label.
CPSC_LABEL_MAP = {"NSR": "NSR", "AFIB": "AFIB", "PAF": "AFIB"}


def _zscore(chunk: np.ndarray) -> np.ndarray:
    mean = chunk.mean(axis=-1, keepdims=True)
    std = chunk.std(axis=-1, keepdims=True)
    return ((chunk - mean) / (std + 1e-6)).astype(np.float32, copy=False)


def _signal_path(corpus: str, rid: str) -> Path:
    if corpus in ("ltaf", "afdb", "icentia"):
        return Path(f"data/{'ltafdb' if corpus == 'ltaf' else corpus}/training/{rid}/{rid}.npy")
    if corpus == "cpsc2021":
        return Path(f"data/cpsc2021/training/{rid}.npy")
    raise ValueError(corpus)


def _beat_path(corpus: str, rid: str) -> Path:
    if corpus == "ltaf":
        return Path(f"data/ltafdb/ltaf_haystack/beat_timelines/{rid}.parquet")
    if corpus == "afdb":
        return Path(f"data/afdb/training/{rid}_beats.parquet")
    if corpus == "cpsc2021":
        return Path(f"data/cpsc2021/training/{rid}_beats.parquet")
    if corpus == "icentia":
        return Path(f"data/icentia/training/{rid}_beats.parquet")
    raise ValueError(corpus)


def _rhythms_for_record(corpus: str, rid: str, total_samples: int,
                        cpsc_labels: dict | None = None,
                       ) -> List[Tuple[int, int, str]]:
    """Return rhythm bouts as a list of (start_sample, end_sample, label)."""
    if corpus == "ltaf":
        df = pd.read_parquet(
            f"data/ltafdb/ltaf_haystack/timelines/{rid}.parquet"
        )
        return [(int(r.start_sample), int(r.end_sample), str(r.activity))
                for r in df.itertuples(index=False)]
    if corpus == "afdb":
        df = pd.read_parquet(f"data/afdb/training/{rid}_rhythms.parquet")
        return [(int(r.start_sample), int(r.end_sample), str(r.activity))
                for r in df.itertuples(index=False)]
    if corpus == "icentia":
        df = pd.read_parquet(f"data/icentia/training/{rid}_rhythms.parquet")
        return [(int(r.start_sample), int(r.end_sample), str(r.activity))
                for r in df.itertuples(index=False)]
    if corpus == "cpsc2021":
        # One record-level label; treat the whole file as a single bout.
        if cpsc_labels is None:
            return []
        lbl = cpsc_labels.get(rid)
        if not lbl:
            return []
        mapped = CPSC_LABEL_MAP.get(lbl)
        if mapped is None:
            return []
        return [(0, total_samples, mapped)]
    if corpus == "nsrdb":
        # 18 healthy subjects, entire 24h record is NSR.
        return [(0, total_samples, "NSR")]
    if corpus == "mitdb":
        # rhythm parquet was extracted via scripts/extract_mitdb_rhythms.py
        path = Path(f"data/mitdb/training/{rid}_rhythms.parquet")
        if not path.exists():
            return []
        df = pd.read_parquet(path)
        return [(int(r.start_sample), int(r.end_sample), str(r.activity))
                for r in df.itertuples(index=False)]
    if corpus in ("svdb", "incartdb", "ltdb"):
        # These have <=12 rhythm-change events across the whole corpus —
        # not worth wiring up. Used by the HTF beats pretrain only.
        return []
    raise ValueError(corpus)


def _load_cpsc_labels() -> dict:
    df = pd.read_csv("data/cpsc2021/labels.csv")
    return dict(zip(df["record_id"], df["label"]))


class MultiCorpusRhythmFromBeatsDataset(Dataset):
    """Beat-sequence rhythm dataset across LTAF/CPSC2021/AFDB/Icentia.

    Args:
        corpus_records: {corpus_name: [rid, ...]}.
        classes: ordered list of rhythm labels to keep. Anything outside is
            ignored. Pass binary ["NSR", "AFIB"] for cross-corpus pretrain;
            pass the LTAF 6-class list for fine-tune.
        window_seconds: rhythm bout window length.
        max_beats: cap beats per bout (truncate by even subsampling).
        min_beats: drop bouts with fewer than this many beats.
        max_bouts_per_record: per-corpus per-record cap to avoid Icentia
            dwarfing LTAF when set_epoch redraws.
        history_k: HTF history length.
        base_seed: epoch RNG.
    """

    def __init__(
        self,
        corpus_records: Dict[str, List[str]],
        classes: List[str],
        window_seconds: float = 10.0,
        max_beats: int = 32,
        min_beats: int = 4,
        max_bouts_per_record: int = 0,  # 0 = no cap
        history_k: int = HISTORY_K,
        base_seed: int = 42,
    ):
        self.class_names = list(classes)
        self.label_to_idx = {n: i for i, n in enumerate(self.class_names)}
        self.window_seconds = float(window_seconds)
        self.window_samples = int(round(window_seconds * SOURCE_HZ))
        self.max_beats = int(max_beats)
        self.min_beats = int(min_beats)
        self.max_bouts_per_record = int(max_bouts_per_record)
        self.history_k = int(history_k)
        self.base_seed = int(base_seed)

        cpsc_labels = _load_cpsc_labels() if "cpsc2021" in corpus_records else None

        # Per-record cache for fast in-window beat lookup. Each entry:
        # (corpus, rid, signal_path, beat_samples, beat_labels (-1 unknown),
        #  bouts (filtered), total_samples)
        self._record_data: List[Tuple[str, str, str, np.ndarray, np.ndarray, list, int]] = []
        for corpus, rids in corpus_records.items():
            for rid in tqdm(rids, desc=f"index {corpus}", leave=False):
                spath = _signal_path(corpus, rid)
                bpath = _beat_path(corpus, rid)
                if not spath.exists() or not bpath.exists():
                    continue
                try:
                    mm = np.load(str(spath), mmap_mode="r")
                    if mm.ndim != 2 or mm.shape[1] != 2:
                        continue
                    total_samples = int(mm.shape[0])
                    bdf = pd.read_parquet(bpath, columns=["sample", "symbol"])
                except Exception as e:
                    print(f"  skip {corpus}/{rid}: {e}")
                    continue
                # Keep only N/A/V beats (others get -1 label).
                bsamples = bdf["sample"].to_numpy(dtype=np.int64)
                order = np.argsort(bsamples, kind="mergesort")
                bsamples = bsamples[order]
                blabels = np.array([
                    BEAT_LABEL_TO_IDX[s] if s in BEAT_LABEL_TO_IDX else -1
                    for s in bdf["symbol"].to_numpy()[order]
                ], dtype=np.int64)
                # Drop unknown beats from the sequence entirely (Icentia
                # detected peaks are all "N", so they survive; CPSC2021 has
                # +/?/F that we drop).
                keep = blabels >= 0
                bsamples = bsamples[keep]; blabels = blabels[keep]
                if bsamples.size == 0:
                    continue
                bouts = _rhythms_for_record(corpus, rid, total_samples, cpsc_labels)
                bouts = [(s, e, lbl) for (s, e, lbl) in bouts
                         if lbl in self.label_to_idx]
                if not bouts:
                    continue
                self._record_data.append(
                    (corpus, rid, str(spath), bsamples, blabels, bouts, total_samples)
                )

        self.entries: List[Tuple[int, int, int, int]] = []  # (record_idx, ws, we, label_idx)
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        rng = random.Random(self.base_seed * 1_000_003 + epoch)
        entries: List[Tuple[int, int, int, int]] = []
        min_overlap = max(1, self.window_samples // 2)
        for ridx, (corpus, rid, spath, bsamples, blabels, bouts, total) in enumerate(
            self._record_data
        ):
            per_record_count = 0
            # Sample one window per bout per epoch, with a random offset
            # such that the window overlaps the bout by at least
            # min(window/2, bout_len). Truncate per record if cap is set.
            random.Random(epoch * 17 + ridx).shuffle(bouts)
            for start, end, lbl in bouts:
                if (
                    self.max_bouts_per_record > 0
                    and per_record_count >= self.max_bouts_per_record
                ):
                    break
                bout_len = max(1, end - start)
                target = min(min_overlap, bout_len)
                low = max(0, start - self.window_samples + target)
                high = min(total - self.window_samples, end - target)
                if high < low:
                    continue
                ws = rng.randint(low, high)
                we = ws + self.window_samples
                lo = np.searchsorted(bsamples, ws, side="left")
                hi = np.searchsorted(bsamples, we, side="right")
                if (hi - lo) < self.min_beats:
                    continue
                entries.append((ridx, ws, we, self.label_to_idx[lbl]))
                per_record_count += 1
        self.entries = entries

    @property
    def labels(self) -> np.ndarray:
        return np.array([e[3] for e in self.entries], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        ridx, ws, we, label = self.entries[idx]
        corpus, rid, spath, bsamples, blabels, bouts, total = self._record_data[ridx]
        lo = np.searchsorted(bsamples, ws, side="left")
        hi = np.searchsorted(bsamples, we, side="right")
        if (hi - lo) > self.max_beats:
            picks = np.linspace(lo, hi - 1, self.max_beats).astype(np.int64)
        else:
            picks = np.arange(lo, hi)

        beat_signals = np.zeros(
            (self.max_beats, 2, BEAT_WINDOW_SAMPLES), dtype=np.float32
        )
        rr_history = np.zeros((self.max_beats, self.history_k), dtype=np.float32)
        label_history = -np.ones((self.max_beats, self.history_k), dtype=np.int64)
        rr_extra = np.zeros((self.max_beats, 1), dtype=np.float32)
        valid_mask = np.zeros((self.max_beats,), dtype=bool)

        mm = np.load(spath, mmap_mode="r")
        for slot, bi in enumerate(picks):
            sample = int(bsamples[bi])
            bs_start = sample - HALF_BEAT
            bs_end = bs_start + BEAT_WINDOW_SAMPLES
            clip_start = max(0, bs_start)
            clip_end = min(total, bs_end)
            chunk = np.asarray(mm[clip_start:clip_end]).astype(np.float32, copy=False)
            sig = np.ascontiguousarray(chunk.T)
            sig = _zscore(sig)
            target = np.zeros((2, BEAT_WINDOW_SAMPLES), dtype=np.float32)
            offset = clip_start - bs_start
            target[:, offset:offset + sig.shape[1]] = sig
            beat_signals[slot] = target

            for k in range(self.history_k):
                prev_pos = bi - 1 - k
                if prev_pos < 0:
                    break
                next_pos = prev_pos + 1
                rr = (int(bsamples[next_pos]) - int(bsamples[prev_pos])) / SOURCE_HZ
                if rr <= 0 or rr > 3.0:
                    rr = 0.0
                rr_history[slot, k] = rr
                label_history[slot, k] = int(blabels[prev_pos])

            if slot > 0:
                prev_in_bout = int(bsamples[picks[slot - 1]])
                rr_extra[slot, 0] = max(
                    0.0, min(3.0, (sample - prev_in_bout) / SOURCE_HZ)
                )
            valid_mask[slot] = True

        return (
            torch.from_numpy(beat_signals),
            torch.from_numpy(rr_history),
            torch.from_numpy(label_history),
            torch.from_numpy(rr_extra),
            torch.from_numpy(valid_mask),
            int(label),
        )


def list_corpus_rhythm_records(corpus: str) -> List[str]:
    """Return record IDs that have BOTH signals and beat+rhythm metadata."""
    if corpus == "ltaf":
        out = []
        for d in Path("data/ltafdb/training").iterdir():
            rid = d.name
            if not (d / f"{rid}.npy").exists(): continue
            if not Path(f"data/ltafdb/ltaf_haystack/beat_timelines/{rid}.parquet").exists(): continue
            if not Path(f"data/ltafdb/ltaf_haystack/timelines/{rid}.parquet").exists(): continue
            out.append(rid)
        return sorted(out)
    if corpus == "afdb":
        out = []
        for d in Path("data/afdb/training").iterdir():
            if not d.is_dir(): continue
            rid = d.name
            if not (d / f"{rid}.npy").exists(): continue
            if not Path(f"data/afdb/training/{rid}_beats.parquet").exists(): continue
            if not Path(f"data/afdb/training/{rid}_rhythms.parquet").exists(): continue
            out.append(rid)
        return sorted(out)
    if corpus == "cpsc2021":
        labs = _load_cpsc_labels()
        out = []
        for f in Path("data/cpsc2021/training").glob("*.npy"):
            rid = f.stem
            if rid not in labs: continue
            if not Path(f"data/cpsc2021/training/{rid}_beats.parquet").exists(): continue
            out.append(rid)
        return sorted(out)
    if corpus == "icentia":
        out = []
        for d in Path("data/icentia/training").iterdir():
            if not d.is_dir(): continue
            rid = d.name
            if not (d / f"{rid}.npy").exists(): continue
            if not Path(f"data/icentia/training/{rid}_beats.parquet").exists(): continue
            if not Path(f"data/icentia/training/{rid}_rhythms.parquet").exists(): continue
            out.append(rid)
        return sorted(out)
    if corpus == "nsrdb":
        # No per-record rhythm parquet — every record is NSR by construction.
        out = []
        for d in Path("data/nsrdb/training").iterdir():
            if not d.is_dir(): continue
            rid = d.name
            if not (d / f"{rid}.npy").exists(): continue
            if not Path(f"data/nsrdb/training/{rid}_beats.parquet").exists(): continue
            out.append(rid)
        return sorted(out)
    if corpus == "mitdb":
        out = []
        for d in Path("data/mitdb/training").iterdir():
            if not d.is_dir(): continue
            rid = d.name
            if not (d / f"{rid}.npy").exists(): continue
            if not Path(f"data/mitdb/training/{rid}_beats.parquet").exists(): continue
            if not Path(f"data/mitdb/training/{rid}_rhythms.parquet").exists(): continue
            out.append(rid)
        return sorted(out)
    if corpus in ("svdb", "incartdb", "ltdb"):
        # No per-record rhythm labels in our pipeline; useful for HTF beat
        # pretrain only. Listing them here returns empty so they're skipped.
        return []
    raise ValueError(corpus)
