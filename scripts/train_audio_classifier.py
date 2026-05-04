#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-4.0
"""
Train the AST-based audio chunk classifier for Audio-Haystack pre-pass.

Tiles every soundscape under ``data/audio_haystack/output[_anomalies]/`` on a
fixed time grid (``--chunk-seconds``, default 1 s) and labels each chunk via
its dominant overlap with the soundscape's JAMS events:

    1. Anomaly events (sandbox.audio_haystack.anomalies, crying_baby /
       glass_breaking) take precedence — they're the rarest, most
       informative labels.
    2. Else the foreground UrbanSound class with greatest overlap.
    3. Else ``background`` (residential loop only).

Body weights from ``Adam-ousse/ast-urbansound8k-finetuned-fold10`` are kept
frozen; only the swapped-in 12-way head is trained. Saves the best (macro F1)
checkpoint to ``results/audio_classifier/best_classifier.pt`` plus a JSON
metrics summary.

Usage:
    .venv/bin/python3 scripts/train_audio_classifier.py \\
        --epochs 10 --batch-size 32

    # Quick smoke test (one ctx bin, capped soundscapes):
    .venv/bin/python3 scripts/train_audio_classifier.py \\
        --epochs 2 --batch-size 16 --max-soundscapes-per-cell 50
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import jams
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from src.datasets.audio_haystack.loader import (
    AUDIO_OUTPUT_ROOT,
    AUDIO_OUTPUT_ROOT_ANOMALIES,
    SOURCE_HZ,
    read_audio_haystack_sandbox,
)
from src.models.ts_llm.audio_classifier import (
    AUDIO_CLASS_NAMES,
    AST_DEFAULT_MODEL_ID,
    AudioASTClassifier,
    BACKGROUND_CLASS,
)


CONTEXT_DIRS = ("100s", "15min", "30min", "1h")
SPLIT_NAMES = ("train", "val", "test")


# ---------------------------------------------------------------------------
# Soundscape indexing — events from JAMS + anomalies from sandbox
# ---------------------------------------------------------------------------


def _events_from_jams(jams_path: Path) -> Tuple[List[Tuple[float, float, str]], List[Tuple[float, float, str]]]:
    """Return ``(foreground_events, anomaly_events)`` as lists of
    ``(start_s, end_s, label)`` tuples in soundscape-relative seconds."""
    j = jams.load(str(jams_path))
    ann = j.search(namespace="scaper")[0]
    fg: List[Tuple[float, float, str]] = []
    for ev in ann.data:
        if ev.value.get("role") != "foreground":
            continue
        t = float(ev.time)
        d = float(ev.duration)
        lbl = str(ev.value.get("label"))
        fg.append((t, t + d, lbl))
    sb = read_audio_haystack_sandbox(j)
    ano: List[Tuple[float, float, str]] = []
    for a in (sb.get("anomalies") or []):
        t = float(a.get("event_time", 0.0))
        d = float(a.get("event_duration", 0.0))
        lbl = str(a.get("label"))
        ano.append((t, t + d, lbl))
    return fg, ano


def _label_chunk(
    chunk_start_s: float,
    chunk_end_s: float,
    fg: List[Tuple[float, float, str]],
    ano: List[Tuple[float, float, str]],
    min_overlap_s: float,
) -> str:
    """Return the chunk's label by dominant overlap. Anomaly > foreground > background."""
    # Anomalies first — rarest signal, take precedence on overlap.
    best_lbl = None
    best_ov = min_overlap_s
    for s, e, lbl in ano:
        ov = max(0.0, min(e, chunk_end_s) - max(s, chunk_start_s))
        if ov > best_ov:
            best_ov, best_lbl = ov, lbl
    if best_lbl is not None:
        return best_lbl
    for s, e, lbl in fg:
        ov = max(0.0, min(e, chunk_end_s) - max(s, chunk_start_s))
        if ov > best_ov:
            best_ov, best_lbl = ov, lbl
    return best_lbl if best_lbl is not None else BACKGROUND_CLASS


def _walk_soundscapes(root: Path, split: str) -> List[Path]:
    """Yield soundscape directories under ``root/<ctx>/<split>/<idx>/``."""
    out: List[Path] = []
    for ctx in CONTEXT_DIRS:
        cell = root / ctx / split
        if not cell.exists():
            continue
        for child in sorted(cell.iterdir()):
            if not child.is_dir():
                continue
            if (child / "soundscape.jams").exists() and (child / "soundscape.wav").exists():
                out.append(child)
    return out


def _audio_path_for(soundscape_dir: Path) -> Path:
    """Prefer the float32 .npy memmap if it exists (10-100x faster)."""
    npy = soundscape_dir / "soundscape.npy"
    return npy if npy.exists() else soundscape_dir / "soundscape.wav"


class AudioChunkDataset(Dataset):
    """Tiles soundscapes into fixed-length chunks with a single label each.

    Index entry: ``(audio_path, chunk_start_samples, chunk_end_samples, label_idx)``.
    Audio I/O at ``__getitem__`` time uses a per-worker memmap cache so cold
    page-cache hits stay cheap.
    """

    def __init__(
        self,
        root_normal: Path,
        root_anomalies: Path | None,
        split: str,
        chunk_seconds: float,
        min_overlap_seconds: float,
        max_soundscapes_per_cell: int | None = None,
        max_background_chunks: int | None = None,
        background_subsample_seed: int = 42,
    ):
        self.class_names = list(AUDIO_CLASS_NAMES)
        self.label_to_idx = {n: i for i, n in enumerate(self.class_names)}
        self.bg_idx = self.label_to_idx[BACKGROUND_CLASS]
        self.chunk_samples = int(round(chunk_seconds * SOURCE_HZ))
        self.entries: List[Tuple[Path, int, int, int]] = []

        sources: List[Tuple[Path, str]] = [(root_normal, "normal")]
        if root_anomalies is not None and root_anomalies.exists():
            sources.append((root_anomalies, "anomaly"))

        for src_root, src_kind in sources:
            for ctx in CONTEXT_DIRS:
                cell = src_root / ctx / split
                if not cell.exists():
                    continue
                soundscapes = sorted(p for p in cell.iterdir() if p.is_dir())
                if max_soundscapes_per_cell is not None:
                    soundscapes = soundscapes[:max_soundscapes_per_cell]
                for sd in tqdm(soundscapes, desc=f"  index {src_kind}/{ctx}/{split}", leave=False):
                    jp = sd / "soundscape.jams"
                    if not jp.exists():
                        continue
                    try:
                        fg, ano = _events_from_jams(jp)
                    except Exception:
                        continue
                    audio_path = _audio_path_for(sd)
                    # Total length — read frame count from .wav header (cheap)
                    try:
                        info = sf.info(str(sd / "soundscape.wav"))
                        n_total = int(info.frames)
                    except Exception:
                        continue
                    n_chunks = n_total // self.chunk_samples
                    for k in range(n_chunks):
                        s = k * self.chunk_samples
                        e = s + self.chunk_samples
                        lbl = _label_chunk(
                            s / SOURCE_HZ, e / SOURCE_HZ, fg, ano, min_overlap_seconds,
                        )
                        # Skip labels not in our vocab (defensive — anomaly labels
                        # outside crying_baby/glass_breaking would land here).
                        if lbl not in self.label_to_idx:
                            continue
                        self.entries.append((audio_path, s, e, self.label_to_idx[lbl]))

        # Optional background-class subsampling — keeps every foreground /
        # anomaly chunk and uniformly drops background until the cap is met.
        # Cuts training time substantially without hurting head quality, since
        # class-balanced loss already down-weights background chunks.
        if max_background_chunks is not None:
            bg = [e for e in self.entries if e[3] == self.bg_idx]
            non_bg = [e for e in self.entries if e[3] != self.bg_idx]
            if len(bg) > max_background_chunks:
                rng = random.Random(background_subsample_seed)
                bg = rng.sample(bg, max_background_chunks)
            self.entries = non_bg + bg
            random.Random(background_subsample_seed + 1).shuffle(self.entries)

        # Per-worker memmap cache. Lazily filled in __getitem__ so it survives
        # process forks without pickling open file handles.
        self._mm_cache: dict[Path, np.memmap] = {}

    @property
    def labels(self) -> np.ndarray:
        return np.array([e[3] for e in self.entries], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.entries)

    def _load_chunk(self, audio_path: Path, s: int, e: int) -> np.ndarray:
        if audio_path.suffix == ".npy":
            mm = self._mm_cache.get(audio_path)
            if mm is None:
                mm = np.load(str(audio_path), mmap_mode="r")
                self._mm_cache[audio_path] = mm
            return np.asarray(mm[s:e], dtype=np.float32)
        # Fallback — rare, only if .npy sidecars haven't been generated.
        with sf.SoundFile(str(audio_path)) as f:
            f.seek(s)
            data = f.read(e - s, dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1).astype(np.float32, copy=False)
        return data

    def __getitem__(self, idx: int):
        audio_path, s, e, label = self.entries[idx]
        chunk = self._load_chunk(audio_path, s, e)
        if chunk.shape[0] < self.chunk_samples:
            chunk = np.pad(chunk, (0, self.chunk_samples - chunk.shape[0]))
        return chunk, int(label)

    # Memmaps don't pickle — strip them when DataLoader copies the dataset.
    def __getstate__(self):
        state = self.__dict__.copy()
        state["_mm_cache"] = {}
        return state


# ---------------------------------------------------------------------------
# Cached features — skip the frozen 86 M-param AST body on every epoch
# ---------------------------------------------------------------------------


class CachedFeatureDataset(Dataset):
    """Pairs precomputed AST pooler features with their labels.

    Loaded as a memmap so peak RAM stays bounded even when the train cache
    is north of a gigabyte.
    """

    def __init__(self, feats_path: Path, labels_path: Path):
        self.feats = np.load(str(feats_path), mmap_mode="r")  # (N, hidden) fp16
        self.labels = np.load(str(labels_path), mmap_mode="r")  # (N,) int64
        assert len(self.feats) == len(self.labels), "feats/labels length mismatch"

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, idx: int):
        # Cast to fp32 here so collate stacks consistently and the head sees
        # full precision (the cache stays fp16 on disk to halve the footprint).
        feat = np.asarray(self.feats[idx], dtype=np.float32)
        return torch.from_numpy(feat), int(self.labels[idx])

    @property
    def labels_array(self) -> np.ndarray:
        return np.asarray(self.labels, dtype=np.int64)

    def __getstate__(self):
        # Memmaps don't pickle. Workers re-open via __setstate__.
        state = self.__dict__.copy()
        state["_feats_path"] = str(getattr(self.feats, "filename", ""))
        state["_labels_path"] = str(getattr(self.labels, "filename", ""))
        del state["feats"], state["labels"]
        return state

    def __setstate__(self, state):
        feats_path = state.pop("_feats_path", "")
        labels_path = state.pop("_labels_path", "")
        self.__dict__.update(state)
        self.feats = np.load(feats_path, mmap_mode="r")
        self.labels = np.load(labels_path, mmap_mode="r")


def _cache_args_hash(args, ast_model_id: str) -> str:
    """Stable cache fingerprint over the args that change chunk content."""
    payload = json.dumps({
        "ast_model_id": ast_model_id,
        "chunk_seconds": float(args.chunk_seconds),
        "min_overlap_seconds": float(args.min_overlap_seconds),
        "max_soundscapes_per_cell": args.max_soundscapes_per_cell,
        "max_background_chunks": args.max_background_chunks,
        "include_anomalies": bool(args.include_anomalies),
    }, sort_keys=True)
    return hashlib.sha1(payload.encode()).hexdigest()[:10]


def precompute_features(
    model: AudioASTClassifier,
    raw_dataset: "AudioChunkDataset",
    cache_dir: Path,
    split_name: str,
    args_hash: str,
    batch_size: int,
    num_workers: int,
    device: str,
) -> Tuple[Path, Path]:
    """Run the AST body once over every chunk; write fp16 pooler features +
    int64 labels to disk. Returns the two paths. Cache hits return early.

    Resume: a small sidecar ``<split>_<hash>_cursor.txt`` records the next
    chunk to write and is flushed every 32 batches. On interrupted runs the
    cursor stays on disk; the next launch reopens the same memmap in r+ mode
    and continues from there. The cursor is deleted only when precompute
    fully completes; a missing cursor + present labels file = "done".
    """
    from torch.utils.data import Subset

    cache_dir.mkdir(parents=True, exist_ok=True)
    feats_path = cache_dir / f"{split_name}_{args_hash}_feats.npy"
    labels_path = cache_dir / f"{split_name}_{args_hash}_labels.npy"
    cursor_path = cache_dir / f"{split_name}_{args_hash}_cursor.txt"

    n = len(raw_dataset)
    hidden = model.hidden_size

    # Done already? labels file present + no in-progress cursor.
    if (
        feats_path.exists() and labels_path.exists() and not cursor_path.exists()
    ):
        n_existing = int(np.load(str(labels_path), mmap_mode="r").shape[0])
        if n_existing == n:
            print(f"  cache hit: {feats_path} ({n_existing} chunks)")
            return feats_path, labels_path
        print(f"  cache stale (size {n_existing} vs dataset {n}); rebuilding")
        feats_path.unlink(missing_ok=True)
        labels_path.unlink(missing_ok=True)
        cursor_path.unlink(missing_ok=True)

    # Try to resume from a partial run.
    cur = 0
    feats_mm = None
    if feats_path.exists() and cursor_path.exists():
        try:
            saved = int(cursor_path.read_text().strip())
            existing = np.load(str(feats_path), mmap_mode="r")
            if existing.shape == (n, hidden) and 0 < saved < n:
                cur = saved
                del existing  # close read-only handle before reopening writable
                feats_mm = np.lib.format.open_memmap(str(feats_path), mode="r+")
                print(f"  resuming precompute from chunk {cur}/{n} "
                      f"({cur / n * 100:.1f}% already on disk)")
        except Exception as e:  # noqa: BLE001
            print(f"  resume failed ({e!r}); starting from scratch")
            cur = 0
            feats_mm = None

    if feats_mm is None:
        feats_path.unlink(missing_ok=True)
        cursor_path.unlink(missing_ok=True)
        feats_mm = np.lib.format.open_memmap(
            str(feats_path), mode="w+", dtype=np.float16, shape=(n, hidden),
        )

    labels_arr = np.zeros(n, dtype=np.int64)
    # When resuming, fill the labels we already know from the dataset for
    # chunks [0, cur) — they came from raw_dataset.labels at indexing time.
    if cur > 0:
        labels_arr[:cur] = raw_dataset.labels[:cur]

    # Subset to the unwritten tail so the DataLoader resumes from `cur`.
    todo = Subset(raw_dataset, list(range(cur, n)))
    collate = make_collate_fn(model.feature_extractor)
    loader = DataLoader(
        todo, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=num_workers > 0, collate_fn=collate,
    )
    model.eval()
    # FP16 autocast on CUDA: ~1.5–2x faster body forward via tensor cores.
    # The cache is fp16 anyway, so no precision loss versus fp32 + cast.
    use_amp = (str(device).startswith("cuda") and torch.cuda.is_available())
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if use_amp else torch.autocast(device_type="cpu", enabled=False)
    )
    flush_every = 32  # batches → ~1 minute of work between cursor saves
    batches_since_flush = 0
    pbar = tqdm(
        total=n, initial=cur, leave=False,
        desc=f"  precompute {split_name}", unit="chunk",
    )
    with torch.no_grad(), amp_ctx:
        for input_values, labels in loader:
            input_values = input_values.to(device)
            pooled = model.body_forward(input_values)  # (B, hidden) fp16 under autocast
            j = cur + len(labels)
            feats_mm[cur:j] = pooled.detach().cpu().numpy().astype(np.float16)
            labels_arr[cur:j] = labels.numpy()
            cur = j
            pbar.update(len(labels))
            batches_since_flush += 1
            if batches_since_flush >= flush_every:
                feats_mm.flush()
                cursor_path.write_text(str(cur))
                batches_since_flush = 0
    pbar.close()
    feats_mm.flush()
    del feats_mm  # close the writable memmap before reopening read-only
    np.save(str(labels_path), labels_arr)
    cursor_path.unlink(missing_ok=True)  # signal "done"
    print(f"  wrote {feats_path} ({n} × {hidden} fp16 = "
          f"{n * hidden * 2 / 1024 ** 2:.1f} MB)")
    return feats_path, labels_path


def train_one_epoch_cached(model, loader, criterion, optimizer, device, max_grad_norm):
    """Head-only train step — no AST body forward."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    for feats, labels in tqdm(loader, desc="  train", leave=False):
        feats = feats.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model.head_forward(feats)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        if max_grad_norm > 0:
            nn.utils.clip_grad_norm_(model.head_parameters, max_grad_norm)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate_cached(model, loader, criterion, device, class_names):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_preds: list[int] = []
    all_labels: list[int] = []
    for feats, labels in tqdm(loader, desc="  eval", leave=False):
        feats = feats.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model.head_forward(feats)
        loss = criterion(logits, labels)
        total_loss += loss.item()
        n_batches += 1
        all_preds.extend(logits.argmax(dim=-1).cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
    p, l = np.array(all_preds), np.array(all_labels)
    if not len(p):
        return {"loss": 0.0, "accuracy": 0.0, "balanced_accuracy": 0.0,
                "macro_f1": 0.0, "per_class_f1": [0.0] * len(class_names)}
    per_class = f1_score(l, p, average=None, zero_division=0,
                         labels=list(range(len(class_names))))
    return {
        "loss": total_loss / max(n_batches, 1),
        "accuracy": float((p == l).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(l, p)),
        "macro_f1": float(f1_score(l, p, average="macro", zero_division=0,
                                   labels=list(range(len(class_names))))),
        "per_class_f1": per_class.tolist(),
    }


# ---------------------------------------------------------------------------
# Collate / train / eval — raw-audio path (used when --no-cache-features)
# ---------------------------------------------------------------------------


def make_collate_fn(feature_extractor):
    def _collate(batch):
        waves = [b[0] for b in batch]
        labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
        enc = feature_extractor(
            waves, sampling_rate=SOURCE_HZ, return_tensors="pt", padding=True,
        )
        return enc["input_values"], labels
    return _collate


def train_one_epoch(model, loader, criterion, optimizer, device, max_grad_norm):
    model.train()
    if model.freeze_body:
        # Keep the body in eval mode (BN/dropout, though AST has neither — defensive).
        model.ast.audio_spectrogram_transformer.eval()
    total_loss = 0.0
    n_batches = 0
    for input_values, labels in tqdm(loader, desc="  train", leave=False):
        input_values = input_values.to(device)
        labels = labels.to(device)
        logits = model(input_values)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        if max_grad_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device, class_names):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_preds: list[int] = []
    all_labels: list[int] = []
    for input_values, labels in tqdm(loader, desc="  eval", leave=False):
        input_values = input_values.to(device)
        labels = labels.to(device)
        logits = model(input_values)
        loss = criterion(logits, labels)
        total_loss += loss.item()
        n_batches += 1
        all_preds.extend(logits.argmax(dim=-1).cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
    p, l = np.array(all_preds), np.array(all_labels)
    if not len(p):
        return {"loss": 0.0, "accuracy": 0.0, "balanced_accuracy": 0.0,
                "macro_f1": 0.0, "per_class_f1": [0.0] * len(class_names)}
    per_class = f1_score(l, p, average=None, zero_division=0,
                         labels=list(range(len(class_names))))
    return {
        "loss": total_loss / max(n_batches, 1),
        "accuracy": float((p == l).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(l, p)),
        "macro_f1": float(f1_score(l, p, average="macro", zero_division=0,
                                   labels=list(range(len(class_names))))),
        "per_class_f1": per_class.tolist(),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", type=str, default="results/audio_classifier")
    ap.add_argument("--ast-model-id", type=str, default=AST_DEFAULT_MODEL_ID)
    ap.add_argument("--freeze-body", action=argparse.BooleanOptionalAction, default=True,
                    help="Freeze AST body and train the head only (default).")
    ap.add_argument("--chunk-seconds", type=float, default=1.0)
    ap.add_argument("--min-overlap-seconds", type=float, default=0.25,
                    help="Min event overlap with chunk before it gets a non-background label.")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-soundscapes-per-cell", type=int, default=None,
                    help="Cap per (ctx, split) cell — for fast iteration / smoke tests.")
    ap.add_argument("--max-background-chunks", type=int, default=None,
                    help="Cap on background-class chunks per split (uniform random "
                         "subsample). Cuts precompute / training time substantially. "
                         "Foreground + anomaly chunks are always kept. Background "
                         "weight in the class-balanced loss already down-weights it; "
                         "even ~60K is plenty for the head to learn the negative class.")
    ap.add_argument("--include-anomalies", action=argparse.BooleanOptionalAction, default=True,
                    help="Include the output_anomalies/ pool (provides the only anomaly-class samples).")
    ap.add_argument("--cache-features", action=argparse.BooleanOptionalAction, default=None,
                    help="Precompute AST pooler features once and reuse across epochs. "
                         "Auto-enabled when --freeze-body (the body output is "
                         "deterministic). Auto-disabled with --no-freeze-body.")
    ap.add_argument("--cache-dir", type=str, default=None,
                    help="Where to write feature caches. Default: <output-dir>/feats_cache.")
    ap.add_argument("--precompute-batch-size", type=int, default=32,
                    help="Batch size for the one-time AST body forward.")
    ap.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--wandb-project", type=str, default="audio-haystack-classifier")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"Audio chunk classifier — body={args.ast_model_id}")
    print("=" * 60)
    print(f"Device: {device} | chunk_seconds={args.chunk_seconds} | "
          f"freeze_body={args.freeze_body}")

    root_normal = AUDIO_OUTPUT_ROOT
    root_anomalies = AUDIO_OUTPUT_ROOT_ANOMALIES if args.include_anomalies else None

    print("\nIndexing train chunks...")
    train_ds = AudioChunkDataset(
        root_normal, root_anomalies, "train",
        chunk_seconds=args.chunk_seconds,
        min_overlap_seconds=args.min_overlap_seconds,
        max_soundscapes_per_cell=args.max_soundscapes_per_cell,
        max_background_chunks=args.max_background_chunks,
        background_subsample_seed=args.seed,
    )
    print(f"  Train chunks: {len(train_ds)}")
    # Val/test are NOT background-subsampled — eval should reflect the real
    # class distribution, not the artificially balanced training mix.
    print("Indexing val chunks...")
    val_ds = AudioChunkDataset(
        root_normal, root_anomalies, "val",
        chunk_seconds=args.chunk_seconds,
        min_overlap_seconds=args.min_overlap_seconds,
        max_soundscapes_per_cell=args.max_soundscapes_per_cell,
    )
    print(f"  Val chunks:   {len(val_ds)}")

    class_names = list(AUDIO_CLASS_NAMES)
    num_classes = len(class_names)

    # Class-balanced CE — background dominates by ~5–10×; anomaly classes are
    # the rarest and matter most for the prepass benchmark.
    label_counts = Counter(train_ds.labels.tolist())
    total = sum(label_counts.values()) or 1
    class_weights = torch.tensor(
        [total / (num_classes * max(1, label_counts.get(i, 0))) for i in range(num_classes)],
        dtype=torch.float32,
    ).to(device)
    print("Class counts (train):")
    for i, n in enumerate(class_names):
        print(f"  {n:18s} {label_counts.get(i, 0):6d}  (weight={class_weights[i]:.3f})")

    print("\nLoading AudioASTClassifier...")
    model = AudioASTClassifier(
        num_classes=num_classes,
        class_names=class_names,
        ast_model_id=args.ast_model_id,
        freeze_body=args.freeze_body,
        device=device,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    print(f"  Trainable params: {trainable:,} / {total_p:,}")

    # Resolve cache mode. Caching is only valid when the body is frozen
    # (otherwise body features change every epoch and the cache would be stale).
    use_cache = args.cache_features
    if use_cache is None:
        use_cache = bool(args.freeze_body)
    if use_cache and not args.freeze_body:
        print("  --cache-features ignored (body is trainable; cache would be stale)")
        use_cache = False

    if use_cache:
        cache_dir = Path(args.cache_dir) if args.cache_dir else (output_dir / "feats_cache")
        args_hash = _cache_args_hash(args, args.ast_model_id)
        print(f"\nPrecomputing AST features (one-time) — cache: {cache_dir} (tag {args_hash})")
        train_feats, train_lbls = precompute_features(
            model, train_ds, cache_dir, "train", args_hash,
            args.precompute_batch_size, args.num_workers, device,
        )
        val_feats, val_lbls = precompute_features(
            model, val_ds, cache_dir, "val", args_hash,
            args.precompute_batch_size, args.num_workers, device,
        )
        # Free the raw datasets — we won't need them again until test eval.
        del train_ds, val_ds
        train_cached = CachedFeatureDataset(train_feats, train_lbls)
        val_cached = CachedFeatureDataset(val_feats, val_lbls)
        train_loader = DataLoader(
            train_cached, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=True,
            persistent_workers=args.num_workers > 0,
        )
        val_loader = DataLoader(
            val_cached, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
            persistent_workers=args.num_workers > 0,
        )
    else:
        collate = make_collate_fn(model.feature_extractor)
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=True,
            persistent_workers=args.num_workers > 0, collate_fn=collate,
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
            persistent_workers=args.num_workers > 0, collate_fn=collate,
        )

    wandb_run = None
    if args.wandb:
        try:
            import wandb
            wandb_run = wandb.init(
                project=args.wandb_project,
                name=f"audio_classifier_{Path(args.ast_model_id).name}",
                config=vars(args),
            )
        except Exception as e:
            print(f"  W&B init failed: {e}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    params = (model.head_parameters if args.freeze_body
              else (p for p in model.parameters() if p.requires_grad))
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    train_step_fn = train_one_epoch_cached if use_cache else train_one_epoch
    eval_step_fn = evaluate_cached if use_cache else evaluate

    best_val_f1 = -1.0
    best_epoch = 0
    print("\nTraining...")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_step_fn(
            model, train_loader, criterion, optimizer, device,
            max_grad_norm=args.max_grad_norm,
        )
        val = eval_step_fn(model, val_loader, criterion, device, class_names)
        scheduler.step()
        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val['loss']:.4f} | "
            f"val_acc={val['accuracy']:.4f} | val_bal={val['balanced_accuracy']:.4f} | "
            f"val_f1={val['macro_f1']:.4f} | {time.time() - t0:.1f}s"
        )
        if wandb_run:
            import wandb
            log = {
                "epoch": epoch,
                "train/loss": train_loss,
                "val/loss": val["loss"],
                "val/accuracy": val["accuracy"],
                "val/balanced_accuracy": val["balanced_accuracy"],
                "val/macro_f1": val["macro_f1"],
                "lr": scheduler.get_last_lr()[0],
            }
            for name, f1 in zip(class_names, val["per_class_f1"]):
                log[f"val/f1_{name}"] = f1
            wandb.log(log)
        if val["macro_f1"] > best_val_f1:
            best_val_f1 = val["macro_f1"]
            best_epoch = epoch
            model.save(output_dir / "best_classifier.pt")

    print(f"\nBest val macro F1: {best_val_f1:.4f} at epoch {best_epoch}")

    # ------------------------------------------------------------------
    # Test eval — reload best checkpoint
    # ------------------------------------------------------------------
    print("\nIndexing test chunks...")
    test_ds = AudioChunkDataset(
        root_normal, root_anomalies, "test",
        chunk_seconds=args.chunk_seconds,
        min_overlap_seconds=args.min_overlap_seconds,
        max_soundscapes_per_cell=args.max_soundscapes_per_cell,
    )
    print(f"  Test chunks: {len(test_ds)}")
    print("Evaluating best checkpoint on test set...")
    best = AudioASTClassifier.load(output_dir / "best_classifier.pt", device=device)
    if use_cache:
        test_feats, test_lbls = precompute_features(
            best, test_ds, cache_dir, "test", args_hash,
            args.precompute_batch_size, args.num_workers, device,
        )
        test_cached = CachedFeatureDataset(test_feats, test_lbls)
        test_loader = DataLoader(
            test_cached, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
            persistent_workers=args.num_workers > 0,
        )
        test = evaluate_cached(best, test_loader, criterion, device, class_names)
    else:
        test_collate = make_collate_fn(best.feature_extractor)
        test_loader = DataLoader(
            test_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
            persistent_workers=args.num_workers > 0, collate_fn=test_collate,
        )
        test = evaluate(best, test_loader, criterion, device, class_names)
    print(f"\nTest Results:")
    print(f"  Accuracy:          {test['accuracy']:.4f}")
    print(f"  Balanced Accuracy: {test['balanced_accuracy']:.4f}")
    print(f"  Macro F1:          {test['macro_f1']:.4f}")
    print(f"\n  Per-class F1:")
    for name, f1 in zip(class_names, test["per_class_f1"]):
        print(f"    {name:18s}: {f1:.4f}")

    results = {
        "args": vars(args),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "test_metrics": test,
        "class_names": class_names,
        "train_class_counts": {class_names[i]: label_counts.get(i, 0)
                               for i in range(num_classes)},
    }
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    if wandb_run:
        import wandb
        wandb.run.summary["best_epoch"] = best_epoch
        wandb.run.summary["best_val_macro_f1"] = best_val_f1
        wandb.run.summary["test/accuracy"] = test["accuracy"]
        wandb.run.summary["test/balanced_accuracy"] = test["balanced_accuracy"]
        wandb.run.summary["test/macro_f1"] = test["macro_f1"]
        for name, f1 in zip(class_names, test["per_class_f1"]):
            wandb.run.summary[f"test/f1_{name}"] = f1
        wandb.finish()

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()
