#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Fine-tune the UK-DALE appliance classifier on the QA training split.

Why a separate finetune script rather than a flag on ``train_uk_dale_classifier.py``:
the natural-mains training data (raw house mains) and the QA-haystack data
(additive ``reconstruct_sample_signal`` output) live in completely different
loaders and label sources. Raw-mains training learns the right *signature
shapes* but at training-distribution amplitudes; QA insertion is additive so
needle peaks at evaluation time are smaller and shifted relative to training.
The deep-dive on the 900 s benchmark (results/.../900s) showed this gap
collapsing impulse-class recall (toaster 0.99 → 0.016, hair_dryer 0.74 →
0.13) and over-firing the always-on classes that learned per-house baseline
priors.

This script loads a checkpoint from the natural-mains run, then continues
training on QA train parquets. Each step samples a random row, reconstructs
its mains via ``reconstruct_sample_signal``, optionally crops to a fixed
window anchored on a needle, and supervises the per-sample multi-label
classifier with the union of ``needles_json`` + ``other_bouts_json`` GT bouts.

Usage:
    .venv/bin/python3 scripts/finetune_uk_dale_classifier.py \\
        --init-from results/uk_dale_classifier_v2/best_classifier.pt \\
        --epochs 8 --steps-per-epoch 1500 --batch-size 32 \\
        --window-samples 768 --lr 5e-5 \\
        --output-dir results/uk_dale_classifier_v2_ft

The output checkpoint is at <output-dir>/best_classifier.pt and is a drop-in
replacement for the original ckpt — pass it via
``--classifier-checkpoint <output>`` to ``benchmark_gpt_uk_dale_prepass.py``.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, IterableDataset
from tqdm.auto import tqdm

from src.datasets.uk_dale_haystack.plot_generator import reconstruct_sample_signal
from src.models.ts_llm.uk_dale_classifier import (
    UK_DALE_CLASS_NAMES,
    UKDaleClassifier,
    featurize_power,
)


QA_TASKS_ROOT = Path("data/uk_dale/uk_dale_haystack/tasks")
BOUT_INDEX_PATH = Path("data/uk_dale/uk_dale_haystack/bout_index.parquet")
NUM_CLASSES = len(UK_DALE_CLASS_NAMES)
APP_TO_IDX = {a: i for i, a in enumerate(UK_DALE_CLASS_NAMES)}


# ---------------------------------------------------------------------------
# Comprehensive GT bout source (replaces other_bouts_json)
# ---------------------------------------------------------------------------
# ``other_bouts_json`` in QA parquets has a labeling bug: it EXCLUDES the
# question's target appliance even when that appliance is naturally present
# in the background (see background_sampler.py:_other_bouts_in_window with
# ``include_target=False``). Training on those labels teaches the model to
# suppress whatever class happens to be the question target → catastrophic
# F1 collapse on always-on classes (fridge_freezer 0.28 → 0.07 in the v1
# finetune). We fix this by ignoring other_bouts_json and querying the
# corpus-level ``bout_index.parquet`` directly for ALL natural bouts in the
# window, regardless of target.


class _BoutLookup:
    """Per-house cache of (start_ns, end_ns, app_idx) sorted by start_ns,
    queryable in O(log N) via ``np.searchsorted``."""

    def __init__(self, bout_index_path: Path = BOUT_INDEX_PATH):
        df = pd.read_parquet(bout_index_path)
        self._by_house: dict[int, dict[str, np.ndarray]] = {}
        for h, sub in df.groupby("house_id"):
            sub = sub.sort_values("start_ns")
            apps = sub["appliance"].to_numpy()
            app_idx = np.array([APP_TO_IDX.get(str(a), -1) for a in apps], dtype=np.int64)
            keep = app_idx >= 0
            self._by_house[int(h)] = {
                "starts": sub["start_ns"].to_numpy()[keep],
                "ends": sub["end_ns"].to_numpy()[keep],
                "app_idx": app_idx[keep],
            }

    def bouts_in_window(
        self, house: int, start_ns: int, end_ns: int,
    ) -> list[tuple[int, int, int]]:
        """Return [(app_idx, b_start_ns, b_end_ns), ...] for natural bouts
        of any V1 class overlapping [start_ns, end_ns) in ``house``."""
        sub = self._by_house.get(int(house))
        if sub is None:
            return []
        starts, ends, app = sub["starts"], sub["ends"], sub["app_idx"]
        # Overlap: starts < end AND ends > start
        # Use searchsorted on starts for an upper bound, then mask by ends.
        hi = int(np.searchsorted(starts, end_ns, side="left"))
        if hi == 0:
            return []
        mask = ends[:hi] > start_ns
        idxs = np.flatnonzero(mask)
        return [(int(app[i]), int(starts[i]), int(ends[i])) for i in idxs]


# Module-level cache: built once per process on first use.
_BOUT_LOOKUP: _BoutLookup | None = None


def _get_bout_lookup() -> _BoutLookup:
    global _BOUT_LOOKUP
    if _BOUT_LOOKUP is None:
        _BOUT_LOOKUP = _BoutLookup()
    return _BOUT_LOOKUP


# ---------------------------------------------------------------------------
# Parquet enumeration
# ---------------------------------------------------------------------------


def enumerate_parquets(
    split_name: str,
    contexts: list[str] | None = None,
    tasks: list[str] | None = None,
) -> list[Path]:
    """Return all parquet files matching split / context / task filters."""
    out: list[Path] = []
    if not QA_TASKS_ROOT.exists():
        return out
    for ctx_dir in sorted(QA_TASKS_ROOT.iterdir()):
        if not ctx_dir.is_dir() or not ctx_dir.name.endswith("s"):
            continue
        if contexts is not None and ctx_dir.name not in contexts:
            continue
        for task_dir in sorted(ctx_dir.iterdir()):
            if not task_dir.is_dir():
                continue
            if tasks is not None and task_dir.name not in tasks:
                continue
            split_dir = task_dir / split_name
            if not split_dir.exists() and split_name == "val":
                split_dir = task_dir / "validation"
            p = split_dir / "data.parquet"
            if p.exists():
                out.append(p)
    return out


# ---------------------------------------------------------------------------
# Per-row label extraction
# ---------------------------------------------------------------------------


def _row_bouts(row: dict) -> list[tuple[int, int, int]]:
    """Return list of (app_idx, start_sample, end_sample) for a row, in
    window-local sample coordinates.

    Sources:
      * ``needles_json`` for inserted bouts (always present).
      * ``bout_index.parquet`` for ALL natural bouts in the background
        window — replaces ``other_bouts_json`` which is target-filtered
        and incomplete (see _BoutLookup docstring).
    """
    out: list[tuple[int, int, int]] = []
    dt_s = float(row.get("dt_s", 6.0) or 6.0)
    dt_ns = int(round(dt_s * 1e9))

    # Inserted needles (window-local sample coords already)
    nj = row.get("needles_json")
    if nj:
        for n in json.loads(nj):
            idx = APP_TO_IDX.get(str(n.get("appliance", "")))
            if idx is None:
                continue
            s = int(n["insert_position_samples"])
            e = s + int(n["insert_duration_samples"])
            out.append((idx, s, e))

    # Natural background bouts via bout_index (gives us the target class too).
    house = int(row.get("background_house_id", -1))
    bg_start = int(row.get("background_start_ns", 0))
    bg_end = int(row.get("background_end_ns", 0))
    if house >= 0 and bg_end > bg_start:
        for app_idx, b_start_ns, b_end_ns in _get_bout_lookup().bouts_in_window(
            house, bg_start, bg_end,
        ):
            # Convert ns to window-local sample index, clipped to window bounds.
            s = max(0, (b_start_ns - bg_start) // dt_ns)
            e = (min(b_end_ns, bg_end) - bg_start) // dt_ns
            if e > s:
                out.append((int(app_idx), int(s), int(e)))
    return out


def _per_sample_labels(
    bouts: list[tuple[int, int, int]],
    crop_start: int,
    crop_end: int,
) -> np.ndarray:
    """Build (NUM_CLASSES, L) per-sample multi-label vector for a crop.

    ``bouts`` are window-local sample indices; we shift to crop-local.
    """
    L = crop_end - crop_start
    labels = np.zeros((NUM_CLASSES, L), dtype=np.float32)
    for app_idx, b_start, b_end in bouts:
        lo = max(crop_start, b_start) - crop_start
        hi = min(crop_end, b_end) - crop_start
        if hi > lo:
            labels[app_idx, lo:hi] = 1.0
    return labels


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


class _ParquetIndex:
    """Lazy index over (parquet_path, row_idx) drawable for sampling.

    We keep parquet metadata only (row counts) and load rows lazily via
    ``pd.read_parquet`` with the materialised row index. This avoids loading
    50k QA train rows into memory upfront.
    """

    def __init__(self, parquets: list[Path]):
        self.parquets = list(parquets)
        self.row_counts: list[int] = []
        for p in self.parquets:
            n = pd.read_parquet(p, columns=["question"]).shape[0]
            self.row_counts.append(int(n))
        self.cum = np.cumsum(self.row_counts).tolist()
        self.total = int(self.cum[-1]) if self.cum else 0
        self._df_cache: dict[Path, pd.DataFrame] = {}

    def get_df(self, p: Path) -> pd.DataFrame:
        df = self._df_cache.get(p)
        if df is None:
            df = pd.read_parquet(p)
            if "is_valid" in df.columns:
                df = df[df["is_valid"].astype(bool)].reset_index(drop=True)
            self._df_cache[p] = df
        return df

    def random_row(self, rng: random.Random) -> dict:
        p = rng.choice(self.parquets)
        df = self.get_df(p)
        if len(df) == 0:
            return self.random_row(rng)
        return df.iloc[rng.randrange(len(df))].to_dict()

    def iter_rows(self) -> Iterable[dict]:
        for p in self.parquets:
            df = self.get_df(p)
            for i in range(len(df)):
                yield df.iloc[i].to_dict()


class UKDaleQADataset(IterableDataset):
    """Random crops sampled from QA train rows.

    Each item yields ``(power, labels)``:
        power:  (L,) float32 raw watts (caller featurizes)
        labels: (NUM_CLASSES, L) float32 per-sample multi-label

    With probability ``anchor_prob`` we anchor the crop on a randomly chosen
    bout from the row (centred-ish, with random offset within the crop) so
    that even long-context rows reliably contribute positives.
    """

    def __init__(
        self,
        index: _ParquetIndex,
        window_samples: int,
        steps_per_epoch: int,
        seed: int = 0,
        anchor_prob: float = 0.7,
    ):
        super().__init__()
        self.index = index
        self.window_samples = int(window_samples)
        self.steps_per_epoch = int(steps_per_epoch)
        self.seed = int(seed)
        self.anchor_prob = float(anchor_prob)

    def _crop_from_row(
        self,
        row: dict,
        rng: random.Random,
    ) -> tuple[np.ndarray, np.ndarray]:
        bouts = _row_bouts(row)
        # Reconstruct full-window mains. For the shortest contexts this is
        # cheap enough to do every step (~1 ms).
        mains = reconstruct_sample_signal(row)
        L = int(mains.shape[0])

        # If the row is shorter than window_samples, right-pad zeros.
        if L <= self.window_samples:
            crop_start = 0
            crop_end = L
            power = np.zeros(self.window_samples, dtype=np.float32)
            power[:L] = mains
            labels = _per_sample_labels(bouts, 0, L)
            if labels.shape[1] < self.window_samples:
                pad = self.window_samples - labels.shape[1]
                labels = np.concatenate(
                    [labels, np.zeros((NUM_CLASSES, pad), dtype=np.float32)],
                    axis=1,
                )
            return power, labels

        # Anchored crop: place a randomly chosen bout somewhere inside the
        # crop. Margin = ⅙ window so the bout doesn't always start at the edge.
        if bouts and rng.random() < self.anchor_prob:
            app_idx, b_start, b_end = rng.choice(bouts)
            offset = rng.randint(self.window_samples // 6,
                                 5 * self.window_samples // 6)
            crop_start = max(0, min(L - self.window_samples, b_start - offset))
        else:
            crop_start = rng.randint(0, L - self.window_samples)
        crop_end = crop_start + self.window_samples
        power = np.asarray(mains[crop_start:crop_end], dtype=np.float32)
        labels = _per_sample_labels(bouts, crop_start, crop_end)
        return power, labels

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        worker_id = worker.id if worker is not None else 0
        n_workers = worker.num_workers if worker is not None else 1
        per_worker = max(1, self.steps_per_epoch // n_workers)
        rng = random.Random(self.seed * 1_000_003 + worker_id)
        for _ in range(per_worker):
            for _ in range(8):  # bounded retry on bad rows
                try:
                    row = self.index.random_row(rng)
                    yield self._crop_from_row(row, rng)
                    break
                except Exception:
                    continue


class UKDaleQAValDataset(IterableDataset):
    """Deterministic full-window iteration over QA val parquets.

    Yields one (power, labels) per row, padded/truncated to ``window_samples``
    so that batching works without breaking the per-sample F1 calculation.
    Capped at ``max_rows`` to keep eval cost bounded.
    """

    def __init__(self, index: _ParquetIndex, window_samples: int, max_rows: int = 1000):
        super().__init__()
        self.index = index
        self.window_samples = int(window_samples)
        self.max_rows = int(max_rows)

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        worker_id = worker.id if worker is not None else 0
        n_workers = worker.num_workers if worker is not None else 1
        # Subsample evenly so workers don't double-process rows.
        n_yielded = 0
        for i, row in enumerate(self.index.iter_rows()):
            if i % n_workers != worker_id:
                continue
            if n_yielded >= self.max_rows // n_workers:
                break
            try:
                bouts = _row_bouts(row)
                mains = reconstruct_sample_signal(row)
                L = int(mains.shape[0])
                if L >= self.window_samples:
                    # Use the *centre* of the row so any large bouts are visible.
                    start = (L - self.window_samples) // 2
                    power = np.asarray(
                        mains[start:start + self.window_samples], dtype=np.float32,
                    )
                    labels = _per_sample_labels(
                        bouts, start, start + self.window_samples,
                    )
                else:
                    power = np.zeros(self.window_samples, dtype=np.float32)
                    power[:L] = mains
                    labels = _per_sample_labels(bouts, 0, L)
                    if labels.shape[1] < self.window_samples:
                        pad = self.window_samples - labels.shape[1]
                        labels = np.concatenate(
                            [labels, np.zeros((NUM_CLASSES, pad), dtype=np.float32)],
                            axis=1,
                        )
                yield power, labels
                n_yielded += 1
            except Exception:
                continue


def collate_fn(batch):
    powers = np.stack([b[0] for b in batch], axis=0)
    labels = np.stack([b[1] for b in batch], axis=0)
    feats = featurize_power(powers)  # (B, 2, L)
    x = torch.from_numpy(feats).float()
    y = torch.from_numpy(labels).float()
    return x, y


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------


def estimate_pos_weight(
    index: _ParquetIndex,
    n_samples: int = 200,
    cap: float = 50.0,
    seed: int = 0,
) -> torch.Tensor:
    """Quick pos_weight estimate from QA train rows.

    Different from the natural-mains run: QA rows are dominated by needle
    + background, so per-class positive fractions look very different. We
    pull n_samples random rows, count per-class active samples, and turn it
    into a pos_weight.
    """
    rng = random.Random(seed)
    pos = np.zeros(NUM_CLASSES, dtype=np.int64)
    total = 0
    for _ in range(n_samples):
        row = index.random_row(rng)
        bouts = _row_bouts(row)
        try:
            L = int(reconstruct_sample_signal(row).shape[0])
        except Exception:
            continue
        total += L
        for app_idx, b_start, b_end in bouts:
            pos[app_idx] += max(0, min(L, b_end) - max(0, b_start))
    pos_frac = np.clip(pos / max(1, total), 1e-5, 0.99)
    pw = (1.0 - pos_frac) / pos_frac
    return torch.tensor(np.clip(pw, 1.0, cap), dtype=torch.float32)


def train_one_epoch(model, loader, criterion, optimizer, device, max_grad_norm=1.0):
    model.train()
    total_loss = 0.0
    n_batches = 0
    for x, y in tqdm(loader, desc="  train", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        optimizer.zero_grad()
        loss.backward()
        if max_grad_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device, threshold: float = 0.5):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    tp = np.zeros(NUM_CLASSES, dtype=np.int64)
    fp = np.zeros(NUM_CLASSES, dtype=np.int64)
    fn = np.zeros(NUM_CLASSES, dtype=np.int64)
    n_pos = np.zeros(NUM_CLASSES, dtype=np.int64)
    for x, y in tqdm(loader, desc="  eval", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item()
        n_batches += 1
        preds = (torch.sigmoid(logits) > threshold).cpu().numpy()
        gt = y.cpu().numpy().astype(bool)
        for c in range(NUM_CLASSES):
            p = preds[:, c, :]
            g = gt[:, c, :]
            tp[c] += int((p & g).sum())
            fp[c] += int((p & ~g).sum())
            fn[c] += int((~p & g).sum())
            n_pos[c] += int(g.sum())
    f1 = np.zeros(NUM_CLASSES, dtype=np.float64)
    prec = np.zeros(NUM_CLASSES, dtype=np.float64)
    rec = np.zeros(NUM_CLASSES, dtype=np.float64)
    for c in range(NUM_CLASSES):
        prec[c] = tp[c] / max(1, tp[c] + fp[c])
        rec[c] = tp[c] / max(1, tp[c] + fn[c])
        f1[c] = 2 * prec[c] * rec[c] / max(1e-9, prec[c] + rec[c])
    present = n_pos > 0
    macro_f1 = float(f1[present].mean()) if present.any() else 0.0
    return {
        "loss": total_loss / max(n_batches, 1),
        "macro_f1": macro_f1,
        "per_class_f1": {UK_DALE_CLASS_NAMES[c]: float(f1[c]) for c in range(NUM_CLASSES)},
        "per_class_precision": {UK_DALE_CLASS_NAMES[c]: float(prec[c]) for c in range(NUM_CLASSES)},
        "per_class_recall": {UK_DALE_CLASS_NAMES[c]: float(rec[c]) for c in range(NUM_CLASSES)},
        "per_class_support": {UK_DALE_CLASS_NAMES[c]: int(n_pos[c]) for c in range(NUM_CLASSES)},
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", type=str,
                    default="results/uk_dale_classifier_v2/best_classifier.pt",
                    help="Pre-trained checkpoint to fine-tune from")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--steps-per-epoch", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--window-samples", type=int, default=768)
    ap.add_argument("--lr", type=float, default=5e-5,
                    help="Smaller default than train_uk_dale_classifier.py "
                         "(we're nudging weights, not learning from scratch)")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", type=str, default="results/uk_dale_classifier_v2_ft")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--pos-weight-cap", type=float, default=50.0)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--anchor-prob", type=float, default=0.7,
                    help="Probability of anchoring each crop on a needle/bout")
    ap.add_argument("--contexts", type=str, nargs="+", default=None,
                    help="Limit to specific context dirs (e.g. 900s 3600s). "
                         "Default: all available.")
    ap.add_argument("--tasks", type=str, nargs="+", default=None,
                    help="Limit to specific task names. Default: all.")
    ap.add_argument("--val-rows", type=int, default=600)
    ap.add_argument("--wandb", action="store_true", default=False)
    ap.add_argument("--wandb-project", type=str, default="ts-haystack-uk-dale")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"UK-DALE classifier QA fine-tune  init={args.init_from}")
    print(f"Device: {device}")
    print("=" * 60)

    # ---- enumerate parquets ----
    train_parquets = enumerate_parquets("train", args.contexts, args.tasks)
    val_parquets = enumerate_parquets("val", args.contexts, args.tasks)
    print(f"QA train parquets: {len(train_parquets)}, val parquets: {len(val_parquets)}")
    if not train_parquets:
        raise SystemExit("No QA train parquets found")

    print("Indexing parquet row counts ...")
    train_idx = _ParquetIndex(train_parquets)
    val_idx = _ParquetIndex(val_parquets) if val_parquets else None
    print(f"  train rows: {train_idx.total}")
    if val_idx:
        print(f"  val rows: {val_idx.total} (capped to {args.val_rows} per epoch)")

    # ---- pos_weight from QA distribution ----
    print("Estimating pos_weight from QA train ...")
    pos_weight = estimate_pos_weight(
        train_idx, n_samples=200, cap=args.pos_weight_cap, seed=args.seed,
    )
    print("Per-class pos_weight:", {
        UK_DALE_CLASS_NAMES[i]: round(float(pos_weight[i]), 2)
        for i in range(NUM_CLASSES)
    })

    # ---- datasets ----
    train_ds = UKDaleQADataset(
        train_idx, window_samples=args.window_samples,
        steps_per_epoch=args.steps_per_epoch * args.batch_size,
        seed=args.seed, anchor_prob=args.anchor_prob,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        num_workers=args.num_workers, pin_memory=True,
        collate_fn=collate_fn,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = None
    if val_idx is not None:
        val_ds = UKDaleQAValDataset(
            val_idx, window_samples=args.window_samples, max_rows=args.val_rows,
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size,
            num_workers=min(2, args.num_workers), pin_memory=True,
            collate_fn=collate_fn,
        )

    # ---- model: load v2 ----
    print(f"\nLoading checkpoint from {args.init_from} ...")
    model = UKDaleClassifier.load(args.init_from, device=device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}")

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight.view(NUM_CLASSES, 1).to(device),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    wandb_run = None
    if args.wandb:
        try:
            import wandb
            wandb_run = wandb.init(
                project=args.wandb_project,
                name=f"uk_dale_ft_w{args.window_samples}",
                config=vars(args),
            )
        except Exception as e:
            print(f"  W&B init failed: {e}")

    # ---- baseline eval (zero-shot finetune == v2 ckpt) ----
    if val_loader is not None:
        print("\nBaseline (pre-finetune) val metrics on QA val:")
        base = evaluate(model, val_loader, criterion, device, threshold=args.threshold)
        print(f"  macro_f1={base['macro_f1']:.4f}  loss={base['loss']:.4f}")
        f1_str = "  ".join(
            f"{a[:6]}={base['per_class_f1'][a]:.2f}"
            for a in UK_DALE_CLASS_NAMES
        )
        print(f"      per-class F1: {f1_str}")
        if wandb_run:
            import wandb
            log = {"epoch": 0, "val/macro_f1": base["macro_f1"],
                   "val/loss": base["loss"]}
            for a in UK_DALE_CLASS_NAMES:
                log[f"val/f1_{a}"] = base["per_class_f1"][a]
            wandb.log(log)

    best_val_f1 = -1.0
    best_epoch = 0
    print("\nFine-tuning ...")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            max_grad_norm=args.max_grad_norm,
        )
        if val_loader is not None:
            val = evaluate(model, val_loader, criterion, device, threshold=args.threshold)
        else:
            val = {"loss": float("nan"), "macro_f1": 0.0, "per_class_f1": {}}
        scheduler.step()
        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val['loss']:.4f} | "
            f"val_f1={val['macro_f1']:.4f} | {time.time() - t0:.1f}s"
        )
        if val.get("per_class_f1"):
            f1_str = "  ".join(
                f"{a[:6]}={val['per_class_f1'][a]:.2f}"
                for a in UK_DALE_CLASS_NAMES
            )
            print(f"      per-class F1: {f1_str}")
        if wandb_run:
            import wandb
            log = {
                "epoch": epoch,
                "train/loss": train_loss,
                "val/loss": val["loss"],
                "val/macro_f1": val["macro_f1"],
                "lr": scheduler.get_last_lr()[0],
            }
            for a in UK_DALE_CLASS_NAMES:
                log[f"val/f1_{a}"] = val["per_class_f1"].get(a, 0.0)
            wandb.log(log)
        if val_loader is None or val["macro_f1"] > best_val_f1:
            best_val_f1 = val["macro_f1"]
            best_epoch = epoch
            model.save(output_dir / "best_classifier.pt")

    print(f"\nBest val macro F1: {best_val_f1:.4f} at epoch {best_epoch}")

    results = {
        "args": vars(args),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "class_names": UK_DALE_CLASS_NAMES,
    }
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_dir}")

    if wandb_run:
        import wandb
        wandb.run.summary["best_epoch"] = best_epoch
        wandb.run.summary["best_val_macro_f1"] = best_val_f1
        wandb.finish()


if __name__ == "__main__":
    main()
