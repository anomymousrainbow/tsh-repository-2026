#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-4.0
"""
Convert TS-Haystack parquet signal storage to memmap-friendly layout.

Motivation
----------
The original generator wrote ``x_axis/y_axis/z_axis`` inline inside each
``data.parquet`` as ``large_list<double>`` (float64). At 7200s context this is
~1.6 MB per row → every dataloader access triggers big parquet deserializes,
which is 10-50× slower than LTAF / Sleep-PSG, where parquet only holds
``(record_id, window_bounds)`` and signals are hydrated from a ``np.memmap``.

This script migrates to the same pattern:

    <ctx>/<task>/<split>/data.parquet   ← dropped x/y/z columns, tiny rows
    <ctx>/<task>/<split>/signals.npy    ← (N, 3, L) float32 memmap-friendly

The loader (:class:`LazyParquetDataset`) auto-detects the sidecar and
hydrates signals via ``np.load(mmap_mode='r')`` on access — zero-copy.

Usage
-----
    .venv/bin/python3 scripts/data/convert_ts_haystack_to_mmap.py \\
        data/capture24/ts_haystack/tasks_absolute_needle

Idempotent: files already converted (no signal columns in parquet +
``signals.npy`` present) are skipped.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq


SIGNAL_COLUMNS = ("x_axis", "y_axis", "z_axis")
SIDECAR_NAME = "signals.npy"


def _has_inline_signals(path: Path) -> bool:
    """True if the parquet still has inline x/y/z signal columns."""
    schema = pq.read_schema(path)
    names = {f.name for f in schema}
    return any(c in names for c in SIGNAL_COLUMNS)


def _stack_signals(df: pl.DataFrame) -> np.ndarray:
    """Stack x/y/z columns into an (N, 3, L) float32 ndarray."""
    x = np.asarray(df["x_axis"].to_list(), dtype=np.float32)
    y = np.asarray(df["y_axis"].to_list(), dtype=np.float32)
    z = np.asarray(df["z_axis"].to_list(), dtype=np.float32)
    return np.stack([x, y, z], axis=1)  # (N, 3, L)


def convert_file(path: Path) -> tuple[int, int]:
    """
    Convert one data.parquet in-place:
      1. Load full df.
      2. Stack x/y/z → (N, 3, L) float32.
      3. Save signals.npy next to it.
      4. Rewrite data.parquet without x/y/z columns.

    Returns (before_total_bytes, after_total_bytes).
    """
    sidecar = path.with_name(SIDECAR_NAME)
    before = path.stat().st_size + (sidecar.stat().st_size if sidecar.exists() else 0)

    df = pl.read_parquet(path)
    signals = _stack_signals(df)

    # Write sidecar atomically. Note the tmp filename ends in ``.npy`` so
    # ``np.save`` doesn't auto-append the suffix again.
    tmp_npy = sidecar.with_name("signals.tmp.npy")
    np.save(tmp_npy, signals, allow_pickle=False)
    tmp_npy.replace(sidecar)

    # Rewrite parquet without signal columns.
    df2 = df.drop(list(SIGNAL_COLUMNS))
    tmp_pq = path.with_suffix(".parquet.tmp")
    df2.write_parquet(tmp_pq)
    tmp_pq.replace(path)

    after = path.stat().st_size + sidecar.stat().st_size
    return before, after


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path,
                    help="Parquet tree to convert (walks recursively)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.root.exists():
        print(f"error: {args.root} does not exist", file=sys.stderr)
        return 2

    files = sorted(args.root.rglob("data.parquet"))
    if not files:
        print(f"no data.parquet files under {args.root}", file=sys.stderr)
        return 1

    total_before = 0
    total_after = 0
    n_skip = 0
    n_convert = 0
    t0 = time.time()

    for i, p in enumerate(files, 1):
        rel = p.relative_to(args.root)
        try:
            if not _has_inline_signals(p):
                sidecar = p.with_name(SIDECAR_NAME)
                if sidecar.exists():
                    n_skip += 1
                    sz = p.stat().st_size + sidecar.stat().st_size
                    total_before += sz
                    total_after += sz
                    continue
                # No inline signals AND no sidecar: broken state, skip.
                print(f"  [{i}/{len(files)}] SKIP (no signals): {rel}")
                n_skip += 1
                continue
        except Exception as e:
            print(f"  [{i}/{len(files)}] schema check failed on {rel}: {e}")
            continue

        if args.dry_run:
            sz = p.stat().st_size / 1e6
            print(f"  [{i}/{len(files)}] would convert  {rel}  ({sz:.1f} MB)")
            total_before += p.stat().st_size
            continue

        try:
            before, after = convert_file(p)
        except Exception as e:
            print(f"  [{i}/{len(files)}] CONVERT FAILED {rel}: {e}")
            continue
        total_before += before
        total_after += after
        n_convert += 1
        saved_pct = 100.0 * (before - after) / before if before else 0.0
        print(
            f"  [{i}/{len(files)}] {rel}  "
            f"{before/1e6:.1f}→{after/1e6:.1f} MB  (-{saved_pct:.1f}%)"
        )

    dt = time.time() - t0
    print()
    print(f"converted: {n_convert} files")
    print(f"skipped:   {n_skip} files")
    print(
        f"total:     {total_before/1e9:.2f} → {total_after/1e9:.2f} GB "
        f"(saved {(total_before - total_after)/1e9:.2f} GB)  in {dt:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
