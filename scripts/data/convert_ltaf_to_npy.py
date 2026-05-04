#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Convert LTAF WFDB records to .npy for memmap-based loading.

One-time conversion: loads each .dat via wfdb, writes float32 (N, 2) as
.npy alongside the record. Emits conversion_manifest.json capturing
shape and sha256 for reproducibility.

Usage:
    python scripts/data/convert_ltaf_to_npy.py
    python scripts/data/convert_ltaf_to_npy.py --records 00 01
    python scripts/data/convert_ltaf_to_npy.py --overwrite --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import wfdb
from tqdm import tqdm

RAW_DIR = Path("data/ltafdb/raw")
TRAINING_DIR = Path("data/ltafdb/training")
SOURCE_HZ = 128


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _discover_records(raw_dir: Path) -> list[str]:
    return sorted(p.stem for p in raw_dir.glob("*.hea"))


def convert_record(record_id: str, raw_dir: Path, training_dir: Path, overwrite: bool) -> dict | None:
    out_dir = training_dir / record_id
    npy_path = out_dir / f"{record_id}.npy"

    if npy_path.exists() and not overwrite:
        if npy_path.stat().st_size == 0:
            npy_path.unlink()
        else:
            signals = np.load(npy_path, mmap_mode="r")
            return {
                "n_samples": int(signals.shape[0]),
                "sha256": _sha256(npy_path),
                "source_hz": SOURCE_HZ,
            }

    base = raw_dir / record_id
    record = wfdb.rdrecord(str(base))
    signals = record.p_signal.astype(np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(str(npy_path), signals)

    return {
        "n_samples": int(signals.shape[0]),
        "sha256": _sha256(npy_path),
        "source_hz": int(getattr(record, "fs", SOURCE_HZ)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert LTAF WFDB records to .npy for memmap loading")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR)
    parser.add_argument("--records", nargs="*", default=None, help="Subset of record IDs (default: all)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    record_ids = args.records or _discover_records(args.raw_dir)
    if not record_ids:
        raise SystemExit(f"No records discovered under {args.raw_dir}")

    if args.dry_run:
        print(f"[DRY RUN] Would convert {len(record_ids)} records:")
        for rid in record_ids:
            print(f"  {args.raw_dir}/{rid}.dat -> {args.training_dir}/{rid}/{rid}.npy")
        return

    args.training_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = args.training_dir / "conversion_manifest.json"
    manifest: dict = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
        except json.JSONDecodeError:
            manifest = {}

    for rid in tqdm(record_ids, desc="Converting LTAF"):
        entry = convert_record(rid, args.raw_dir, args.training_dir, args.overwrite)
        if entry is not None:
            manifest[rid] = entry

    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"\nWrote manifest with {len(manifest)} records → {manifest_path}")


if __name__ == "__main__":
    main()
