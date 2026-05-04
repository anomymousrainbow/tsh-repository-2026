#!/usr/bin/env python3
"""
Phase 1 of UK_DALE_HAYSTACK_PLAN.md.

For every (building, meter) referenced by data/uk_dale/uk_dale_haystack/manifest.json
(houses 1, 2, 5; site meter + every per-appliance submeter that maps to a v1 vocab
appliance), persist two parallel sidecar .npy files:

  data/uk_dale/uk_dale_haystack/signals/h{B}/m{M}.npy    - float32 (N,) watts
  data/uk_dale/uk_dale_haystack/signals/h{B}/m{M}.t.npy  - int64   (N,) ns timestamps

Timestamps are kept as a separate file rather than reconstructed from a regular
grid because UK-DALE sampling is irregular (median 6 s, p95 12 s).

Emits signals/conversion_manifest.json with per-(B, M) bookkeeping including a
gap list (gaps > 4 * source_dt seconds) so the background sampler can avoid
spanning them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin  # noqa: F401  registers blosc/zstd codecs
import numpy as np

UK_DALE_DIR = Path("data/uk_dale")
H5_PATH = UK_DALE_DIR / "ukdale.h5"
HAYSTACK_DIR = UK_DALE_DIR / "uk_dale_haystack"
SIGNALS_DIR = HAYSTACK_DIR / "signals"
CONVERSION_MANIFEST = SIGNALS_DIR / "conversion_manifest.json"

DEFAULT_DT_S = 6.0  # nominal sampling period
GAP_THRESHOLD_FACTOR = 4  # gap = dt > 4 * DEFAULT_DT_S (i.e. > 24 s)


def sha256_of_array(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(arr.tobytes())
    return h.hexdigest()


def collect_meters(manifest: dict[str, Any]) -> list[tuple[int, int, str]]:
    """Yield (building, meter_id, kind) tuples to convert.

    kind in {'mains', 'submeter:<canon>'}.
    """
    out: list[tuple[int, int, str]] = []
    for h_str, meta in manifest["houses"].items():
        b = int(h_str)
        if meta.get("mains_meter") is not None:
            out.append((b, int(meta["mains_meter"]), "mains"))
        for canon, entries in meta["canonical_meters"].items():
            for e in entries:
                out.append((b, int(e["meter_id"]), f"submeter:{canon}"))
    return out


def convert_one(
    f: h5py.File, building: int, meter: int, *, overwrite: bool
) -> dict[str, Any]:
    """Read one (building, meter) HDF5 table to float32 + int64 ns sidecars."""
    out_dir = SIGNALS_DIR / f"h{building}"
    out_dir.mkdir(parents=True, exist_ok=True)
    sig_path = out_dir / f"m{meter}.npy"
    t_path = out_dir / f"m{meter}.t.npy"

    if not overwrite and sig_path.exists() and t_path.exists():
        # Reuse existing arrays to refresh stats
        sig = np.load(sig_path, mmap_mode="r")
        ts = np.load(t_path, mmap_mode="r")
    else:
        table = f[f"building{building}/elec/meter{meter}/table"]
        n = table.shape[0]
        # One read; ~80 MB worst case for the longest meter
        chunk = table[:]
        ts = chunk["index"].astype("int64")
        # values_block_0 has shape (N, 1) -- squeeze to (N,)
        sig = chunk["values_block_0"].squeeze(-1).astype("float32")
        np.save(sig_path, sig)
        np.save(t_path, ts)
        # Re-mmap for stats so subsequent ops don't hold full arrays
        sig = np.load(sig_path, mmap_mode="r")
        ts = np.load(t_path, mmap_mode="r")

    n = int(ts.shape[0])

    # Sampling period stats and gap inventory
    if n > 1:
        dt_ns = np.diff(ts.astype("int64", copy=False))
        dt_s = dt_ns.astype("float64") / 1e9
        med_dt = float(np.median(dt_s))
        gap_thr_s = GAP_THRESHOLD_FACTOR * DEFAULT_DT_S
        gap_idx = np.flatnonzero(dt_s > gap_thr_s)
        # Each gap entry: (start_ns_inclusive_of_gap, end_ns_exclusive, dt_s)
        gaps = [
            [int(ts[i]), int(ts[i + 1]), float(dt_s[i])]
            for i in gap_idx
        ]
    else:
        med_dt = float("nan")
        gaps = []

    # Hash a slice (first + last 1M samples) so we don't burn CPU on full hashes
    head = sig[: min(n, 1_000_000)]
    tail = sig[max(0, n - 1_000_000):]
    sample_sha = hashlib.sha256(np.ascontiguousarray(head).tobytes()
                                + np.ascontiguousarray(tail).tobytes()).hexdigest()

    return {
        "n_samples": n,
        "median_dt_s": med_dt,
        "min_w": float(sig.min()) if n else None,
        "max_w": float(sig.max()) if n else None,
        "mean_w": float(sig.mean()) if n else None,
        "n_gaps_gt_24s": len(gaps),
        "gaps": gaps,
        "sample_sha256": sample_sha,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--buildings", nargs="+", type=int, default=None,
                    help="Restrict to a subset of houses (e.g. --buildings 1).")
    ap.add_argument("--meters", nargs="+", type=int, default=None,
                    help="Restrict to a subset of meter ids.")
    ap.add_argument("--overwrite", action="store_true",
                    help="Re-extract HDF5 tables even if .npy sidecars exist.")
    ap.add_argument("--dry-run", action="store_true",
                    help="List planned (building, meter) pairs and exit.")
    args = ap.parse_args()

    manifest_path = HAYSTACK_DIR / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"{manifest_path} missing; run scripts/data/uk_dale/build_uk_dale_manifest.py first."
        )
    manifest = json.loads(manifest_path.read_text())

    targets = collect_meters(manifest)
    if args.buildings:
        targets = [t for t in targets if t[0] in args.buildings]
    if args.meters:
        targets = [t for t in targets if t[1] in args.meters]

    if args.dry_run:
        for b, m, kind in targets:
            print(f"  h{b} m{m:<3} ({kind})")
        print(f"\n{len(targets)} meters")
        return

    SIGNALS_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing manifest (incremental updates)
    if CONVERSION_MANIFEST.exists() and not args.overwrite:
        cm = json.loads(CONVERSION_MANIFEST.read_text())
    else:
        cm = {"per_meter": {}}

    with h5py.File(H5_PATH, "r") as f:
        for i, (b, m, kind) in enumerate(targets, 1):
            print(f"[{i:>3}/{len(targets)}] h{b} m{m:<3} {kind} ...", end=" ", flush=True)
            stats = convert_one(f, b, m, overwrite=args.overwrite)
            stats["kind"] = kind
            cm["per_meter"][f"h{b}_m{m}"] = stats
            print(
                f"n={stats['n_samples']:>10}  med_dt={stats['median_dt_s']:.2f}s  "
                f"gaps>24s={stats['n_gaps_gt_24s']}"
            )

    CONVERSION_MANIFEST.write_text(json.dumps(cm, indent=2))
    print(f"\n  -> {CONVERSION_MANIFEST}")


if __name__ == "__main__":
    main()
