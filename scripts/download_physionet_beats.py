#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Download MIT-BIH-family beat-annotated databases from PhysioNet.

Supports any database whose `.hea`/`.dat`/`.atr` triple lives on
PhysioNet S3. Resamples to 128 Hz, takes the first two leads, saves
float16 .npy + a beat parquet under the AAMI beat taxonomy:

  N (normal)        ← N L R e j
  A (supravent.)    ← A a J S
  V (ventricular)   ← V E F   (F merged with V per AAMI EC57)
  Q (unknown)       ← Q ?     (kept as -1 in our pipeline)

Layout matches AFDB/LTAF: `data/<corpus>/training/<rid>/<rid>.npy`
plus `data/<corpus>/training/<rid>_beats.parquet`. So the existing
multi-corpus loaders pick them up by adding "<corpus>" to CORPUS_PATHS.

Usage:
    .venv/bin/python scripts/download_physionet_beats.py --dataset mitdb
    .venv/bin/python scripts/download_physionet_beats.py --dataset svdb
    .venv/bin/python scripts/download_physionet_beats.py --dataset nsrdb
    .venv/bin/python scripts/download_physionet_beats.py --dataset incartdb
    .venv/bin/python scripts/download_physionet_beats.py --dataset ltdb
"""

from __future__ import annotations

import argparse
import concurrent.futures
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import resample_poly
from tqdm.auto import tqdm

TARGET_HZ = 128

# Per-database config: PhysioNet S3 path version + native sample rate.
DATASETS = {
    "mitdb":     {"slug": "mitdb",     "version": "1.0.0", "source_hz": 360},
    "svdb":      {"slug": "svdb",      "version": "1.0.0", "source_hz": 128},
    "nsrdb":     {"slug": "nsrdb",     "version": "1.0.0", "source_hz": 128},
    "incartdb":  {"slug": "incartdb",  "version": "1.0.0", "source_hz": 257},
    "ltdb":      {"slug": "ltdb",      "version": "1.0.0", "source_hz": 128},
}

# AAMI EC57 mapping: source MIT-BIH beat symbol → our 3-class taxonomy.
SYMBOL_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "A", "a": "A", "J": "A", "S": "A",
    "V": "V", "E": "V", "F": "V",
}


def _http_get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(req, timeout=timeout).read()


def fetch_records(slug: str, version: str) -> list[str]:
    url = f"https://physionet.org/files/{slug}/{version}/RECORDS"
    return [ln.strip() for ln in _http_get(url).decode().split("\n") if ln.strip()]


def download_record(slug: str, version: str, raw_dir: Path, rid: str) -> bool:
    base = f"https://physionet.org/files/{slug}/{version}/{rid}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for ext in [".hea", ".dat", ".atr"]:
        out = raw_dir / f"{rid}{ext}"
        if out.exists() and out.stat().st_size > 0:
            continue
        try:
            data = _http_get(base + ext)
            out.write_bytes(data)
        except urllib.error.HTTPError as e:
            if e.code == 404 and ext == ".atr":
                # Some DBs use .ari etc. but for these five .atr is universal.
                print(f"  {rid}{ext}: 404 — skipping record")
                return False
            print(f"  {rid}{ext}: HTTP {e.code}")
            return False
        except Exception as e:
            print(f"  {rid}{ext}: {e}")
            return False
    # Validate non-empty signal.
    try:
        with open(raw_dir / f"{rid}.hea") as f:
            head = f.readline().split()
        if len(head) < 4 or int(head[3]) == 0:
            return False
    except Exception:
        return False
    return True


def convert_record(slug: str, source_hz: int, raw_dir: Path,
                   train_dir: Path, rid: str) -> tuple[bool, dict]:
    out_dir = train_dir / rid
    out_dir.mkdir(parents=True, exist_ok=True)
    npy_path = out_dir / f"{rid}.npy"
    beat_path = train_dir / f"{rid}_beats.parquet"
    if npy_path.exists() and beat_path.exists():
        # Re-derive label counts from existing parquet for the summary.
        try:
            df = pd.read_parquet(beat_path, columns=["symbol"])
            counts = df["symbol"].value_counts().to_dict()
            return True, counts
        except Exception:
            pass

    try:
        rec = wfdb.rdrecord(str(raw_dir / rid))
        ann = wfdb.rdann(str(raw_dir / rid), "atr")
    except Exception as e:
        print(f"  read fail {rid}: {e}")
        return False, {}

    sig = rec.p_signal.astype(np.float32)
    if sig.shape[1] < 2:
        return False, {}
    sig2 = sig[:, :2]  # First 2 leads (matches LTAF / AFDB / CPSC2021).
    if source_hz == TARGET_HZ:
        sig_rs = sig2
    else:
        sig_rs = resample_poly(sig2, up=TARGET_HZ, down=source_hz, axis=0).astype(np.float32)
    np.save(str(npy_path), sig_rs.astype(np.float16))

    # Beat parquet with AAMI N/A/V mapping (drop unknown).
    beat_samples_native = np.array(ann.sample, dtype=np.int64)
    beat_samples = (beat_samples_native * TARGET_HZ // source_hz).astype(np.int64)
    raw_symbols = list(ann.symbol)
    mapped: list[tuple[int, str]] = []
    for samp, sym in zip(beat_samples, raw_symbols):
        m = SYMBOL_MAP.get(sym)
        if m is None:
            continue
        mapped.append((int(samp), m))
    if not mapped:
        print(f"  {rid}: no beats after mapping (raw symbols: {set(raw_symbols)})")
        return False, {}
    df = pd.DataFrame({
        "record_id": [rid] * len(mapped),
        "sample": [m[0] for m in mapped],
        "time_ms": [m[0] * 1000 // TARGET_HZ for m in mapped],
        "symbol": [m[1] for m in mapped],
    })
    df.to_parquet(beat_path)
    counts = df["symbol"].value_counts().to_dict()
    return True, counts


def _process_one(slug: str, version: str, source_hz: int, raw_dir: Path,
                 train_dir: Path, rid: str) -> tuple[str, bool, dict]:
    """Download + convert one record. Returns (rid, ok, beat_counts)."""
    if not download_record(slug, version, raw_dir, rid):
        return rid, False, {}
    ok, counts = convert_record(slug, source_hz, raw_dir, train_dir, rid)
    return rid, ok, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--max-records", type=int, default=0,
                    help="0 = all records")
    ap.add_argument("--n-workers", type=int, default=8,
                    help="parallel record downloads")
    args = ap.parse_args()

    cfg = DATASETS[args.dataset]
    raw_dir = Path(f"data/{args.dataset}/raw")
    train_dir = Path(f"data/{args.dataset}/training")
    raw_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)

    records = fetch_records(cfg["slug"], cfg["version"])
    if args.max_records > 0:
        records = records[:args.max_records]
    print(f"{args.dataset}: {len(records)} records, source_hz={cfg['source_hz']}, "
          f"n_workers={args.n_workers}")

    totals = {"N": 0, "A": 0, "V": 0}
    n_done, n_fail = 0, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.n_workers) as ex:
        futures = [ex.submit(_process_one, cfg["slug"], cfg["version"],
                             cfg["source_hz"], raw_dir, train_dir, rid)
                   for rid in records]
        for fut in tqdm(concurrent.futures.as_completed(futures),
                        total=len(futures), desc=args.dataset):
            rid, ok, counts = fut.result()
            if not ok:
                n_fail += 1
                continue
            for k, v in counts.items():
                totals[k] = totals.get(k, 0) + v
            n_done += 1

    print(f"\nDone: {n_done} ok, {n_fail} failed")
    print(f"Total beats by class across {args.dataset}: {totals}")


if __name__ == "__main__":
    main()
