#!/usr/bin/env python3
"""
Phase 2.2 of UK_DALE_HAYSTACK_PLAN.md.

For every (house, canonical_appliance) pair in the v1 vocab, runs the
contextual-ON extractor against every meter that maps to that canonical, then
emits one row per bout to data/uk_dale/uk_dale_haystack/bout_index.parquet.

Each bout is also assigned a split label by looking up its (house, ISO-week)
in split_manifest.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from src.datasets.uk_dale_haystack.core.activity_regimes import (
    ACTIVITY_TO_REGIME,
    BOUT_DEFAULTS,
    V1_VOCAB,
)
from src.datasets.uk_dale_haystack.core.bout_extractor import extract_bouts
from src.datasets.uk_dale_haystack.loader import (
    UKD_HAYSTACK_DIR,
    load_meter_signal_mmap,
    load_meter_timestamps_mmap,
)

NOMINAL_DT_S = 6.0


def _bout_iso_week(start_ns: int) -> str:
    iso = pd.Timestamp(int(start_ns), tz="UTC").isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def build_split_lookup(split_manifest: dict[str, Any]) -> dict[tuple[str, str], str]:
    out: dict[tuple[str, str], str] = {}
    for split_name in ("train", "validation", "test"):
        for h_str, week in split_manifest[split_name]:
            out[(str(h_str), week)] = split_name
    return out


def extract_for_meter(
    house: int,
    meter: int,
    appliance: str,
    instances: list[int],
    *,
    min_on_override_s: float | None,
    min_off_override_s: float | None,
) -> list[dict[str, Any]]:
    on_w, off_w, default_min_on, default_min_off = BOUT_DEFAULTS[appliance]
    min_on = min_on_override_s if min_on_override_s is not None else default_min_on
    min_off = min_off_override_s if min_off_override_s is not None else default_min_off

    sig = np.asarray(load_meter_signal_mmap(house, meter), dtype="float32")
    ts = np.asarray(load_meter_timestamps_mmap(house, meter), dtype="int64")

    bouts = extract_bouts(
        sig, ts,
        on_threshold_w=on_w,
        off_threshold_w=off_w,
        min_on_duration_s=min_on,
        min_off_duration_s=min_off,
        nominal_dt_s=NOMINAL_DT_S,
    )

    # Use the first instance for the row's `instance` column (when a meter
    # carries multiple instances, the index can't say which physical
    # appliance fired which bout -- it's the same brand at this socket
    # over time).
    inst = instances[0] if instances else 1

    rows: list[dict[str, Any]] = []
    for b in bouts:
        rows.append({
            "house_id": int(house),
            "meter_id": int(meter),
            "appliance": appliance,
            "regime": ACTIVITY_TO_REGIME[appliance],
            "instance": int(inst),
            "start_ns": int(b.start_ns),
            "end_ns": int(b.end_ns),
            "duration_s": float(b.duration_s),
            "peak_w": float(b.peak_w),
            "mean_w": float(b.mean_w),
            "total_kwh": float(b.total_kwh),
            "iso_week": _bout_iso_week(b.start_ns),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--out", default=str(UKD_HAYSTACK_DIR / "bout_index.parquet"))
    args = ap.parse_args()

    out_path = Path(args.out)
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"{out_path} exists; use --overwrite.")

    manifest = json.loads((UKD_HAYSTACK_DIR / "manifest.json").read_text())
    split_manifest = json.loads((UKD_HAYSTACK_DIR / "split_manifest.json").read_text())
    split_lookup = build_split_lookup(split_manifest)

    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for h_str, meta in manifest["houses"].items():
        for canon, entries in meta["canonical_meters"].items():
            if canon not in V1_VOCAB:
                continue
            for e in entries:
                meter = int(e["meter_id"])
                instances = e.get("instances") or [int(e.get("instance", 1))]
                meter_t0 = time.time()
                meter_rows = extract_for_meter(
                    int(h_str), meter, canon, instances,
                    min_on_override_s=e.get("min_on_duration_s"),
                    min_off_override_s=e.get("min_off_duration_s"),
                )
                rows.extend(meter_rows)
                print(
                    f"  h{h_str} m{meter:<3} {canon:<18} -> "
                    f"{len(meter_rows):>5} bouts ({time.time()-meter_t0:.1f}s)"
                )

    df = pl.DataFrame(rows).with_columns([
        pl.struct(["house_id", "iso_week"])
            .map_elements(
                lambda s: split_lookup.get((str(s["house_id"]), s["iso_week"]), "unassigned"),
                return_dtype=pl.Utf8,
            )
            .alias("split"),
    ])
    df = df.with_columns([
        pl.col("house_id").cast(pl.Int8),
        pl.col("meter_id").cast(pl.Int16),
        pl.col("instance").cast(pl.Int16),
        pl.col("duration_s").cast(pl.Float32),
        pl.col("peak_w").cast(pl.Float32),
        pl.col("mean_w").cast(pl.Float32),
        pl.col("total_kwh").cast(pl.Float32),
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path)
    print(f"\n  -> {out_path}  ({df.height:,} bouts in {time.time()-t0:.1f}s)")

    # Stats sidecar
    stats: dict[str, Any] = {
        "n_bouts_total": int(df.height),
        "by_split": {row[0]: int(row[1])
                     for row in df.group_by("split").len().iter_rows()},
        "by_appliance": [],
    }
    for row in (df.group_by("appliance")
                  .agg([pl.len().alias("count"),
                        pl.col("duration_s").median().alias("dur_med_s"),
                        pl.col("duration_s").quantile(0.10).alias("dur_p10_s"),
                        pl.col("duration_s").quantile(0.90).alias("dur_p90_s"),
                        pl.col("peak_w").mean().alias("peak_w_mean"),
                        pl.col("total_kwh").sum().alias("total_kwh")])
                  .sort("count", descending=True)
                  .iter_rows(named=True)):
        stats["by_appliance"].append({
            k: (float(v) if isinstance(v, (int, float)) and k != "count" else v)
            for k, v in row.items()
        })
    stats_path = out_path.with_name("bout_index_stats.json")
    stats_path.write_text(json.dumps(stats, indent=2))
    print(f"  -> {stats_path}")
    print()
    print("Per-appliance summary:")
    for r in stats["by_appliance"]:
        print(f"  {r['appliance']:<18}  n={r['count']:>6}  "
              f"dur p10/50/90={r['dur_p10_s']:>6.0f}/{r['dur_med_s']:>6.0f}/{r['dur_p90_s']:>6.0f}s  "
              f"peak={r['peak_w_mean']:>6.0f}W  total={r['total_kwh']:>7.1f} kWh")
    print()
    print("Per-split bout counts:")
    for k, v in stats["by_split"].items():
        print(f"  {k:<12}  {v:>7}")


if __name__ == "__main__":
    main()
