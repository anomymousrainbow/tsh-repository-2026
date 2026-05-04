#!/usr/bin/env python3
"""
Phase 2.0 of UK_DALE_HAYSTACK_PLAN.md.

Threshold-validation plots. For each canonical appliance in the v1 vocab, pick
N randomly sampled active 24 h windows from random houses where that appliance
is present, and plot:

  - top: submeter power trace (W) with shaded ON bands per the contextual-ON
    extractor (proposed defaults from activity_regimes.py)
  - overlay: thin reference bands per the naive `power > on_w` threshold so the
    reader can see what micro-fragmentation the absorption step removes
  - title: appliance, house, date, N(contextual) vs M(naive)

Output: data/uk_dale/inspect/bouts/{appliance}/h{H}_{date}.png

A human eyeballs all (appliances x N) plots before any threshold default is
considered final.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.datasets.uk_dale_haystack.core.activity_regimes import (
    BOUT_DEFAULTS,
    V1_VOCAB,
)
from src.datasets.uk_dale_haystack.core.bout_extractor import (
    extract_bouts,
    naive_runs,
)
from src.datasets.uk_dale_haystack.loader import (
    SIGNALS_DIR,
    UKD_HAYSTACK_DIR,
    load_meter_window,
    load_meter_timestamps_mmap,
)

OUT_DIR = Path("data/uk_dale/inspect/bouts")
WINDOW_DAYS = 1


def pick_active_window(building: int, meter: int, appliance: str,
                       rng: np.random.Generator,
                       max_attempts: int = 60) -> tuple[int, int] | None:
    """Sample a 24 h window that contains at least one *real* contextual bout
    of the appliance. Filters out quiet days (one stray spike doesn't count)
    so the human-review plots are actually informative.
    """
    ts_mm = load_meter_timestamps_mmap(building, meter)
    n = ts_mm.shape[0]
    if n < 1000:
        return None
    window_ns = WINDOW_DAYS * 24 * 3600 * 1_000_000_000
    t_first = int(ts_mm[0])
    t_last = int(ts_mm[-1])
    if t_last - t_first < 2 * window_ns:
        return None

    on_w, off_w, min_on, min_off = BOUT_DEFAULTS[appliance]
    for _ in range(max_attempts):
        start_ns = int(rng.integers(t_first, t_last - window_ns))
        end_ns = start_ns + window_ns
        ts, p = load_meter_window(building, meter, start_ns, end_ns)
        if p.size < 100 or float(p.max()) <= on_w:
            continue
        bouts = extract_bouts(p, ts, on_threshold_w=on_w, off_threshold_w=off_w,
                              min_on_duration_s=min_on, min_off_duration_s=min_off,
                              nominal_dt_s=6.0)
        if bouts:
            return start_ns, end_ns
    return None


def _bands_to_xspan(bouts_starts_ns: list[int], bouts_ends_ns: list[int],
                    t0_ns: int) -> list[tuple[float, float]]:
    """Return list of (x0_min, x1_min) intervals for axvspan, t-relative minutes."""
    return [
        (((s - t0_ns) / 1e9) / 60.0, ((e - t0_ns) / 1e9) / 60.0)
        for s, e in zip(bouts_starts_ns, bouts_ends_ns)
    ]


def plot_one(appliance: str, building: int, meter: int,
             start_ns: int, end_ns: int) -> Path:
    on_w, off_w, min_on, min_off = BOUT_DEFAULTS[appliance]
    ts, p = load_meter_window(building, meter, start_ns, end_ns)
    if ts.size < 10:
        raise RuntimeError(f"too few samples in window for h{building} m{meter}")

    # Convert timestamps to "minutes since window start" for x-axis
    t_min = ((ts - ts[0]) / 1e9) / 60.0

    # Run extractors
    naive = naive_runs(p, ts, on_threshold_w=on_w)
    bouts = extract_bouts(p, ts, on_threshold_w=on_w, off_threshold_w=off_w,
                          min_on_duration_s=min_on, min_off_duration_s=min_off,
                          nominal_dt_s=6.0)

    naive_spans = _bands_to_xspan(
        [s for s, _, _ in naive], [e for _, e, _ in naive], int(ts[0])
    )
    ctx_spans = _bands_to_xspan(
        [b.start_ns for b in bouts], [b.end_ns for b in bouts], int(ts[0])
    )

    fig, ax = plt.subplots(figsize=(15, 4.2))
    ax.plot(t_min, p, color="black", lw=0.5, label="submeter power (W)")

    # naive bands -- thin pink hairlines along the bottom
    ymin, ymax = ax.get_ylim()
    for x0, x1 in naive_spans:
        ax.axvspan(x0, x1, ymin=0.0, ymax=0.04, color="#ff8888", alpha=0.6,
                   linewidth=0)
    # contextual bands -- broader green wash
    for x0, x1 in ctx_spans:
        ax.axvspan(x0, x1, ymin=0.04, ymax=1.0, color="#4caf50", alpha=0.18,
                   linewidth=0)

    # Threshold guide
    ax.axhline(on_w, color="orange", lw=0.6, ls="--", label=f"on={on_w} W")
    ax.axhline(off_w, color="purple", lw=0.5, ls=":", label=f"off={off_w} W")

    date = pd.Timestamp(int(ts[0]), tz="UTC").tz_convert("Europe/London").date()
    ax.set_xlabel("minutes from window start")
    ax.set_ylabel("power (W)")
    ax.set_title(
        f"{appliance} -- house {building} (m{meter}) -- {date} -- "
        f"{len(bouts)} contextual bouts vs {len(naive)} naive runs   "
        f"(min_on={min_on:g}s, min_off={min_off:g}s)"
    )
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)
    ax.set_xlim(0, max(t_min) if len(t_min) else WINDOW_DAYS * 24 * 60)

    out_dir = OUT_DIR / appliance
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"h{building}_m{meter}_{date}.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--appliances", nargs="+", default=["all"],
                    help="Subset of v1 vocab, or 'all'.")
    ap.add_argument("--n-samples", type=int, default=5,
                    help="Number of recordings per appliance.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.appliances == ["all"]:
        appliances = list(V1_VOCAB)
    else:
        appliances = args.appliances

    manifest = json.loads((UKD_HAYSTACK_DIR / "manifest.json").read_text())
    rng = np.random.default_rng(args.seed)

    summary = {}
    for canon in appliances:
        # houses where this appliance has a meter
        candidates: list[tuple[int, int]] = []
        for h_str, meta in manifest["houses"].items():
            entries = meta["canonical_meters"].get(canon, [])
            for e in entries:
                candidates.append((int(h_str), int(e["meter_id"])))
        if not candidates:
            print(f"[{canon}] no source meters in v1 houses, skipping")
            continue

        plotted = 0
        attempts = 0
        max_global_attempts = args.n_samples * 6
        while plotted < args.n_samples and attempts < max_global_attempts:
            attempts += 1
            building, meter = candidates[rng.integers(0, len(candidates))]
            picked = pick_active_window(building, meter, canon, rng)
            if picked is None:
                continue
            start_ns, end_ns = picked
            try:
                out_path = plot_one(canon, building, meter, start_ns, end_ns)
                print(f"[{canon}] -> {out_path}")
                plotted += 1
            except Exception as exc:
                print(f"[{canon}] h{building} m{meter} FAILED: {exc}")
        summary[canon] = plotted

    print()
    for canon, n in summary.items():
        print(f"  {canon:<18} -> {n} plots")
    print(f"  Output dir: {OUT_DIR}")


if __name__ == "__main__":
    main()
