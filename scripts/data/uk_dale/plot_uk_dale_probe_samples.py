#!/usr/bin/env python3
"""
Companion to scripts/probe_insertion_shortcut.py.

For each appliance and each channel (mains, submeter), plot N matched pairs
(natural vs inserted) side-by-side so a human can eyeball whether the two
distributions are visually distinguishable. The same window length is used
for both panels (window = window_factor * median_bout_duration, capped).

Output: data/uk_dale/inspect/probe_compare/{source}/{appliance}/sample_NN.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src.datasets.uk_dale_haystack.core.background_sampler import BackgroundSampler
from src.datasets.uk_dale_haystack.loader import (
    UKD_HAYSTACK_DIR,
    NOMINAL_DT_S,
)
from src.datasets.uk_dale_haystack.scripts.probe_insertion_shortcut import (
    collect_inserted_window,
    collect_natural_window,
)

OUT_DIR = Path("data/uk_dale/inspect/probe_compare")


def plot_pair(
    natural: np.ndarray, inserted: np.ndarray,
    bout_centre_idx: int, bout_n_samples: int,
    appliance: str, source: str, dt_s: float,
    out_path: Path, idx: int,
) -> None:
    n = natural.shape[0]
    t_min = (np.arange(n) * dt_s) / 60.0

    bout_x0 = ((bout_centre_idx - bout_n_samples // 2) * dt_s) / 60.0
    bout_x1 = ((bout_centre_idx + bout_n_samples // 2) * dt_s) / 60.0

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(13, 5.5), sharex=True, sharey=True)

    for ax, sig, title in (
        (ax0, natural,  f"NATURAL  ({source})"),
        (ax1, inserted, f"INSERTED ({source})"),
    ):
        ax.plot(t_min, sig, color="black", lw=0.6)
        ax.axvspan(bout_x0, bout_x1, color="#4caf50", alpha=0.18, linewidth=0)
        ax.set_ylabel("watts")
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(alpha=0.25)

    ax1.set_xlabel("minutes from window start (bout centred)")
    fig.suptitle(
        f"{appliance}  --  sample {idx:02d}  --  window={n}samp ({n*dt_s:.0f}s)",
        fontsize=11,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bout-index",
                    default=str(UKD_HAYSTACK_DIR / "bout_index.parquet"))
    ap.add_argument("--appliances", nargs="+", default=None,
                    help="Default: any appliance with >=200 train bouts.")
    ap.add_argument("--sources", nargs="+",
                    choices=["mains", "submeter"], default=["mains", "submeter"])
    ap.add_argument("--n-samples", type=int, default=5)
    ap.add_argument("--window-factor", type=float, default=4.0)
    ap.add_argument("--max-window-samples", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    bouts = pl.read_parquet(args.bout_index)
    sampler = BackgroundSampler(bouts, "train")
    rng = np.random.default_rng(args.seed)

    if args.appliances:
        targets = list(args.appliances)
    else:
        targets = []
        for app in bouts.filter(pl.col("split") == "train")["appliance"].unique().to_list():
            n = bouts.filter((pl.col("appliance") == app) & (pl.col("split") == "train")).height
            if n >= 200:
                targets.append(app)
    targets.sort()

    dt_s = NOMINAL_DT_S
    for source in args.sources:
        for app in targets:
            sub = bouts.filter((pl.col("appliance") == app) & (pl.col("split") == "train"))
            if sub.height < args.n_samples:
                print(f"  [{source}] {app:<18} SKIP (only {sub.height} bouts)")
                continue
            dur_med_s = float(sub["duration_s"].median())
            window_samples = max(20, int(args.window_factor * dur_med_s / dt_s))
            window_samples = min(window_samples, args.max_window_samples)

            rows = sub.to_dicts()
            rng.shuffle(rows)
            plotted = 0
            attempts = 0
            for row in rows:
                if plotted >= args.n_samples or attempts > args.n_samples * 5:
                    break
                attempts += 1
                nat = collect_natural_window(row, window_samples, dt_s, source)
                ins = collect_inserted_window(row, sampler, window_samples, dt_s, rng, source)
                if nat is None or ins is None:
                    continue
                bout_n = max(1, int(round((row["end_ns"] - row["start_ns"]) / 1e9 / dt_s)))
                centre = window_samples // 2
                out_path = OUT_DIR / source / app / f"sample_{plotted:02d}.png"
                plot_pair(nat, ins, centre, bout_n, app, source, dt_s, out_path, plotted)
                plotted += 1
            print(f"  [{source}] {app:<18} -> {plotted} pair plots in {OUT_DIR / source / app}")

    print(f"\nDone. Inspect in: {OUT_DIR}")


if __name__ == "__main__":
    main()
