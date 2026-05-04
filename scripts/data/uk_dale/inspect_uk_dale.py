#!/usr/bin/env python3
"""
One-off inspection: per-building UK-DALE metadata summary + 24h plot of
mains with the top-N appliance overlays.

Outputs to data/uk_dale/inspect/.
"""
from __future__ import annotations

import argparse
import bisect
import json
import pickle
from pathlib import Path

import hdf5plugin  # noqa: F401  registers blosc/zstd
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

H5 = Path("/data/projects/Anon-TSLM/data/uk_dale/ukdale.h5")
OUT = Path("/data/projects/Anon-TSLM/data/uk_dale/inspect")


def appliance_label(a: dict) -> str:
    name = a.get("original_name") or a.get("type") or "unknown"
    inst = a.get("instance")
    return f"{name}" + (f"#{inst}" if inst and inst > 1 else "")


def load_building_metadata(f: h5py.File, building: int) -> dict:
    md = pickle.loads(f[f"building{building}"].attrs["metadata"])
    meter_to_appliance: dict[int, list[str]] = {}
    for a in md.get("appliances", []):
        for m in a.get("meters", []):
            meter_to_appliance.setdefault(m, []).append(appliance_label(a))
    return {
        "n_meters": len(md.get("elec_meters", {})),
        "site_meters": [m for m, info in md.get("elec_meters", {}).items()
                        if info.get("site_meter") is True],
        "meter_to_appliance": meter_to_appliance,
        "timeframe": md.get("timeframe"),
        "n_occupants": md.get("n_occupants"),
        "building_type": md.get("building_type"),
    }


def read_meter_window(f: h5py.File, building: int, meter: int,
                      t0_ns: int, t1_ns: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (timestamps_ns, power_watts) for [t0_ns, t1_ns)."""
    table = f[f"building{building}/elec/meter{meter}/table"]
    n = table.shape[0]
    # Read just the index column, in chunks, to locate the window
    # (8 B/row × 21M ≈ 170 MB worst case; still fine to read once.)
    idx = table["index"][:]
    lo = int(np.searchsorted(idx, t0_ns, side="left"))
    hi = int(np.searchsorted(idx, t1_ns, side="left"))
    if lo == hi:
        return np.empty(0, dtype="int64"), np.empty(0, dtype="float32")
    chunk = table[lo:hi]
    return chunk["index"], chunk["values_block_0"].squeeze(-1).astype("float32")


def total_energy_kwh(ts_ns: np.ndarray, p_w: np.ndarray, dt_default_s: float = 6.0) -> float:
    if len(p_w) < 2:
        return 0.0
    dt_s = np.diff(ts_ns).astype("float64") / 1e9
    # Cap large gaps so a missing-data hole doesn't inflate energy
    dt_s = np.where(dt_s > 4 * dt_default_s, dt_default_s, dt_s)
    e_ws = float(np.sum(p_w[:-1] * dt_s))
    return e_ws / 3600.0 / 1000.0


def pick_day_offset(timeframe: dict, frac: float = 0.15) -> pd.Timestamp:
    """Pick a representative day at `frac` into the recording."""
    start = pd.Timestamp(timeframe["start"]).tz_convert("Europe/London")
    end = pd.Timestamp(timeframe["end"]).tz_convert("Europe/London")
    # Round to the start of a local day a few days past `frac`
    pick = start + (end - start) * frac
    pick = pick.normalize()  # midnight local
    return pick


def plot_house_day(building: int, day_local: pd.Timestamp, top_n: int = 6) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    out_png = OUT / f"building{building}_{day_local.date()}.png"

    with h5py.File(H5, "r") as f:
        meta = load_building_metadata(f, building)
        m2a = meta["meter_to_appliance"]
        site = meta["site_meters"][0] if meta["site_meters"] else 1

        # 24h window
        t0 = day_local
        t1 = day_local + pd.Timedelta(days=1)
        t0_ns = t0.value
        t1_ns = t1.value

        # Mains
        ts_m, p_m = read_meter_window(f, building, site, t0_ns, t1_ns)

        # Score appliance meters by their energy in the window, pick top_n
        scores: list[tuple[int, str, float, np.ndarray, np.ndarray]] = []
        for meter, labels in m2a.items():
            if meter == 0 or meter == site:
                continue
            try:
                ts_a, p_a = read_meter_window(f, building, meter, t0_ns, t1_ns)
            except KeyError:
                continue
            if len(ts_a) == 0:
                continue
            e = total_energy_kwh(ts_a, p_a)
            label = "+".join(labels[:2])
            scores.append((meter, label, e, ts_a, p_a))
        scores.sort(key=lambda r: -r[2])
        top = scores[:top_n]

    # Plot
    fig, axes = plt.subplots(2, 1, figsize=(15, 7), sharex=True,
                             gridspec_kw={"height_ratios": [1.6, 1.0]})
    ax0, ax1 = axes

    if len(ts_m):
        ts_m_dt = pd.to_datetime(ts_m, utc=True).tz_convert("Europe/London")
        ax0.plot(ts_m_dt, p_m, color="black", lw=0.6, label=f"mains (meter{site})")
    ax0.set_ylabel("Mains power (W)")
    ax0.set_title(
        f"UK-DALE building {building} — {day_local.date()} — "
        f"{meta['n_meters']} meters total, {len(m2a)} appliance-bearing"
    )
    ax0.legend(loc="upper right", fontsize=8)
    ax0.grid(alpha=0.3)

    cmap = plt.get_cmap("tab10")
    for i, (meter, label, e_kwh, ts_a, p_a) in enumerate(top):
        ts_a_dt = pd.to_datetime(ts_a, utc=True).tz_convert("Europe/London")
        ax1.plot(ts_a_dt, p_a, color=cmap(i % 10), lw=0.7,
                 label=f"m{meter}: {label} ({e_kwh:.2f} kWh)")
    ax1.set_ylabel("Appliance power (W)")
    ax1.set_xlabel("local time")
    ax1.legend(loc="upper right", fontsize=7, ncol=2)
    ax1.grid(alpha=0.3)

    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--buildings", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--frac", type=float, default=0.15,
                    help="Fraction into the recording to pick the inspection day.")
    ap.add_argument("--top-n", type=int, default=6)
    args = ap.parse_args()

    summary = {}
    with h5py.File(H5, "r") as f:
        for b in args.buildings:
            meta = load_building_metadata(f, b)
            day = pick_day_offset(meta["timeframe"], frac=args.frac)
            summary[b] = {**{k: v for k, v in meta.items() if k != "meter_to_appliance"},
                          "appliance_count": len(meta["meter_to_appliance"]),
                          "appliances_sample": [
                              f"m{m}: {','.join(labels[:2])}"
                              for m, labels in list(meta["meter_to_appliance"].items())[:8]
                          ],
                          "inspect_day": str(day.date())}

    print(json.dumps(summary, indent=2, default=str))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    for b in args.buildings:
        meta = summary[b]
        day = pd.Timestamp(meta["inspect_day"], tz="Europe/London")
        png = plot_house_day(b, day, top_n=args.top_n)
        print(f"  wrote {png}")


if __name__ == "__main__":
    main()
