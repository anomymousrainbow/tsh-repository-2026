#!/usr/bin/env python3
"""
Phase 0 of UK_DALE_HAYSTACK_PLAN.md.

Builds three artifacts under data/uk_dale/uk_dale_haystack/:

  source_manifest.json   - sha256 + size of ukdale.h5 (regeneration check)
  manifest.json          - per-house metadata + canonical-vocab availability
  split_manifest.json    - (house, ISO-week) -> {train,validation,test}, seed 42

Houses kept: 1, 2, 5 (per plan; house 3 too short, house 4 has bundled labels).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin  # noqa: F401  registers blosc/zstd codecs for ukdale.h5
import numpy as np
import pandas as pd

from src.datasets.uk_dale_haystack.core.activity_regimes import (
    REGIMES,
    V1_VOCAB,
    canonicalize,
)

UK_DALE_DIR = Path("data/uk_dale")
H5_PATH = UK_DALE_DIR / "ukdale.h5"
HAYSTACK_DIR = UK_DALE_DIR / "uk_dale_haystack"

KEPT_HOUSES = (1, 2, 5)
SPLIT_SEED = 42
SPLIT_FRACTIONS = (0.80, 0.10, 0.10)  # train, val, test


# ---------------------------------------------------------------------------
# Source pin
# ---------------------------------------------------------------------------

def sha256_of(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_source_manifest() -> dict[str, Any]:
    real = H5_PATH.resolve()
    print(f"Hashing {H5_PATH} -> {real} (this takes ~15s for 6.3 GB)")
    sha = sha256_of(H5_PATH)
    size = H5_PATH.stat().st_size
    return {
        "path": str(H5_PATH),
        "resolved_path": str(real),
        "sha256": sha,
        "size_bytes": size,
        "size_gb": round(size / 1024**3, 3),
    }


# ---------------------------------------------------------------------------
# Per-house metadata
# ---------------------------------------------------------------------------

def appliance_label(a: dict) -> str:
    """Stringify an appliance entry as 'type#instance' (instance suppressed if 1)."""
    t = a.get("type") or a.get("original_name") or "unknown"
    inst = a.get("instance", 1)
    return f"{t}#{inst}" if inst and inst > 1 else str(t)


def load_building_metadata(f: h5py.File, building: int) -> dict[str, Any]:
    md = pickle.loads(f[f"building{building}"].attrs["metadata"])

    elec_meters = md.get("elec_meters", {}) or {}
    appliances = md.get("appliances", []) or []

    # meter -> [appliance entries]
    meter_to_appliances: dict[int, list[dict[str, Any]]] = {}
    for a in appliances:
        for m in a.get("meters", []):
            meter_to_appliances.setdefault(m, []).append(a)

    site_meters = [m for m, info in elec_meters.items()
                   if info.get("site_meter") is True]

    # mains channel = meter1 (the 6 s active-power mains, UK-DALE convention).
    # The other site_meter in each house (54 / 20 / 26) is the 1 s
    # sound-card-derived apparent-power mains -- a v2 candidate, not v1.
    # NILMTK marks meter1 disabled=True for some processing reason but the
    # data table is intact and is the canonical 6 s active-power channel.
    mains_meter = 1 if 1 in elec_meters else (site_meters[0] if site_meters else None)

    # original_name prefixes that disqualify a meter from v1 even if its
    # NILMTK type maps to v1 vocab. Currently: any "gas_*" appliance because
    # the electric meter only sees the control circuit (igniter / fan), not
    # the actual heat -- e.g. h1 m42 (type='oven', original_name='gas_oven',
    # p95 power = 3W).
    EXCLUDED_ORIGINAL_PREFIXES = ("gas_",)

    # Per-meter -> canonical vocab availability.
    #
    # Multi-label meters: NILMTK records every appliance ever plugged into a
    # given socket. We keep the meter iff every entry canonicalizes to the
    # same v1 name (e.g. h1 m5 has washer_dryer instances 1 and 2 -- one
    # physical appliance replaced over time, both on this meter; safe). We
    # drop the meter if entries map to different canonical names (truly
    # ambiguous) or to a mix of v1 + non-v1 (h1 m10 = kettle + food
    # processor + toasted sandwich maker; we cannot tell which is on).
    canonical_meters: dict[str, list[dict[str, Any]]] = {}
    for meter, app_list in meter_to_appliances.items():
        if meter in site_meters:
            continue
        if any(
            (a.get("original_name") or "").lower().startswith(EXCLUDED_ORIGINAL_PREFIXES)
            for a in app_list
        ):
            continue
        canon_set = {canonicalize(a.get("type") or a.get("original_name")) for a in app_list}
        if len(canon_set) != 1:
            continue
        canon = next(iter(canon_set))
        if canon is None:
            continue
        # Pull metadata from the first entry; merge min_on/off across entries
        # by taking the most permissive (max on, min off) so we don't drop
        # bouts because of a stricter sub-instance setting.
        min_on = max(
            (a.get("min_on_duration") or 0) for a in app_list
        ) or None
        min_off = max(
            (a.get("min_off_duration") or 0) for a in app_list
        ) or None
        nominal = next(
            (a.get("nominal_consumption", {}).get("on_power") for a in app_list
             if a.get("nominal_consumption", {}).get("on_power") is not None),
            None,
        )
        canonical_meters.setdefault(canon, []).append({
            "meter_id": int(meter),
            "instances": [int(a.get("instance", 1)) for a in app_list],
            "raw_names": sorted({a.get("type") or a.get("original_name") for a in app_list}),
            "nominal_on_power_w": nominal,
            "min_on_duration_s": min_on,
            "min_off_duration_s": min_off,
            "data_location": elec_meters.get(meter, {}).get("data_location"),
        })

    # All meter -> raw label list (for inspection / debugging)
    meter_to_label = {
        int(m): "+".join(appliance_label(a) for a in app_list)
        for m, app_list in meter_to_appliances.items()
    }

    return {
        "building": int(building),
        "n_meters": len(elec_meters),
        "site_meters": [int(m) for m in site_meters],
        "mains_meter": int(mains_meter) if mains_meter is not None else None,
        "timeframe": md.get("timeframe"),
        "n_occupants": md.get("n_occupants"),
        "building_type": md.get("building_type"),
        "meter_to_label": meter_to_label,
        "canonical_meters": canonical_meters,
    }


def build_manifest() -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "houses_kept": list(KEPT_HOUSES),
        "v1_vocab": V1_VOCAB,
        "regimes": REGIMES,
        "houses": {},
    }
    with h5py.File(H5_PATH, "r") as f:
        for b in KEPT_HOUSES:
            manifest["houses"][str(b)] = load_building_metadata(f, b)

    # Per-vocab per-house availability summary
    availability: dict[str, list[int]] = {a: [] for a in V1_VOCAB}
    for b in KEPT_HOUSES:
        cm = manifest["houses"][str(b)]["canonical_meters"]
        for canon in cm:
            availability[canon].append(b)
    manifest["availability"] = availability
    return manifest


# ---------------------------------------------------------------------------
# Splits: (house, ISO-week) -> {train, val, test}
# ---------------------------------------------------------------------------

def iso_weeks_for_house(timeframe: dict[str, str]) -> list[str]:
    """Enumerate the ISO-weeks (as 'YYYY-W##') covered by a house's timeframe."""
    start = pd.Timestamp(timeframe["start"]).tz_convert("UTC")
    end = pd.Timestamp(timeframe["end"]).tz_convert("UTC")
    # iter weekly Monday boundaries
    week_starts = pd.date_range(
        start.normalize() - pd.Timedelta(days=start.weekday()),
        end + pd.Timedelta(days=1),
        freq="7D",
        tz="UTC",
    )
    weeks: list[str] = []
    seen: set[str] = set()
    for ws in week_starts:
        iso = ws.isocalendar()
        key = f"{iso.year}-W{iso.week:02d}"
        if key not in seen:
            weeks.append(key)
            seen.add(key)
    return weeks


def build_split_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    rng = np.random.default_rng(SPLIT_SEED)
    pairs: list[tuple[int, str]] = []
    per_house_weeks: dict[str, list[str]] = {}
    for b in KEPT_HOUSES:
        weeks = iso_weeks_for_house(manifest["houses"][str(b)]["timeframe"])
        per_house_weeks[str(b)] = weeks
        pairs.extend((b, w) for w in weeks)

    n = len(pairs)
    perm = rng.permutation(n)
    n_train = int(round(n * SPLIT_FRACTIONS[0]))
    n_val = int(round(n * SPLIT_FRACTIONS[1]))
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]

    def take(idx_arr: np.ndarray) -> list[list[Any]]:
        # JSON-friendly: list of [str(house), week]
        return [[str(pairs[i][0]), pairs[i][1]] for i in sorted(idx_arr.tolist())]

    return {
        "seed": SPLIT_SEED,
        "fractions": list(SPLIT_FRACTIONS),
        "n_weeks_total": n,
        "per_house_week_counts": {h: len(w) for h, w in per_house_weeks.items()},
        "train":      take(train_idx),
        "validation": take(val_idx),
        "test":       take(test_idx),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sha", action="store_true",
                    help="Skip the source sha256 (fast iteration; not for canonical builds).")
    args = ap.parse_args()

    HAYSTACK_DIR.mkdir(parents=True, exist_ok=True)

    if args.skip_sha:
        sm = {"path": str(H5_PATH), "sha256": "SKIPPED", "size_bytes": H5_PATH.stat().st_size}
    else:
        sm = build_source_manifest()
    (HAYSTACK_DIR / "source_manifest.json").write_text(json.dumps(sm, indent=2))
    print(f"  -> source_manifest.json (sha256={sm['sha256'][:12]}...)")

    manifest = build_manifest()
    (HAYSTACK_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"  -> manifest.json ({len(manifest['houses'])} houses)")

    split = build_split_manifest(manifest)
    (HAYSTACK_DIR / "split_manifest.json").write_text(json.dumps(split, indent=2))
    print(
        f"  -> split_manifest.json (n={split['n_weeks_total']} weeks; "
        f"train={len(split['train'])} val={len(split['validation'])} test={len(split['test'])})"
    )

    # Console summary
    print("\nv1-vocab availability (house ids per canonical):")
    for canon in V1_VOCAB:
        houses = manifest["availability"][canon]
        print(f"  {canon:<18} -> {houses}")


if __name__ == "__main__":
    main()
