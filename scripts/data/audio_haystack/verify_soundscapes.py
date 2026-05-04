#!/usr/bin/env python3
"""Verify a directory of synthesized soundscapes against the spec.

Walks <out_root>/<context_dir>/<split>/<idx>/{soundscape.wav,jams,txt} and reports:
  - audio integrity (loadable, correct duration, correct sample rate)
  - jams parses cleanly and event count matches manifest
  - per-class event counts (should be roughly uniform among included classes)
  - per-context event-density distribution
  - SNR / pitch / time-stretch ranges (sanity)
  - controlled-exclusion stats from the JAMS sandbox

Exits non-zero if any sanity check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import jams
import numpy as np
import soundfile as sf

DEFAULT_ROOT = Path("data/audio_haystack/output")
EXPECTED_SR = 16000
DURATION_TOL_S = 0.01

CONTEXT_DIRS: dict[str, int] = {
    "100s": 100,
    "15min": 900,
    "30min": 1800,
    "1h": 3600,
}


def _check_one(sample_dir: Path, expected_dur: int) -> tuple[bool, dict]:
    wav = sample_dir / "soundscape.wav"
    jp = sample_dir / "soundscape.jams"
    txt = sample_dir / "soundscape.txt"
    out = {"sample": sample_dir.name, "errors": []}

    for p in (wav, jp, txt):
        if not p.exists():
            out["errors"].append(f"missing {p.name}")
    if out["errors"]:
        return False, out

    try:
        info = sf.info(str(wav))
    except Exception as e:
        out["errors"].append(f"sf.info failed: {e}")
        return False, out
    if info.samplerate != EXPECTED_SR:
        out["errors"].append(f"sr={info.samplerate} expected {EXPECTED_SR}")
    if abs(info.duration - expected_dur) > DURATION_TOL_S:
        out["errors"].append(f"dur={info.duration} expected {expected_dur}")
    if info.channels != 1:
        out["errors"].append(f"channels={info.channels}")

    try:
        jam = jams.load(str(jp))
        ann = jam.search(namespace="scaper")[0]
    except Exception as e:
        out["errors"].append(f"jams parse failed: {e}")
        return False, out

    fg = [obs for obs in ann.data if obs.value.get("role") == "foreground"]
    bg = [obs for obs in ann.data if obs.value.get("role") == "background"]
    out["n_fg"] = len(fg)
    out["n_bg"] = len(bg)
    out["labels"] = Counter(obs.value["label"] for obs in fg)
    out["snr_range"] = (
        min(obs.value["snr"] for obs in fg) if fg else None,
        max(obs.value["snr"] for obs in fg) if fg else None,
    )
    out["pitch_range"] = (
        min(obs.value["pitch_shift"] for obs in fg) if fg else None,
        max(obs.value["pitch_shift"] for obs in fg) if fg else None,
    )
    out["ts_range"] = (
        min(obs.value["time_stretch"] for obs in fg) if fg else None,
        max(obs.value["time_stretch"] for obs in fg) if fg else None,
    )
    out["bg_scene"] = bg[0].value["label"] if bg else None

    # Controlled-exclusion sandbox payload (added by generate_soundscapes.py).
    sb = getattr(ann.sandbox, "audio_haystack", None)
    if sb is None:
        out["sandbox_excluded_classes"] = None
        out["sandbox_split"] = None
    else:
        sb_dict = dict(sb)
        out["sandbox_excluded_classes"] = list(sb_dict.get("excluded_classes", []))
        out["sandbox_split"] = sb_dict.get("split")
        # Sanity: emitted labels must be disjoint from excluded.
        emitted = set(obs.value["label"] for obs in fg)
        bad = emitted & set(out["sandbox_excluded_classes"])
        if bad:
            out["errors"].append(f"excluded class(es) leaked into output: {bad}")

    return not out["errors"], out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--max-per-context", type=int, default=None)
    args = ap.parse_args()

    root: Path = args.out_root.resolve()
    if not root.exists():
        sys.exit(f"out-root missing: {root}")

    overall_ok = True
    summary: dict = {}
    for ctx_name, expected_dur in CONTEXT_DIRS.items():
        ctx_dir = root / ctx_name
        if not ctx_dir.exists():
            continue
        for split in ("train", "val", "test"):
            split_dir = ctx_dir / split
            if not split_dir.exists():
                continue
            sample_dirs = sorted(p for p in split_dir.iterdir() if p.is_dir())
            if args.max_per_context:
                sample_dirs = sample_dirs[: args.max_per_context]

            if not sample_dirs:
                continue

            n_pass = 0
            n_fail = 0
            all_labels: Counter = Counter()
            scene_counter: Counter = Counter()
            excluded_size_counts: Counter = Counter()
            densities: list[float] = []
            snr_lo, snr_hi = float("inf"), float("-inf")
            pitch_lo, pitch_hi = float("inf"), float("-inf")
            ts_lo, ts_hi = float("inf"), float("-inf")
            bad_samples: list[dict] = []

            for sd in sample_dirs:
                ok, info = _check_one(sd, expected_dur)
                if not ok:
                    n_fail += 1
                    bad_samples.append(info)
                    continue
                n_pass += 1
                all_labels.update(info["labels"])
                if info["bg_scene"]:
                    scene_counter[info["bg_scene"]] += 1
                if info.get("sandbox_excluded_classes") is not None:
                    excluded_size_counts[len(info["sandbox_excluded_classes"])] += 1
                densities.append(info["n_fg"] / (expected_dur / 60.0))  # events/min
                if info["snr_range"][0] is not None:
                    snr_lo = min(snr_lo, info["snr_range"][0])
                    snr_hi = max(snr_hi, info["snr_range"][1])
                    pitch_lo = min(pitch_lo, info["pitch_range"][0])
                    pitch_hi = max(pitch_hi, info["pitch_range"][1])
                    ts_lo = min(ts_lo, info["ts_range"][0])
                    ts_hi = max(ts_hi, info["ts_range"][1])

            key = f"{ctx_name}/{split}"
            summary[key] = {
                "n_samples": len(sample_dirs),
                "n_pass": n_pass,
                "n_fail": n_fail,
                "events_per_min": {
                    "min": round(min(densities), 2) if densities else None,
                    "median": round(float(np.median(densities)), 2) if densities else None,
                    "max": round(max(densities), 2) if densities else None,
                },
                "label_counts": dict(all_labels.most_common()),
                "scene_counts": dict(scene_counter.most_common()),
                "excluded_size_counts": dict(sorted(excluded_size_counts.items())),
                "snr_range": (round(snr_lo, 2), round(snr_hi, 2)) if snr_lo != float("inf") else None,
                "pitch_range": (round(pitch_lo, 2), round(pitch_hi, 2)) if pitch_lo != float("inf") else None,
                "time_stretch_range": (round(ts_lo, 3), round(ts_hi, 3)) if ts_lo != float("inf") else None,
            }
            if bad_samples:
                summary[key]["bad_samples"] = bad_samples[:10]
                overall_ok = False

    print(json.dumps(summary, indent=2))
    sys.exit(0 if overall_ok else 1)


if __name__ == "__main__":
    main()
