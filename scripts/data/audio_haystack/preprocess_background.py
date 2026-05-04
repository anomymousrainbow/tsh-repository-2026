#!/usr/bin/env python3
"""Pre-process the TUT 2016 background bank for Scaper.

Pipeline:
  1. Walk every audio/<x>.wav file under <raw_root>/TUT-acoustic-scenes-2016-development/.
  2. Look up its scene from meta.txt; keep only KEEP_SCENES (home, residential_area,
     city_center, park).
  3. Resample each clip to 16 kHz mono → temp dir.
  4. Concatenate all temp clips of a scene into one long file
     <out_root>/<scene>/<scene>_concat.wav (Scaper samples source_time inside this).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_RAW_ROOT = Path("data/audio_haystack/downloads")
DEFAULT_OUT_ROOT = Path("data/audio_haystack/source/background")

KEEP_SCENES = {"home", "residential_area", "city_center", "park"}
TARGET_SR = 16000
# Minimum concat length so Scaper can host any context up to 1 h with margin.
# The TUT 2016 dev set ships ~39 min per scene across all 8 archives; we follow
# the spec's "use 2 archives" guidance (~7-13 min raw per scene), then tile with
# `sox ... repeat N` to reach this floor — no fades, no resampling artifacts,
# at the cost of cycling within a single soundscape at long contexts.
MIN_BG_DURATION_S = 3800


def _run_sox(args: list[str]) -> None:
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["soxi", "-D", str(path)], check=True, capture_output=True, text=True
    )
    return float(out.stdout.strip())


def parse_meta(meta_path: Path) -> dict[str, str]:
    """Map relative audio path (audio/X.wav) → scene label."""
    out: dict[str, str] = {}
    with meta_path.open() as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            audio_rel, scene = parts[0], parts[1]
            out[audio_rel] = scene
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument(
        "--clean", action="store_true", help="Wipe out-root before processing"
    )
    args = ap.parse_args()

    raw_root: Path = args.raw_root.resolve()
    out_root: Path = args.out_root.resolve()
    dev_root = raw_root / "TUT-acoustic-scenes-2016-development"
    meta_path = dev_root / "meta.txt"
    if not meta_path.exists():
        sys.exit(f"meta.txt missing: {meta_path}")

    if args.clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    rel2scene = parse_meta(meta_path)
    print(f"[info] {len(rel2scene)} clips listed in meta.txt")
    audio_root = dev_root / "audio"
    if not audio_root.exists():
        sys.exit(f"audio dir missing: {audio_root}")

    # Group source files by scene, only those that actually exist on disk
    by_scene: dict[str, list[Path]] = {s: [] for s in KEEP_SCENES}
    missing = 0
    skipped = 0
    for rel, scene in rel2scene.items():
        if scene not in KEEP_SCENES:
            skipped += 1
            continue
        p = dev_root / rel
        if not p.exists():
            missing += 1
            continue
        by_scene[scene].append(p)
    print(f"[info] kept scenes: {KEEP_SCENES}; off-scene skipped={skipped}; on-scene missing={missing}")
    for s, paths in by_scene.items():
        print(f"  {s:>20s}  on-disk={len(paths)}")

    with tempfile.TemporaryDirectory(prefix="tut_resample_") as tmpdir:
        tmp = Path(tmpdir)
        for scene, srcs in by_scene.items():
            if not srcs:
                print(f"[warn] no clips on disk for scene {scene}")
                continue
            print(f"[scene] {scene}: resampling {len(srcs)} clips")
            tmp_paths: list[Path] = []
            for i, src in enumerate(sorted(srcs)):
                tmp_path = tmp / f"{scene}_{i:04d}.wav"
                _run_sox(
                    [
                        "sox",
                        str(src),
                        "-r",
                        str(TARGET_SR),
                        "-c",
                        "1",
                        "-b",
                        "16",
                        str(tmp_path),
                    ]
                )
                tmp_paths.append(tmp_path)

            scene_dir = out_root / scene
            scene_dir.mkdir(parents=True, exist_ok=True)
            concat_path = scene_dir / f"{scene}_concat.wav"
            print(f"[scene] {scene}: concatenating → {concat_path}")
            _run_sox(["sox", *map(str, tmp_paths), str(concat_path)])
            dur = _probe_duration(concat_path)
            # Tile to reach MIN_BG_DURATION_S so Scaper can host long contexts.
            # `sox ... repeat N` produces a file of length (N+1) * dur.
            if dur < MIN_BG_DURATION_S:
                repeats = int((MIN_BG_DURATION_S + dur - 1) // dur)  # need (repeats+1)*dur >= MIN
                tiled_path = scene_dir / f"{scene}_concat_tiled.wav"
                _run_sox(["sox", str(concat_path), str(tiled_path), "repeat", str(repeats)])
                tiled_path.replace(concat_path)
                dur = _probe_duration(concat_path)
                print(f"  tiled ×{repeats + 1}: {dur:.1f} s ({dur/60:.1f} min)")
            else:
                print(f"  duration: {dur:.1f} s ({dur/60:.1f} min)")


if __name__ == "__main__":
    main()
