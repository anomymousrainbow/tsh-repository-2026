#!/usr/bin/env python3
"""Pre-process the UrbanSound8K foreground bank for Scaper.

Pipeline per clip:
  1. Filter out clips shorter than MIN_DURATION_S (1.0 s) using metadata duration.
  2. Resample to 16 kHz mono via sox.
  3. Strip leading/trailing silence below SILENCE_THRESHOLD_DB (-40 dB).
  4. Drop clips that fall below MIN_DURATION_S after silence stripping.

Output layout (Scaper-ready, split-stratified):
  <out_dir>/<split>/<class_name>/<fold>_<source_filename>.wav

Where <split> is derived from UrbanSound8K's pre-stratified folds:
  train: folds 1-8     val: fold 9     test: fold 10

This guarantees no source-clip leakage across train/val/test downstream.

Drops the `gun_shot` class entirely (374 clips, off-narrative).
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

DEFAULT_RAW_ROOT = Path("data/audio_haystack/downloads/UrbanSound8K")
DEFAULT_OUT_ROOT = Path("data/audio_haystack/source/foreground")

DROP_CLASSES = {"gun_shot"}
MIN_DURATION_S = 1.0
TARGET_SR = 16000
SILENCE_THRESHOLD_DB = -40

# UrbanSound8K's folds are pre-stratified (no recording-equipment leakage across
# folds). Use them directly as the source of split assignment.
FOLD_TO_SPLIT: dict[int, str] = {
    1: "train", 2: "train", 3: "train", 4: "train",
    5: "train", 6: "train", 7: "train", 8: "train",
    9: "val",
    10: "test",
}


@dataclass
class Clip:
    fold: int
    fname: str
    cls: str
    duration: float


def parse_metadata(csv_path: Path) -> list[Clip]:
    rows: list[Clip] = []
    with csv_path.open() as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            start = float(r["start"])
            end = float(r["end"])
            rows.append(
                Clip(
                    fold=int(r["fold"]),
                    fname=r["slice_file_name"],
                    cls=r["class"],
                    duration=end - start,
                )
            )
    return rows


def _run_sox(args: list[str]) -> None:
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["soxi", "-D", str(path)], check=True, capture_output=True, text=True
    )
    return float(out.stdout.strip())


def process_one(clip: Clip, raw_root: Path, out_root: Path) -> tuple[str, str]:
    """Return (status, message). status in {kept, drop_short_pre, drop_short_post, missing, error}."""
    src = raw_root / "audio" / f"fold{clip.fold}" / clip.fname
    if not src.exists():
        return "missing", str(src)

    if clip.duration < MIN_DURATION_S:
        return "drop_short_pre", clip.fname

    split = FOLD_TO_SPLIT[clip.fold]
    out_dir = out_root / split / clip.cls
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"f{clip.fold}_{clip.fname}"

    try:
        # Resample → mono → strip leading + trailing silence in one sox pass.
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
                str(dest),
                "silence",
                "1",
                "0.1",
                f"{SILENCE_THRESHOLD_DB}d",
                "reverse",
                "silence",
                "1",
                "0.1",
                f"{SILENCE_THRESHOLD_DB}d",
                "reverse",
            ]
        )
    except subprocess.CalledProcessError as e:
        return "error", f"{clip.fname}: sox failed ({e})"

    if not dest.exists() or dest.stat().st_size == 0:
        return "error", f"{clip.fname}: empty output"

    try:
        post_dur = _probe_duration(dest)
    except Exception as e:
        return "error", f"{clip.fname}: probe failed ({e})"

    if post_dur < MIN_DURATION_S:
        dest.unlink()
        return "drop_short_post", clip.fname

    return "kept", clip.fname


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--clean", action="store_true", help="Wipe out-root before processing"
    )
    args = ap.parse_args()

    raw_root: Path = args.raw_root.resolve()
    out_root: Path = args.out_root.resolve()
    csv_path = raw_root / "metadata" / "UrbanSound8K.csv"
    if not csv_path.exists():
        sys.exit(f"metadata csv missing: {csv_path}")
    audio_root = raw_root / "audio"
    if not audio_root.exists():
        sys.exit(f"audio dir missing: {audio_root}")

    if args.clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    clips = [c for c in parse_metadata(csv_path) if c.cls not in DROP_CLASSES]
    print(f"[info] {len(clips)} clips after dropping {DROP_CLASSES}")

    counters: dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(process_one, c, raw_root, out_root): c for c in clips}
        done = 0
        for fut in as_completed(futures):
            status, _msg = fut.result()
            counters[status] = counters.get(status, 0) + 1
            done += 1
            if done % 500 == 0:
                print(f"  [{done:>5}/{len(clips)}] {counters}")
    print(f"[done] {counters}")

    # Per-(split, class) kept counts
    print("[per-(split, class) kept counts]")
    for split in ("train", "val", "test"):
        split_dir = out_root / split
        if not split_dir.exists():
            continue
        print(f"  [{split}]")
        for cls_dir in sorted(split_dir.iterdir()):
            if cls_dir.is_dir():
                n = len(list(cls_dir.glob("*.wav")))
                print(f"    {cls_dir.name:>20s}  {n}")


if __name__ == "__main__":
    main()
