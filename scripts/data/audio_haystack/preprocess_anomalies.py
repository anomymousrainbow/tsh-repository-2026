#!/usr/bin/env python3
"""Pre-process the ESC-50 anomaly bank for Scaper.

Anomaly classes are *out-of-vocabulary* sound events that Stage-1 inserts
into a fraction of soundscapes (controlled by ``--p-anomaly`` in
``generate_soundscapes.py``). Anomaly_detection / anomaly_localization
QA tasks then read these from the JAMS sandbox.

Two classes are kept by default:
  - ``glass_breaking`` — sharp impulse, very distinct from urban classes.
  - ``crying_baby``    — sustained vocal, very distinct from urban classes.

Pipeline:
  1. Resample to 16 kHz mono via sox (no silence stripping — anomaly clips
     like ``glass_breaking`` are transient bursts with quiet tails that the
     silence-strip in preprocess_foreground.py would chew through and drop;
     we keep the natural envelope so Scaper inserts them honestly).
  2. Drop clips below MIN_DURATION_S (0.4 s).

Output layout (Scaper-ready, split-stratified by ESC-50 fold):
  <out_dir>/<split>/<class_name>/f<fold>_<source_filename>.wav

Where <split> is derived from ESC-50 folds:
  train: folds 1-3  (24 clips/class)
  val:   fold 4     ( 8 clips/class)
  test:  fold 5     ( 8 clips/class)

The ``f<fold>_`` filename prefix lets ``check_no_leakage.py`` validate
that anomaly source clips never cross a split boundary.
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

DEFAULT_RAW_ROOT = Path("data/audio_haystack/downloads/ESC-50-master")
DEFAULT_OUT_ROOT = Path("data/audio_haystack/source/anomalies")

# Anomaly class set. Both are unambiguously out-of-vocabulary for the
# 9-class UrbanSound8K foreground bank used by `preprocess_foreground.py`.
KEEP_CLASSES: tuple[str, ...] = ("glass_breaking", "crying_baby")

MIN_DURATION_S = 0.4
TARGET_SR = 16000

# ESC-50 has 5 stratified folds. Mirror UrbanSound8K's split shape:
# bulk → train, one fold each for val/test.
FOLD_TO_SPLIT: dict[int, str] = {
    1: "train", 2: "train", 3: "train",
    4: "val",
    5: "test",
}


@dataclass
class Clip:
    fold: int
    fname: str
    cls: str


def parse_metadata(csv_path: Path) -> list[Clip]:
    rows: list[Clip] = []
    with csv_path.open() as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            rows.append(
                Clip(
                    fold=int(r["fold"]),
                    fname=r["filename"],
                    cls=r["category"],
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
    """Return (status, message). status in {kept, drop_short, missing, error}."""
    src = raw_root / "audio" / clip.fname
    if not src.exists():
        return "missing", str(src)

    split = FOLD_TO_SPLIT[clip.fold]
    out_dir = out_root / split / clip.cls
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"f{clip.fold}_{clip.fname}"

    try:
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
        return "drop_short", clip.fname

    return "kept", clip.fname


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--keep-classes",
        nargs="+",
        default=list(KEEP_CLASSES),
        help="ESC-50 categories to keep as anomaly classes (default: glass_breaking, crying_baby).",
    )
    ap.add_argument(
        "--clean", action="store_true", help="Wipe out-root before processing"
    )
    args = ap.parse_args()

    raw_root: Path = args.raw_root.resolve()
    out_root: Path = args.out_root.resolve()
    csv_path = raw_root / "meta" / "esc50.csv"
    if not csv_path.exists():
        sys.exit(f"meta csv missing: {csv_path}")
    audio_root = raw_root / "audio"
    if not audio_root.exists():
        sys.exit(f"audio dir missing: {audio_root}")

    if args.clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    keep = set(args.keep_classes)
    clips = [c for c in parse_metadata(csv_path) if c.cls in keep]
    if not clips:
        sys.exit(f"no clips found for classes {keep}")
    print(f"[info] {len(clips)} clips for classes={sorted(keep)}")

    counters: dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(process_one, c, raw_root, out_root): c for c in clips}
        done = 0
        for fut in as_completed(futures):
            status, _msg = fut.result()
            counters[status] = counters.get(status, 0) + 1
            done += 1
            if done % 20 == 0 or done == len(clips):
                print(f"  [{done:>3}/{len(clips)}] {counters}")
    print(f"[done] {counters}")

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
