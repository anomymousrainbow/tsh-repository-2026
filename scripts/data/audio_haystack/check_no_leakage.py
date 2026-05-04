#!/usr/bin/env python3
"""Cross-split source-clip leakage audit for the audio-haystack soundscape pool.

Walks `data/audio_haystack/output/<ctx>/<split>/<idx>/soundscape.jams`, extracts
every foreground event's `source_file` filename, groups by split, and asserts
that train / val / test source-clip sets are pairwise disjoint.

Also asserts that every clip's filename starts with `f<fold>_` and that fold
matches the split's allowed folds:
  train: 1-8, val: 9, test: 10.

Exits non-zero on any violation. Run after every regeneration of the pool.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import jams

DEFAULT_ROOT = Path("data/audio_haystack/output")

ALLOWED_FOLDS = {
    "train": set(range(1, 9)),
    "val": {9},
    "test": {10},
}

FOLD_RE = re.compile(r"^f(\d+)_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=DEFAULT_ROOT)
    args = ap.parse_args()

    root: Path = args.out_root.resolve()
    if not root.exists():
        sys.exit(f"out-root missing: {root}")

    by_split: dict[str, set[str]] = defaultdict(set)
    by_split_anomaly: dict[str, set[str]] = defaultdict(set)
    fold_violations: list[tuple[str, str, int]] = []  # (split, fname, fold)
    anom_fold_violations: list[tuple[str, str, int]] = []
    n_jams = 0

    # ESC-50 anomaly fold→split mapping (must mirror preprocess_anomalies.py).
    ALLOWED_ANOM_FOLDS = {
        "train": {1, 2, 3},
        "val": {4},
        "test": {5},
    }

    for ctx_dir in sorted(root.iterdir()):
        if not ctx_dir.is_dir():
            continue
        for split_dir in sorted(ctx_dir.iterdir()):
            if not split_dir.is_dir():
                continue
            split = split_dir.name
            if split not in ALLOWED_FOLDS:
                continue
            for sample_dir in sorted(split_dir.iterdir()):
                jp = sample_dir / "soundscape.jams"
                if not jp.exists():
                    continue
                n_jams += 1
                jam = jams.load(str(jp))
                ann = jam.search(namespace="scaper")[0]

                # Anomaly source files come from the JAMS sandbox (NOT from
                # the foreground event list, because the sandbox is the
                # source of truth — the event list also contains the same
                # entry but distinguishing it requires the sandbox lookup).
                anomaly_sources: set[str] = set()
                sandbox = ann.sandbox
                if "audio_haystack" in sandbox.keys():
                    for a in sandbox["audio_haystack"].get("anomalies", []) or []:
                        anomaly_sources.add(str(a.get("source_file", "")))

                for obs in ann.data:
                    if obs.value.get("role") != "foreground":
                        continue
                    src_full = str(obs.value["source_file"])
                    src = Path(src_full).name
                    if src_full in anomaly_sources:
                        # Anomaly source — validate against ESC-50 folds.
                        by_split_anomaly[split].add(src)
                        m = FOLD_RE.match(src)
                        if m is None:
                            anom_fold_violations.append((split, src, -1))
                            continue
                        fold = int(m.group(1))
                        if fold not in ALLOWED_ANOM_FOLDS[split]:
                            anom_fold_violations.append((split, src, fold))
                        continue
                    by_split[split].add(src)
                    m = FOLD_RE.match(src)
                    if m is None:
                        fold_violations.append((split, src, -1))
                        continue
                    fold = int(m.group(1))
                    if fold not in ALLOWED_FOLDS[split]:
                        fold_violations.append((split, src, fold))

    print(f"[info] scanned {n_jams} jams files across "
          f"{', '.join(sorted(by_split.keys()))}")
    for split, clips in by_split.items():
        print(f"  {split}: {len(clips)} unique foreground clips")
    for split, clips in by_split_anomaly.items():
        print(f"  {split}: {len(clips)} unique anomaly clips")

    failures = []
    splits = sorted(by_split.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            shared = by_split[a] & by_split[b]
            print(f"  fg {a} ∩ {b}: {len(shared)} shared clips")
            if shared:
                failures.append((a, b, sorted(list(shared))[:10]))
            shared_anom = by_split_anomaly[a] & by_split_anomaly[b]
            print(f"  anom {a} ∩ {b}: {len(shared_anom)} shared clips")
            if shared_anom:
                failures.append((f"anom:{a}", b, sorted(list(shared_anom))[:10]))

    if fold_violations:
        print(f"[warn] {len(fold_violations)} fg fold violations (clip used in wrong split):")
        for split, fname, fold in fold_violations[:10]:
            print(f"  {split}: {fname} (fold={fold})")
        failures.append(("fold-mismatch", "expected-folds", fold_violations[:10]))
    if anom_fold_violations:
        print(f"[warn] {len(anom_fold_violations)} anomaly fold violations:")
        for split, fname, fold in anom_fold_violations[:10]:
            print(f"  {split}: {fname} (fold={fold})")
        failures.append(("anom-fold-mismatch", "expected-folds", anom_fold_violations[:10]))

    if failures:
        print("\n[FAIL] leakage detected:")
        for f in failures:
            print(f"  {f[0]} ↔ {f[1]}: {f[2]}")
        sys.exit(1)

    print("\n[PASS] no source-clip leakage; folds match split assignment.")


if __name__ == "__main__":
    main()
