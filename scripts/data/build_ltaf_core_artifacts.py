#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Build core annotation artifacts for LTAF-Haystack.

Runs the full Phase-2 pipeline:
  1. Parse WFDB atr annotations → rhythm timelines (parquet).
  2. Extract N/A/V/Q beat events → beat timelines (parquet).
  3. Build the cross-participant bout index (parquet + json).
  4. Compute paced-beat ratios, flag paced records, write split manifest.

The rhythm-to-rhythm transition matrix module is intentionally NOT invoked
here (kept in tree for future use).
"""

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build LTAF core artifacts.")
    parser.add_argument("--raw-root", type=Path, default=Path("data/ltafdb/raw"))
    parser.add_argument("--output-root", type=Path, default=Path("data/ltafdb/ltaf_haystack"))
    parser.add_argument("--records", nargs="*", default=None)
    parser.add_argument("--source-hz", type=int, default=128)
    parser.add_argument("--min-bout-duration-samples", type=int, default=16)
    parser.add_argument("--max-participants", type=int, default=None)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--paced-threshold", type=float, default=0.05)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        print("[DRY RUN] build_ltaf_core_artifacts")
        print(vars(args))
        return

    from src.datasets.ltaf_haystack.core.ltaf_bout_indexer import LTAFBoutIndexer
    from src.datasets.ltaf_haystack.core.ltaf_timeline_builder import LTAFTimelineBuilder
    from src.datasets.ltaf_haystack.core.participant_splitter import (
        build_split_manifest,
        save_split_manifest,
    )

    builder = LTAFTimelineBuilder(
        source_hz=args.source_hz,
        min_bout_duration_samples=args.min_bout_duration_samples,
        raw_data_dir=args.raw_root,
        output_root=args.output_root,
    )
    builder.build_all_timelines(
        overwrite=args.overwrite,
        record_ids=args.records,
        max_participants=args.max_participants,
    )

    timelines = builder.load_all_timelines(max_participants=args.max_participants)
    indexer = LTAFBoutIndexer(min_bout_duration_samples=args.min_bout_duration_samples)
    index = indexer.build_index(timelines)
    indexer.save_index(index, overwrite=args.overwrite, output_root=args.output_root)
    indexer.print_summary(index, max_rows=20)

    manifest = build_split_manifest(
        participant_ids=sorted(timelines.keys()),
        seed=args.split_seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        paced_threshold=args.paced_threshold,
        beat_timelines_dir=builder.get_beat_timelines_dir(),
    )
    split_path = save_split_manifest(manifest, path=args.output_root / "split_manifest.json")

    paced_records = manifest["paced_records"]

    print("\nLTAF core artifacts built.")
    print(f"  Timelines:         {len(timelines)} participants")
    print(
        f"  Split sizes:       "
        f"train={len(manifest['train'])}, "
        f"validation={len(manifest['validation'])}, "
        f"test={len(manifest['test'])}"
    )
    print(f"  Paced records:     {len(paced_records)} (>{args.paced_threshold:.0%} Q beats)")
    if paced_records:
        print(f"                     {', '.join(paced_records[:10])}" + (" ..." if len(paced_records) > 10 else ""))
    print(f"  Split manifest:    {split_path}")


if __name__ == "__main__":
    main()
