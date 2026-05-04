#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Per-(task, ctx, split) class-balance + per-soundscape QA-count report.

Standalone counterpart to ``verify_audio_haystack.py``: reports balance
without enforcing a tolerance, plus the per-soundscape QA-pair distribution
and the existence task's positive/negative ratio.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from src.datasets.audio_haystack.loader import DIR_TO_CONTEXT


DEFAULT_QA_ROOT = Path("data/audio_haystack/qa_tasks")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa-root", type=Path, default=DEFAULT_QA_ROOT)
    args = parser.parse_args()

    if not args.qa_root.exists():
        print(f"[FAIL] qa-root missing: {args.qa_root}")
        return 1

    print(f"[info] auditing shards under {args.qa_root}\n")

    for ctx_dir in sorted(args.qa_root.iterdir()):
        if not ctx_dir.is_dir() or ctx_dir.name not in DIR_TO_CONTEXT:
            continue
        for task_dir in sorted(ctx_dir.iterdir()):
            if not task_dir.is_dir():
                continue
            for split_dir in sorted(task_dir.iterdir()):
                shard = split_dir / "data.parquet"
                if not shard.exists():
                    continue
                tbl = pq.read_table(shard)
                if tbl.num_rows == 0:
                    continue
                rows = tbl.to_pylist()

                target_hist = Counter(r["target_label"] or "" for r in rows)
                per_audio = Counter(r["audio_path"] for r in rows)
                pos_neg: Counter | None = None
                if task_dir.name == "existence":
                    pos_neg = Counter(r["answer_value"] for r in rows)

                print(
                    f"[{ctx_dir.name}/{task_dir.name}/{split_dir.name}] "
                    f"rows={tbl.num_rows} unique_audio={len(per_audio)} "
                    f"qa/scape mean={tbl.num_rows / max(len(per_audio), 1):.2f}"
                )
                top = sorted(target_hist.items(), key=lambda kv: -kv[1])[:9]
                print("  target_label distribution:")
                for lab, n in top:
                    print(f"    {lab or '<none>':20} {n:5d}")
                if pos_neg is not None:
                    print(f"  existence pos/neg: {dict(pos_neg)}")
                print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
