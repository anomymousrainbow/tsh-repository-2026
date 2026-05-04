#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Pretty-print Audio-Haystack QA samples next to their JAMS ground truth.

Use this to spot-check generated parquet shards before regenerating:

    # 5 random rows from one shard (random selection by default)
    uv run python -m src.datasets.audio_haystack.scripts.inspect_qa_samples \
        --task localization --ctx 100 --split train --n 5

    # All rows, deterministic order, narrowed to one task
    uv run python -m src.datasets.audio_haystack.scripts.inspect_qa_samples \
        --task existence --ctx 100 --split val --n 200 --order

    # Pick by sample_seed
    uv run python -m src.datasets.audio_haystack.scripts.inspect_qa_samples \
        --task counting --ctx 100 --split train --sample-seed 1234

Each row prints:
  - the QA pair (question, answer, answer_value, target_label)
  - the JAMS foreground events that drove the answer
    (those listed in ``target_event_indices``)
  - the full JAMS foreground timeline of the soundscape
  - the absolute WAV path so you can play / copy it
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jams
import numpy as np
import pyarrow.parquet as pq

from src.datasets.audio_haystack.loader import (
    AUDIO_OUTPUT_ROOT,
    AUDIO_OUTPUT_ROOT_ANOMALIES,
    SUBROOT_ANOMALY,
    SUBROOT_NORMAL,
    context_seconds_to_dir,
)


DEFAULT_QA_ROOT = Path("data/audio_haystack/qa_tasks")


def _shard_path(qa_root: Path, ctx_s: int, task: str, split: str) -> Path:
    return qa_root / context_seconds_to_dir(ctx_s) / task / split / "data.parquet"


def _list_jams_events(jam: jams.JAMS) -> list[tuple[int, dict]]:
    ann = jam.search(namespace="scaper")[0]
    out: list[tuple[int, dict]] = []
    for i, obs in enumerate(ann.data):
        v = obs.value or {}
        if v.get("role") != "foreground":
            continue
        out.append((i, v))
    return out


def _print_row(row: dict, audio_root: Path, anomaly_audio_root: Path) -> None:
    subroot = str(row.get("audio_subroot", SUBROOT_NORMAL) or SUBROOT_NORMAL)
    base = anomaly_audio_root if subroot == SUBROOT_ANOMALY else audio_root
    audio_path = (base / row["audio_path"]).resolve()
    jams_path = audio_path.with_name("soundscape.jams")
    text_path = audio_path.with_name("soundscape.txt")

    print("=" * 88)
    print(f"task           : {row['task_type']}")
    print(f"context (s)    : {row['context_length_seconds']}")
    print(f"split          : {row['split']}")
    print(f"audio_subroot  : {subroot}")
    print(f"sample_seed    : {row['sample_seed']}")
    print(f"soundscape_seed: {row['soundscape_seed']}")
    print(f"audio_path     : {audio_path}")
    print(f"jams_path      : {jams_path}")
    print(f"txt_path       : {text_path}")
    print()
    print(f"QUESTION : {row['question']}")
    print(f"ANSWER   : {row['answer']}")
    print(f"ans type : {row['answer_type']}    "
          f"ans value : {row['answer_value']}")
    print(f"target   : label={row['target_label']!r}    "
          f"event_indices={row['target_event_indices']}")
    notes = row.get("notes") or ""
    if notes:
        print(f"notes    : {notes}")
    meta = row.get("metadata") or "{}"
    if meta and meta != "{}":
        print(f"metadata : {meta}")
    print()

    if not jams_path.exists():
        print(f"[warn] missing JAMS at {jams_path}")
        return

    jam = jams.load(str(jams_path))
    events = _list_jams_events(jam)

    indices_raw = row.get("target_event_indices") or "null"
    try:
        target_indices = set(int(i) for i in (json.loads(indices_raw) or []))
    except (TypeError, json.JSONDecodeError):
        target_indices = set()

    print(f"-- Foreground timeline ({len(events)} events) --")
    print(f"  {'idx':>3}  {'start':>10}  {'dur':>6}  {'snr':>6}  label")
    for i, v in events:
        marker = " *" if i in target_indices else "  "
        start = float(v["event_time"])
        dur = float(v["event_duration"])
        snr = float(v.get("snr", 0.0))
        print(
            f"{marker}{i:>3}  {start:>10.3f}  {dur:>6.3f}  {snr:>6.2f}  {v['label']}"
        )

    if target_indices:
        print(f"  (* = target_event_indices: {sorted(target_indices)})")
    print()
    print("Tip: scp the WAV to your local machine to listen, e.g.")
    print(f"  scp <host>:{audio_path} ./")
    print("or use `mpv`/`aplay`/`ffplay` on this host if audio output is available.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa-root", type=Path, default=DEFAULT_QA_ROOT)
    parser.add_argument("--audio-root", type=Path, default=AUDIO_OUTPUT_ROOT)
    parser.add_argument(
        "--anomaly-audio-root", type=Path, default=AUDIO_OUTPUT_ROOT_ANOMALIES
    )
    parser.add_argument("--task", required=True, help="Task name (existence, ...)")
    parser.add_argument("--ctx", type=int, required=True, help="Context seconds (100/900/1800/3600)")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--n", type=int, default=5, help="Number of rows to print.")
    parser.add_argument(
        "--order",
        action="store_true",
        help="Print rows in parquet order (default: random sample).",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=None,
        help="Pick a single row by its sample_seed.",
    )
    parser.add_argument(
        "--target-label",
        default=None,
        help="Filter rows whose target_label matches.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RNG seed for the random row selection (default: 0).",
    )
    args = parser.parse_args()

    shard = _shard_path(args.qa_root, args.ctx, args.task, args.split)
    if not shard.exists():
        print(f"[FAIL] shard not found: {shard}")
        return 1

    rows = pq.read_table(shard).to_pylist()
    if not rows:
        print(f"[FAIL] empty shard: {shard}")
        return 1

    if args.target_label is not None:
        rows = [r for r in rows if r.get("target_label") == args.target_label]
        if not rows:
            print(f"[FAIL] no rows for target_label={args.target_label!r}")
            return 1

    if args.sample_seed is not None:
        match = [r for r in rows if int(r["sample_seed"]) == int(args.sample_seed)]
        if not match:
            print(f"[FAIL] no row with sample_seed={args.sample_seed}")
            return 1
        rows = match
    elif not args.order:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(rows), size=min(args.n, len(rows)), replace=False)
        rows = [rows[int(i)] for i in idx]
    else:
        rows = rows[: max(0, args.n)]

    for row in rows:
        _print_row(row, args.audio_root, args.anomaly_audio_root)

    return 0


if __name__ == "__main__":
    sys.exit(main())
