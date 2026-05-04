#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Spot-check Audio-Haystack QA shards against the original JAMS files.

Runs four passes:

1. Answer round-trip: per (ctx, task, split), pick N random rows, re-derive
   the answer from the JAMS, assert equality to ``answer_value``.
2. Cross-split source-clip leakage (foreground only).
3. Per-(task, split) target-class histogram tolerance check.
4. Audio decode smoke: pick rows per ctx, decode the WAV, assert
   ``len(audio) == ctx_s * 16000``.

Exits non-zero on the first hard failure.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import jams
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from src.datasets.audio_haystack.loader import (
    AUDIO_OUTPUT_ROOT,
    AUDIO_OUTPUT_ROOT_ANOMALIES,
    DIR_TO_CONTEXT,
    SOURCE_HZ,
    SUBROOT_ANOMALY,
    SUBROOT_NORMAL,
    soundscape_dir,
)


DEFAULT_QA_ROOT = Path("data/audio_haystack/qa_tasks")
FOLD_RE = re.compile(r"^f(\d+)_")
ALLOWED_FOLDS = {
    "train": set(range(1, 9)),
    "val": {9},
    "test": {10},
}


def _walk_shards(qa_root: Path):
    if not qa_root.exists():
        return
    for ctx_dir in sorted(qa_root.iterdir()):
        if not ctx_dir.is_dir() or ctx_dir.name not in DIR_TO_CONTEXT:
            continue
        ctx_s = DIR_TO_CONTEXT[ctx_dir.name]
        for task_dir in sorted(ctx_dir.iterdir()):
            if not task_dir.is_dir():
                continue
            for split_dir in sorted(task_dir.iterdir()):
                shard = split_dir / "data.parquet"
                if not shard.exists():
                    continue
                yield ctx_s, ctx_dir.name, task_dir.name, split_dir.name, shard


def _resolve_audio_root(row: dict, audio_root: Path, anomaly_root: Path) -> Path:
    subroot = str(row.get("audio_subroot", SUBROOT_NORMAL) or SUBROOT_NORMAL)
    return anomaly_root if subroot == SUBROOT_ANOMALY else audio_root


def _load_jams(row: dict, audio_root: Path, anomaly_root: Path) -> jams.JAMS:
    base = _resolve_audio_root(row, audio_root, anomaly_root)
    p = base / row["audio_path"]
    return jams.load(str(p.with_name("soundscape.jams")))


def _events_by_jams_index(jam: jams.JAMS) -> dict[int, dict]:
    ann = jam.search(namespace="scaper")[0]
    out: dict[int, dict] = {}
    for i, obs in enumerate(ann.data):
        val = obs.value or {}
        if val.get("role") != "foreground":
            continue
        out[i] = val
    return out


def _sandbox_anomalies(jam: jams.JAMS) -> list[dict]:
    ann = jam.search(namespace="scaper")[0]
    sandbox = ann.sandbox
    if "audio_haystack" not in sandbox.keys():
        return []
    return list(sandbox["audio_haystack"].get("anomalies") or [])


def _emitted_labels(jam: jams.JAMS) -> list[str]:
    ann = jam.search(namespace="scaper")[0]
    sandbox = ann.sandbox
    if "audio_haystack" in sandbox.keys():
        ah = sandbox["audio_haystack"]
        return list(ah.get("emitted_labels", []))
    return sorted({(obs.value or {}).get("label") for obs in ann.data
                   if (obs.value or {}).get("role") == "foreground"})


def _excluded_classes(jam: jams.JAMS) -> list[str]:
    ann = jam.search(namespace="scaper")[0]
    sandbox = ann.sandbox
    if "audio_haystack" in sandbox.keys():
        return list(sandbox["audio_haystack"].get("excluded_classes", []))
    return []


def _verify_answer(row: dict, jam: jams.JAMS) -> tuple[bool, str | None]:
    """Return (ok, reason). ``reason`` is non-empty iff verification fails."""
    task = row["task_type"]
    expected = str(row.get("answer_value") or "")
    target_label = row.get("target_label") or None
    indices_raw = row.get("target_event_indices") or "null"
    try:
        indices = json.loads(indices_raw)
    except json.JSONDecodeError:
        indices = None

    fg = _events_by_jams_index(jam)
    emitted = set(_emitted_labels(jam))
    excluded = set(_excluded_classes(jam))

    if task == "existence":
        if expected == "true":
            return target_label in emitted, None if target_label in emitted else (
                f"existence positive but {target_label} not in emitted"
            )
        if expected == "false":
            return target_label in excluded, None if target_label in excluded else (
                f"existence negative but {target_label} not in excluded_classes"
            )
        return False, f"unknown existence answer_value: {expected!r}"

    if task == "counting":
        actual = sum(1 for v in fg.values() if v.get("label") == target_label)
        return str(actual) == expected, (
            None if str(actual) == expected else f"counting: jams={actual}, parquet={expected}"
        )

    if task == "localization":
        if not indices or len(indices) != 1:
            return False, "localization expects exactly one target index"
        ev = fg.get(int(indices[0]))
        if ev is None:
            return False, f"localization: missing event {indices[0]}"
        start = float(ev["event_time"])
        end = start + float(ev["event_duration"])
        from src.datasets.audio_haystack.tasks.base_task import _format_time_range
        derived = _format_time_range(start, end)
        return derived == expected, (
            None if derived == expected else f"localization range mismatch: {derived} vs {expected}"
        )

    if task == "ordering":
        if not indices or len(indices) != 2:
            return False, "ordering expects two indices"
        a = fg.get(int(indices[0]))
        b = fg.get(int(indices[1]))
        if a is None or b is None:
            return False, "ordering: missing referenced event"
        derived = "true" if float(a["event_time"]) < float(b["event_time"]) else "false"
        return derived == expected, (
            None if derived == expected else f"ordering mismatch: {derived} vs {expected}"
        )

    if task == "comparison":
        if not indices or len(indices) != 2:
            return False, "comparison expects two indices"
        a = fg.get(int(indices[0]))
        b = fg.get(int(indices[1]))
        if a is None or b is None:
            return False, "comparison: missing referenced event"
        winner = a if float(a["event_duration"]) > float(b["event_duration"]) else b
        derived = winner["label"]
        return derived == expected, (
            None if derived == expected else f"comparison mismatch: {derived} vs {expected}"
        )

    if task == "multi_hop":
        labels_count = Counter(v["label"] for v in fg.values())
        top_count = max(labels_count.values()) if labels_count else 0
        winners = [lab for lab, c in labels_count.items() if c == top_count]
        if len(winners) != 1:
            return False, f"multi_hop tied at parquet write: {winners}"
        derived = f"{winners[0]}|{top_count}"
        return derived == expected, (
            None if derived == expected else f"multi_hop mismatch: {derived} vs {expected}"
        )

    # antecedent / state_query are RNG-driven, harder to round-trip without
    # the original timestamp. Assert weak invariants instead.
    if task == "antecedent":
        if expected == "background":
            return True, None
        # answer should be a label that appears in the soundscape (or background).
        labels = {v["label"] for v in fg.values()}
        return expected in labels, (
            None if expected in labels else f"antecedent label not in soundscape: {expected}"
        )

    if task == "state_query":
        if expected == "background":
            return True, None
        labels = {v["label"] for v in fg.values()}
        return expected in labels, (
            None if expected in labels else f"state_query label not in soundscape: {expected}"
        )

    if task == "anomaly_detection":
        anomalies = _sandbox_anomalies(jam)
        has_anom = len(anomalies) > 0
        derived = "true" if has_anom else "false"
        return derived == expected, (
            None if derived == expected
            else f"anomaly_detection mismatch: jams_has_anomaly={has_anom}, parquet={expected}"
        )

    if task == "anomaly_localization":
        anomalies = _sandbox_anomalies(jam)
        if not anomalies:
            return False, "anomaly_localization: no anomaly in JAMS sandbox"
        ev = anomalies[0]
        from src.datasets.audio_haystack.tasks.base_task import _format_time_range
        derived = _format_time_range(
            float(ev["event_time"]),
            float(ev["event_time"]) + float(ev["event_duration"]),
        )
        return derived == expected, (
            None if derived == expected
            else f"anomaly_localization range mismatch: {derived} vs {expected}"
        )

    return False, f"unknown task: {task}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa-root", type=Path, default=DEFAULT_QA_ROOT)
    parser.add_argument("--audio-root", type=Path, default=AUDIO_OUTPUT_ROOT)
    parser.add_argument(
        "--anomaly-audio-root", type=Path, default=AUDIO_OUTPUT_ROOT_ANOMALIES
    )
    parser.add_argument("--rows-per-shard", type=int, default=20)
    parser.add_argument("--decode-rows-per-ctx", type=int, default=5)
    parser.add_argument("--class-balance-tol", type=float, default=0.40)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    failures: list[str] = []
    shards = list(_walk_shards(args.qa_root))
    if not shards:
        print(f"[FAIL] no parquet shards under {args.qa_root}")
        return 1

    print(f"[info] scanning {len(shards)} shards under {args.qa_root}")

    # ------------------------------------------------------------------
    # 1. Answer round-trip
    # ------------------------------------------------------------------
    leakage: dict[str, set[str]] = defaultdict(set)
    fold_violations: list[tuple[str, str, int]] = []
    class_hist: dict[tuple[str, str], Counter] = defaultdict(Counter)
    decode_targets: dict[int, list[dict]] = defaultdict(list)

    for ctx_s, ctx_name, task, split, shard in shards:
        tbl = pq.read_table(shard)
        n_rows = tbl.num_rows
        if n_rows == 0:
            continue
        sample_idx = rng.choice(n_rows, size=min(args.rows_per_shard, n_rows), replace=False)
        rows_df = tbl.slice(0, n_rows).to_pylist()

        for i in sample_idx:
            row = rows_df[int(i)]
            try:
                jam = _load_jams(row, args.audio_root, args.anomaly_audio_root)
            except FileNotFoundError as e:
                failures.append(f"[{ctx_name}/{task}/{split}] missing JAMS: {e}")
                continue
            ok, reason = _verify_answer(row, jam)
            if not ok:
                failures.append(f"[{ctx_name}/{task}/{split}] {reason}")

        # Class balance + leakage scan use all rows in shard (cheap).
        # Anomaly source clips use ESC-50's fold→split mapping, not
        # UrbanSound8K's, so they're audited separately by
        # scripts/data/audio_haystack/check_no_leakage.py and skipped here.
        for row in rows_df:
            tgt = row.get("target_label") or ""
            if tgt:
                class_hist[(task, split)][tgt] += 1
            try:
                jam = _load_jams(row, args.audio_root, args.anomaly_audio_root)
            except FileNotFoundError:
                continue
            anom_sources = {
                str(a.get("source_file", ""))
                for a in _sandbox_anomalies(jam)
            }
            for v in _events_by_jams_index(jam).values():
                src_full = str(v["source_file"])
                if src_full in anom_sources:
                    continue
                src = Path(src_full).name
                leakage[split].add(src)
                m = FOLD_RE.match(src)
                if m is None:
                    fold_violations.append((split, src, -1))
                else:
                    fold = int(m.group(1))
                    if fold not in ALLOWED_FOLDS.get(split, set()):
                        fold_violations.append((split, src, fold))

        if len(decode_targets[ctx_s]) < args.decode_rows_per_ctx and rows_df:
            decode_targets[ctx_s].append(rows_df[0])

    # ------------------------------------------------------------------
    # 2. Leakage check
    # ------------------------------------------------------------------
    splits = sorted(leakage.keys())
    print("\n[info] cross-split source-clip overlap (foreground only):")
    for s in splits:
        print(f"  {s}: {len(leakage[s])} unique clips")
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            shared = leakage[a] & leakage[b]
            print(f"  {a} ∩ {b}: {len(shared)}")
            if shared:
                failures.append(f"leakage: {a} ↔ {b} shared {len(shared)} clips")

    if fold_violations:
        for split, fname, fold in fold_violations[:5]:
            print(f"  fold-violation in {split}: {fname} (fold={fold})")
        failures.append(f"{len(fold_violations)} fold violations")

    # ------------------------------------------------------------------
    # 3. Class balance
    # ------------------------------------------------------------------
    print("\n[info] per-(task,split) target-class balance (max-deviation from uniform):")
    for (task, split), hist in sorted(class_hist.items()):
        if not hist:
            continue
        total = sum(hist.values())
        n_classes = len(hist)
        expected = total / n_classes
        max_dev = max(abs(c - expected) / expected for c in hist.values())
        flag = "OK"
        if max_dev > args.class_balance_tol:
            flag = "WARN"
        print(f"  {task:14}/{split:6}  classes={n_classes:2d} total={total:5d} max_dev={max_dev:.2f} {flag}")

    # ------------------------------------------------------------------
    # 4. Audio decode
    # ------------------------------------------------------------------
    print("\n[info] audio decode probe:")
    for ctx_s, rows in sorted(decode_targets.items()):
        for row in rows:
            wav_path = (
                _resolve_audio_root(row, args.audio_root, args.anomaly_audio_root)
                / row["audio_path"]
            )
            audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
            expected_len = int(ctx_s) * SOURCE_HZ
            ok = sr == SOURCE_HZ and audio.shape[0] == expected_len and audio.ndim == 1
            print(f"  ctx={ctx_s}s  {wav_path.name}  shape={audio.shape}  sr={sr}  {'OK' if ok else 'FAIL'}")
            if not ok:
                failures.append(f"decode {wav_path}: shape={audio.shape}, sr={sr}, expected_len={expected_len}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    if failures:
        print(f"\n[FAIL] {len(failures)} verification issue(s):")
        for f in failures[:25]:
            print(f"  - {f}")
        return 1

    print("\n[PASS] verification clean.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
