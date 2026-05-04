#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""
Fix ordering task template mismatch in existing parquet files.

Two passes (both idempotent):

Pass 1 — Boolean question fix:
    ~48% of category ordering questions were generated using boolean-style templates
    (e.g. "Did X occur before Y?") but the answer was overridden to an activity name.
    Replaces those with category-style "Which ... first?" questions.

Pass 2 — Answer & question standardization:
    Category templates originally had varied verbose answers ("X came first, followed
    by Y") and open-ended questions ("Describe the sequence of X and Y") that don't
    elicit a single-label response. Standardizes all category answers to just
    "{first_activity}." and replaces open-ended questions with direct ones.

Usage:
    .venv/bin/python3 scripts/data/fix_ordering_questions.py --dry-run
    .venv/bin/python3 scripts/data/fix_ordering_questions.py --backup
    .venv/bin/python3 scripts/data/fix_ordering_questions.py
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

# Category templates: question and answer format strings.
# These match the ordering_category templates in prompt_templates.py.
CATEGORY_TEMPLATES = [
    (
        "Which occurred first, {activity_a} or {activity_b}?",
        "{first_activity}.",
    ),
    (
        "Which activity happened earlier: {activity_a} or {activity_b}?",
        "{first_activity}.",
    ),
    (
        "Between {activity_a} and {activity_b}, which came first?",
        "{first_activity}.",
    ),
    (
        "Which of the two activities was detected first: {activity_a} or {activity_b}?",
        "{first_activity}.",
    ),
    (
        "Of {activity_a} and {activity_b}, which preceded the other?",
        "{first_activity}.",
    ),
    (
        "Identify which happened first: {activity_a} or {activity_b}.",
        "{first_activity}.",
    ),
    (
        "Could you determine which occurred first: {activity_a} or {activity_b}?",
        "{first_activity}.",
    ),
    (
        "Which of these two activities was earlier: {activity_a} or {activity_b}?",
        "{first_activity}.",
    ),
    (
        "In this recording, which came first: {activity_a} or {activity_b}?",
        "{first_activity}.",
    ),
    (
        "Looking at the data, which happened first: {activity_a} or {activity_b}?",
        "{first_activity}.",
    ),
]

# Patterns that indicate a boolean-style question
BOOLEAN_PREFIXES = [
    "Did ",
    "Was ",
    "Is it true",
    "Is ",
    "Determine if",
    "Please tell me if",
    "Looking at the data, did",
]


def is_boolean_question(question: str) -> bool:
    """Check if a question uses boolean-style phrasing."""
    return any(question.startswith(prefix) for prefix in BOOLEAN_PREFIXES)


def deterministic_template_index(row_idx: int, original_question: str) -> int:
    """Pick a replacement template deterministically based on row index and original question."""
    key = f"{row_idx}:{original_question}"
    h = hashlib.sha256(key.encode()).hexdigest()
    return int(h, 16) % len(CATEGORY_TEMPLATES)


def _parse_difficulty_config(row) -> dict | None:
    """Parse difficulty_config from a row, returning None if essential keys are missing."""
    dc = row["difficulty_config"]
    if isinstance(dc, str):
        dc = json.loads(dc)
    activity_a = dc.get("activity_a", "")
    activity_b = dc.get("activity_b", "")
    first_activity = dc.get("first_activity", "")
    second_activity = dc.get("second_activity", "")
    if not all([activity_a, activity_b, first_activity, second_activity]):
        return None
    return {
        "activity_a": activity_a,
        "activity_b": activity_b,
        "first_activity": first_activity,
        "second_activity": second_activity,
    }


def _pass1_fix_boolean_questions(df: pd.DataFrame, category_mask, dry_run: bool) -> dict:
    """
    Pass 1: Replace boolean-style questions with category-style questions.

    Idempotent: only matches rows where the question starts with a boolean prefix.
    """
    stats = {"mismatched": 0, "fixed": 0}

    for idx in df.index[category_mask]:
        row = df.loc[idx]
        if not is_boolean_question(row["question"]):
            continue

        stats["mismatched"] += 1

        kwargs = _parse_difficulty_config(row)
        if kwargs is None:
            continue

        tmpl_idx = deterministic_template_index(idx, row["question"])
        q_template, a_template = CATEGORY_TEMPLATES[tmpl_idx]

        if not dry_run:
            df.at[idx, "question"] = q_template.format(**kwargs)
            df.at[idx, "answer"] = a_template.format(**kwargs)

        stats["fixed"] += 1

    return stats


# Questions that don't elicit a single-label answer
OPEN_ENDED_PREFIXES = [
    "In what order did",
    "What is the temporal order of",
    "Describe the sequence of",
    "Establish the order of",
    "I need to know the order of",
]


def _is_open_ended_question(question: str) -> bool:
    """Check if a question uses open-ended phrasing that invites verbose answers."""
    return any(question.startswith(prefix) for prefix in OPEN_ENDED_PREFIXES)


def _pass2_standardize_answers(df: pd.DataFrame, category_mask, dry_run: bool) -> dict:
    """
    Pass 2: Standardize category answers to just the activity label, and replace
    open-ended questions with direct "which ... first?" questions.

    Idempotent: skips rows where answer is already just "{first_activity}."
    and question is not open-ended.
    """
    stats = {"answer_fixed": 0, "question_fixed": 0}

    for idx in df.index[category_mask]:
        row = df.loc[idx]
        kwargs = _parse_difficulty_config(row)
        if kwargs is None:
            continue

        first_activity = kwargs["first_activity"]
        expected_answer = f"{first_activity}."
        needs_answer_fix = row["answer"] != expected_answer
        needs_question_fix = _is_open_ended_question(row["question"])

        if not needs_answer_fix and not needs_question_fix:
            continue

        if needs_answer_fix:
            stats["answer_fixed"] += 1
            if not dry_run:
                df.at[idx, "answer"] = expected_answer

        if needs_question_fix:
            stats["question_fixed"] += 1
            tmpl_idx = deterministic_template_index(idx, row["question"])
            q_template, _ = CATEGORY_TEMPLATES[tmpl_idx]
            if not dry_run:
                df.at[idx, "question"] = q_template.format(**kwargs)

    return stats


def fix_parquet(parquet_path: Path, dry_run: bool = False, backup: bool = False) -> dict:
    """
    Fix mismatched ordering questions in a single parquet file.

    Runs two idempotent passes:
      Pass 1: Replace boolean questions with category questions
      Pass 2: Standardize answers to single label, replace open-ended questions

    Returns statistics dict.
    """
    df = pd.read_parquet(parquet_path)
    stats = {
        "path": str(parquet_path),
        "total_rows": len(df),
        "category_rows": 0,
        "pass1_mismatched": 0,
        "pass1_fixed": 0,
        "pass2_answer_fixed": 0,
        "pass2_question_fixed": 0,
    }

    if "answer_type" not in df.columns:
        return stats

    category_mask = df["answer_type"] == "category"
    stats["category_rows"] = int(category_mask.sum())

    if stats["category_rows"] == 0:
        return stats

    # Pass 1: boolean question -> category question
    p1 = _pass1_fix_boolean_questions(df, category_mask, dry_run)
    stats["pass1_mismatched"] = p1["mismatched"]
    stats["pass1_fixed"] = p1["fixed"]

    # Pass 2: standardize answers + replace open-ended questions
    p2 = _pass2_standardize_answers(df, category_mask, dry_run)
    stats["pass2_answer_fixed"] = p2["answer_fixed"]
    stats["pass2_question_fixed"] = p2["question_fixed"]

    total_changes = p1["fixed"] + p2["answer_fixed"] + p2["question_fixed"]

    if not dry_run and total_changes > 0:
        if backup:
            backup_path = parquet_path.with_suffix(".parquet.bak")
            shutil.copy2(parquet_path, backup_path)

        df.to_parquet(parquet_path, index=False)

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Fix ordering task template mismatch in parquet files"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview changes without modifying files",
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="Create .bak copies before modifying files",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Root data directory (default: data/)",
    )

    args = parser.parse_args()

    # Find all ordering parquet files
    parquet_files = sorted(args.data_dir.glob("**/ordering/*/data.parquet"))

    if not parquet_files:
        print(f"No ordering parquet files found under {args.data_dir}")
        return

    print(f"Found {len(parquet_files)} ordering parquet files")
    if args.dry_run:
        print("DRY RUN — no files will be modified\n")

    total_stats = {
        "total_rows": 0, "category_rows": 0,
        "pass1_mismatched": 0, "pass1_fixed": 0,
        "pass2_answer_fixed": 0, "pass2_question_fixed": 0,
    }

    for pf in parquet_files:
        stats = fix_parquet(pf, dry_run=args.dry_run, backup=args.backup)
        for key in total_stats:
            total_stats[key] += stats[key]

        has_changes = (stats["pass1_mismatched"] + stats["pass2_answer_fixed"]
                       + stats["pass2_question_fixed"]) > 0
        if has_changes:
            action = "would fix" if args.dry_run else "fixed"
            parts = []
            if stats["pass1_mismatched"]:
                parts.append(f"P1: {action} {stats['pass1_fixed']}/{stats['pass1_mismatched']} boolean->category")
            if stats["pass2_answer_fixed"]:
                parts.append(f"P2-ans: {action} {stats['pass2_answer_fixed']} verbose->label")
            if stats["pass2_question_fixed"]:
                parts.append(f"P2-q: {action} {stats['pass2_question_fixed']} open-ended->direct")
            print(f"  {stats['path']}: {', '.join(parts)}")

    suffix = " (DRY RUN)" if args.dry_run else ""
    print(f"\n=== Summary{suffix} ===")
    print(f"  Total rows scanned: {total_stats['total_rows']}")
    print(f"  Category rows: {total_stats['category_rows']}")
    print(f"  Pass 1 — boolean questions replaced: {total_stats['pass1_fixed']}")
    print(f"  Pass 2 — answers standardized to label: {total_stats['pass2_answer_fixed']}")
    print(f"  Pass 2 — open-ended questions replaced: {total_stats['pass2_question_fixed']}")


if __name__ == "__main__":
    main()
