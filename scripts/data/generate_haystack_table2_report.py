#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Generate TS-Haystack-style Task x Context report matrices.

This script aggregates evaluation outputs produced by scripts/evaluate.py and
renders a paper-style matrix similar to Table 2 in TS-Haystack:

- Rows: task types
- Columns: context lengths
- Cell values: accuracy (%)
- Extra: random baseline column and macro-average row

Input supports either:
- JSON output from scripts/evaluate.py (contains an "outputs" list)
- JSONL output stream file (outputs.jsonl)

Examples:
    python scripts/data/generate_haystack_table2_report.py \
      --inputs ltaf=results/eval/ltaf_eval/eval_test.json

    python scripts/data/generate_haystack_table2_report.py \
      --inputs baseline_a=results/eval/a/eval_test.json baseline_b=results/eval/b/eval_test.json \
      --markdown-out results/eval_reports/ltaf_table2.md \
      --json-out results/eval_reports/ltaf_table2.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


TASK_ORDER = [
    "localization",
    "counting",
    "existence",
    "ordering",
    "state_query",
    "antecedent",
    "comparison",
    "multi_hop",
    "anomaly_detection",
    "anomaly_localization",
]

TASK_DISPLAY = {
    "localization": "Localization",
    "counting": "Counting",
    "existence": "Existence",
    "ordering": "Ordering",
    "state_query": "State Query",
    "antecedent": "Antecedent",
    "comparison": "Comparison",
    "multi_hop": "Multi-Hop",
    "anomaly_detection": "Anomaly Det.",
    "anomaly_localization": "Anomaly Loc.",
}

RANDOM_BASELINES = {
    "existence": 0.50,
    "localization": 0.015,
    "counting": 0.20,
    "ordering": 0.50,
    "state_query": 0.10,
    "antecedent": 0.10,
    "comparison": 0.015,
    "multi_hop": 0.015,
    "anomaly_detection": 0.52,
    "anomaly_localization": 0.0075,
}

PAPER_CONTEXTS_SECONDS = [2.56, 10.0, 100.0, 900.0, 3600.0, 7200.0]


@dataclass
class EvalFileData:
    label: str
    path: Path
    outputs: list[dict[str, Any]]
    metadata: dict[str, Any]


def _parse_named_input(raw: str) -> tuple[str, Path]:
    if "=" in raw:
        label, path_str = raw.split("=", 1)
        label = label.strip()
        path = Path(path_str.strip())
        if label:
            return label, path

    path = Path(raw)
    default_label = path.parent.name if path.parent.name else path.stem
    return default_label, path


def _load_eval_outputs(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            outputs = [json.loads(line) for line in f if line.strip()]
        return outputs, {"source_format": "jsonl"}

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    outputs = data.get("outputs", [])
    if not isinstance(outputs, list):
        raise ValueError(f"Expected 'outputs' list in {path}")

    meta = {
        "source_format": "json",
        "split": data.get("split"),
        "config": data.get("config"),
        "samples_evaluated": data.get("samples_evaluated"),
        "checkpoint": data.get("checkpoint"),
    }
    return outputs, meta


def _resolve_single_context_from_config(config_path: str | None) -> float | None:
    if not config_path:
        return None

    candidates = [Path(config_path)]
    if not Path(config_path).is_absolute():
        candidates.append(Path.cwd() / config_path)

    cfg_path = next((p for p in candidates if p.exists()), None)
    if cfg_path is None:
        return None

    try:
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        return None

    ctx = (
        cfg.get("dataset", {})
        .get("extra_kwargs", {})
        .get("context_lengths_seconds", [])
    )
    if not isinstance(ctx, list) or len(ctx) != 1:
        return None

    try:
        if isinstance(ctx[0], str) and ctx[0].lower() == "all":
            return None
        return float(ctx[0])
    except (TypeError, ValueError):
        return None


def _snap_context_seconds(value: float, targets: list[float]) -> float:
    best = value
    best_diff = float("inf")
    for t in targets:
        diff = abs(value - t)
        tol = max(0.03, 0.01 * max(1.0, t))
        if diff <= tol and diff < best_diff:
            best = t
            best_diff = diff
    return best


def _context_label(seconds: float) -> str:
    if abs(seconds - 2.56) < 1e-6:
        return "2.56s"
    if abs(seconds - 10.0) < 1e-6:
        return "10s"
    if abs(seconds - 100.0) < 1e-6:
        return "100s"
    if abs(seconds - 900.0) < 1e-6:
        return "15min"
    if abs(seconds - 3600.0) < 1e-6:
        return "1h"
    if abs(seconds - 7200.0) < 1e-6:
        return "2h"

    if seconds < 60.0:
        return f"{seconds:g}s"
    if seconds < 3600.0:
        return f"{seconds / 60.0:g}min"
    return f"{seconds / 3600.0:g}h"


def _format_cell(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.1f}"


def _format_random_baseline(task: str) -> str:
    baseline = RANDOM_BASELINES.get(task)
    if baseline is None:
        return "-"
    return f"{baseline * 100.0:.1f}"


def _aggregate_table(
    eval_data: EvalFileData,
    contexts: list[float],
    default_source_hz: int,
) -> dict[str, Any]:
    stats: dict[str, dict[float, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))

    inferred_single_context = _resolve_single_context_from_config(eval_data.metadata.get("config"))
    unknown_task_count = 0
    unresolved_context_count = 0

    for out in eval_data.outputs:
        task = str(out.get("task_type") or out.get("category") or "").strip()
        if task not in TASK_DISPLAY:
            unknown_task_count += 1
            continue

        context_seconds = None
        if "context_length_seconds" in out:
            try:
                context_seconds = float(out["context_length_seconds"])
            except (TypeError, ValueError):
                context_seconds = None

        if context_seconds is None and "context_seconds" in out:
            try:
                context_seconds = float(out["context_seconds"])
            except (TypeError, ValueError):
                context_seconds = None

        if context_seconds is None and "context_length_samples" in out:
            try:
                source_hz = int(out.get("source_hz", default_source_hz))
                context_seconds = float(out["context_length_samples"]) / float(source_hz)
            except (TypeError, ValueError, ZeroDivisionError):
                context_seconds = None

        if context_seconds is None:
            context_seconds = inferred_single_context

        if context_seconds is None:
            unresolved_context_count += 1
            continue

        snapped_context = _snap_context_seconds(context_seconds, contexts)
        correct = bool(out.get("correct", False))

        stats[task][snapped_context][1] += 1
        if correct:
            stats[task][snapped_context][0] += 1

    matrix: dict[str, dict[float, float | None]] = {}
    support: dict[str, dict[float, int]] = {}
    for task in TASK_ORDER:
        matrix[task] = {}
        support[task] = {}
        for ctx in contexts:
            correct, total = stats[task][ctx]
            support[task][ctx] = total
            matrix[task][ctx] = (100.0 * correct / total) if total > 0 else None

    avg_by_context: dict[float, float | None] = {}
    for ctx in contexts:
        vals = [matrix[t][ctx] for t in TASK_ORDER if matrix[t][ctx] is not None]
        avg_by_context[ctx] = (sum(vals) / len(vals)) if vals else None

    random_avg = 100.0 * sum(RANDOM_BASELINES[t] for t in TASK_ORDER) / len(TASK_ORDER)

    return {
        "label": eval_data.label,
        "path": str(eval_data.path),
        "metadata": eval_data.metadata,
        "matrix": matrix,
        "support": support,
        "avg_by_context": avg_by_context,
        "random_avg": random_avg,
        "unknown_task_count": unknown_task_count,
        "unresolved_context_count": unresolved_context_count,
        "rows_processed": len(eval_data.outputs),
    }


def _render_markdown(report: dict[str, Any], contexts: list[float]) -> str:
    lines: list[str] = []
    lines.append(f"## {report['label']}")
    lines.append("")
    lines.append(f"- Input: {report['path']}")
    if report["metadata"].get("split"):
        lines.append(f"- Split: {report['metadata']['split']}")
    if report["metadata"].get("checkpoint"):
        lines.append(f"- Checkpoint: {report['metadata']['checkpoint']}")
    lines.append(f"- Rows processed: {report['rows_processed']}")
    if report["unknown_task_count"] > 0:
        lines.append(f"- Skipped rows with unknown task_type: {report['unknown_task_count']}")
    if report["unresolved_context_count"] > 0:
        lines.append(f"- Rows missing resolvable context length: {report['unresolved_context_count']}")
    lines.append("")

    header = ["Task", "Rand %"] + [_context_label(c) for c in contexts]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---", "---:"] + ["---:" for _ in contexts]) + " |")

    for task in TASK_ORDER:
        row = [
            TASK_DISPLAY[task],
            _format_random_baseline(task),
        ]
        for ctx in contexts:
            row.append(_format_cell(report["matrix"][task][ctx]))
        lines.append("| " + " | ".join(row) + " |")

    avg_row = ["Average", f"{report['random_avg']:.1f}"]
    for ctx in contexts:
        avg_row.append(_format_cell(report["avg_by_context"][ctx]))
    lines.append("| " + " | ".join(avg_row) + " |")
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper-style Task x Context matrices from eval outputs")
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Input eval files. Use label=path to set a custom model label.",
    )
    parser.add_argument(
        "--contexts-seconds",
        nargs="+",
        type=float,
        default=PAPER_CONTEXTS_SECONDS,
        help="Ordered context columns in seconds (default matches TS-Haystack Table 2).",
    )
    parser.add_argument(
        "--default-source-hz",
        type=int,
        default=100,
        help="Fallback sampling rate used when source_hz is missing (default: 100).",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional output path for markdown report.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path for machine-readable JSON report.",
    )
    args = parser.parse_args()

    contexts = [float(c) for c in args.contexts_seconds]

    eval_files: list[EvalFileData] = []
    for raw in args.inputs:
        label, path = _parse_named_input(raw)
        outputs, meta = _load_eval_outputs(path)
        eval_files.append(EvalFileData(label=label, path=path, outputs=outputs, metadata=meta))

    reports = [
        _aggregate_table(ef, contexts=contexts, default_source_hz=args.default_source_hz)
        for ef in eval_files
    ]

    markdown_chunks = ["# Haystack Table-2 Style Report", ""]
    for report in reports:
        markdown_chunks.append(_render_markdown(report, contexts))

    markdown_text = "\n".join(markdown_chunks)
    print(markdown_text)

    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown_text, encoding="utf-8")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "contexts_seconds": contexts,
            "reports": reports,
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
