#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-4.0
"""
Benchmark LLMs on Audio-Haystack using the trained AudioASTClassifier as a
pre-pass context provider + agentic tool back-end.

For every QA sample we:

    1. Load the soundscape's raw waveform (or just the JAMS for oracle mode).
    2. Run the AudioASTClassifier on a fixed-length grid (default 1 s
       non-overlapping chunks) — produces a per-chunk timeline of
       ``(start_s, end_s, label, conf)``. We compress adjacent same-label
       chunks into bouts for compact prompt rendering. In ``oracle`` mode we
       skip the classifier and read the JAMS events directly.
    3. Format the timeline as a short text block and inject it into the user
       prompt before the LLM sees the question.
    4. Hand the LLM a ``classify_audio`` tool that filters the cached chunk
       predictions to a sub-range; the LLM can drill into specific spans
       without re-running inference.
    5. Score the LLM's final answer against the parquet GT and (in real mode)
       record per-sample classifier vs JAMS-GT metrics so we can separate
       "did the classifier get it right" from "did the LLM use it right".

Usage:
    # Real classifier pre-pass
    python3 scripts/eval/benchmark_gpt_audio_prepass.py \\
        --classifier-checkpoint results/audio_classifier/best_classifier.pt \\
        --context-lengths 100 --tasks existence --max-samples 5 --max-workers 1

    # Ground-truth (oracle) pre-pass — no classifier needed
    python3 scripts/eval/benchmark_gpt_audio_prepass.py \\
        --classifier-mode oracle \\
        --context-lengths 100 900 --tasks all --split test
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Optional

import jams
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm.auto import tqdm

from scripts.eval.benchmark_gpt import (  # type: ignore
    AnthropicProvider,
    ModelResponse,
    OpenAIProvider,
    ToolCallResponse,
    get_max_query_seconds,
    get_tool_rounds,
)
from src.datasets.audio_haystack.loader import (
    AUDIO_OUTPUT_ROOT,
    AUDIO_OUTPUT_ROOT_ANOMALIES,
    CLASS_NAMES,
    SOURCE_HZ,
    SUBROOT_ANOMALY,
    SUBROOT_NORMAL,
    read_audio_haystack_sandbox,
)
from src.datasets.audio_haystack.qa_loader import DEFAULT_QA_ROOT
from src.datasets.audio_haystack.loader import context_seconds_to_dir
from src.datasets.ts_haystack.utils.answer_evaluation import (
    evaluate_answer,
    extract_final_answer,
)
from src.models.ts_llm.audio_classifier import (
    ANOMALY_CLASS_NAMES,
    AUDIO_CLASS_NAMES,
    BACKGROUND_CLASS,
    AudioASTClassifier,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_OUTPUT_DIR = Path("results") / "gpt_audio_prepass_benchmark"
DEFAULT_CHUNK_SEC = 1.0

# Vocabularies for the prompt + scoring split.
FOREGROUND_CLASSES = list(CLASS_NAMES)  # 9 UrbanSound classes
ANOMALY_LABELS = sorted(ANOMALY_CLASS_NAMES)  # ["crying_baby", "glass_breaking"]

ALL_CONTEXT_LENGTHS = (100, 900, 1800, 3600)
ALL_TASKS = (
    "anomaly_detection",
    "anomaly_localization",
    "antecedent",
    "comparison",
    "counting",
    "existence",
    "localization",
    "multi_hop",
    "ordering",
    "state_query",
)


# ---------------------------------------------------------------------------
# Time helpers — HH:MM:SS.mmm soundscape-relative timestamps
# ---------------------------------------------------------------------------

_TS_RE = re.compile(r"^\s*(\d{1,2}):(\d{2}):(\d{2})(?:\.(\d{1,3}))?\s*$")


def _format_ts(seconds: float) -> str:
    s = max(0.0, float(seconds))
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec_int = int(s % 60)
    ms = int(round((s - int(s)) * 1000))
    if ms == 1000:
        ms = 0
        sec_int += 1
    return f"{h:02d}:{m:02d}:{sec_int:02d}.{ms:03d}"


def _parse_ts(ts: str) -> float:
    m = _TS_RE.match(ts or "")
    if not m:
        raise ValueError(f"unparsable timestamp: {ts!r}")
    h, mn, sec = int(m.group(1)), int(m.group(2)), int(m.group(3))
    ms = int((m.group(4) or "0").ljust(3, "0")[:3])
    return h * 3600 + mn * 60 + sec + ms / 1000.0


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_FG_VOCAB_STR = ", ".join(c.replace("_", " ") for c in FOREGROUND_CLASSES)
_ANOMALY_VOCAB_STR = ", ".join(c.replace("_", " ") for c in ANOMALY_LABELS)


def _display_label(label: str) -> str:
    """Underscore JAMS / classifier labels → space-form canonical (matches
    the GT vocabulary the dataset emits after the synonym dedup, e.g.
    ``car_horn`` → ``car horn``)."""
    if not isinstance(label, str):
        return str(label)
    return label.replace("_", " ")


def get_system_prompt() -> str:
    return (
        f"You are an expert urban sound analyst. You are given a long-context "
        f"urban audio recording sampled at {SOURCE_HZ} Hz (mono).\n\n"
        f"Possible foreground sound events: {_FG_VOCAB_STR}.\n"
        f"Possible anomaly (out-of-vocabulary) events: {_ANOMALY_VOCAB_STR}.\n"
        f"All other times the recording contains only the residential-area "
        f"background loop ('{BACKGROUND_CLASS}')."
    )


_INSTRUCTIONS_TAIL = (
    "- After consulting the classifier context and (optionally) tool results, "
    "provide your final answer prefixed with \"Answer: \".\n"
    "- For boolean questions answer \"Yes\" or \"No\". For counting answer "
    "with just the number. For category answers use the exact class name "
    "(e.g. 'dog bark', 'children playing', 'engine idling') — 'background' "
    "is never a valid category answer. "
    "For time-based answers provide a range: \"HH:MM:SS.mmm to HH:MM:SS.mmm\".\n"
    f"- Anomaly classes (out-of-vocabulary for the urban-sound vocabulary): "
    f"{', '.join(_display_label(c) for c in ANOMALY_LABELS)}."
)


def get_instructions(
    recording_duration_sec: float,
    tool_names: list[str],
    classifier_mode: str = "real",
) -> str:
    if classifier_mode == "oracle":
        head = (
            "Instructions:\n"
            "- A ground-truth event timeline of the full recording is provided "
            "below (foreground + anomaly events with exact timestamps).\n"
            "- Use the provided timeline directly to answer the question; the "
            "labels and times are authoritative.\n"
        )
        return f"{head}{_INSTRUCTIONS_TAIL}"
    tool_list = " and ".join(f"`{n}`" for n in tool_names)
    head = (
        "Instructions:\n"
        "- A pre-computed classifier timeline of the full recording is provided "
        "below. Consult it first.\n"
        f"- You may also call {tool_list} on any sub-range for finer chunk-level "
        f"predictions; the tool returns the same pre-computed predictions "
        f"filtered to that range.\n"
        f"- Classifier predictions may be wrong — cross-check against the "
        f"question and prefer evidence from multiple chunks when possible.\n"
    )
    max_q = get_max_query_seconds(recording_duration_sec)
    strategy = (
        f"- Recording duration: {recording_duration_sec:.0f}s. "
        f"Max tool query length: {max_q:.0f}s.\n"
    )
    return f"{head}{strategy}{_INSTRUCTIONS_TAIL}"


# ---------------------------------------------------------------------------
# Tool schema
# ---------------------------------------------------------------------------

_TOOL_PARAMS = {
    "type": "object",
    "properties": {
        "start_time": {
            "type": "string",
            "description": "Sub-range start in 'HH:MM:SS.mmm' format (recording-relative)",
        },
        "end_time": {
            "type": "string",
            "description": "Sub-range end in 'HH:MM:SS.mmm' format (recording-relative)",
        },
    },
    "required": ["start_time", "end_time"],
    "additionalProperties": False,
}


def get_classify_tool(chunk_sec: float) -> dict:
    return {
        "type": "function",
        "name": "classify_audio",
        "description": (
            f"Return per-chunk audio classifications ({chunk_sec}-second "
            f"non-overlapping windows) inside the given sub-range, as produced "
            f"by the AudioASTClassifier in the pre-pass. Each entry has "
            f"start/end timestamps, top predicted class, and softmax confidence."
        ),
        "parameters": _TOOL_PARAMS,
        "strict": True,
    }


# ---------------------------------------------------------------------------
# Classifier loading — thread-safe inference
# ---------------------------------------------------------------------------

_classifier_lock = Lock()
_classifier: Optional[AudioASTClassifier] = None


def load_classifier(checkpoint: str, device: str) -> None:
    global _classifier
    print(f"Loading AudioASTClassifier from {checkpoint} on {device}...")
    _classifier = AudioASTClassifier.load(checkpoint, device=device)
    print(f"  classes ({len(_classifier.class_names)}): {_classifier.class_names}")


# ---------------------------------------------------------------------------
# Audio loading — prefer .npy memmap sidecars
# ---------------------------------------------------------------------------


def _resolve_audio_path(audio_path: str, audio_subroot: str) -> Path:
    base = (AUDIO_OUTPUT_ROOT_ANOMALIES if audio_subroot == SUBROOT_ANOMALY
            else AUDIO_OUTPUT_ROOT)
    return base / Path(audio_path)


def _load_soundscape(audio_path_field: str, audio_subroot_field: str) -> np.ndarray:
    """Read a soundscape as float32 mono via .npy memmap when available."""
    wav_path = _resolve_audio_path(audio_path_field, audio_subroot_field)
    npy_path = wav_path.with_suffix(".npy")
    if npy_path.exists():
        mm = np.load(str(npy_path), mmap_mode="r")
        audio = np.asarray(mm, dtype=np.float32)
    else:
        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if sr != SOURCE_HZ:
            raise ValueError(f"expected {SOURCE_HZ} Hz, got {sr} for {wav_path}")
    if audio.ndim > 1:
        audio = audio.mean(axis=1).astype(np.float32, copy=False)
    return audio


def _resolve_jams_path(audio_path_field: str, audio_subroot_field: str) -> Path:
    return _resolve_audio_path(audio_path_field, audio_subroot_field).with_name(
        "soundscape.jams"
    )


def _load_jams_events(jams_path: Path) -> tuple[list[dict], list[dict]]:
    """Return ``(foreground, anomalies)`` event lists keyed by start_s/end_s/label."""
    j = jams.load(str(jams_path))
    ann = j.search(namespace="scaper")[0]
    fg: list[dict] = []
    for ev in ann.data:
        if ev.value.get("role") != "foreground":
            continue
        t = float(ev.time)
        d = float(ev.duration)
        fg.append({
            "start_s": t,
            "end_s": t + d,
            "label": str(ev.value.get("label")),
        })
    sb = read_audio_haystack_sandbox(j)
    ano: list[dict] = []
    for a in (sb.get("anomalies") or []):
        t = float(a.get("event_time", 0.0))
        d = float(a.get("event_duration", 0.0))
        ano.append({
            "start_s": t,
            "end_s": t + d,
            "label": str(a.get("label")),
        })
    fg.sort(key=lambda e: e["start_s"])
    ano.sort(key=lambda e: e["start_s"])
    return fg, ano


# ---------------------------------------------------------------------------
# Pre-pass — chunk every second of the soundscape
# ---------------------------------------------------------------------------


def _pre_pass_chunks(
    audio: np.ndarray,
    classifier: AudioASTClassifier,
    chunk_sec: float,
    batch_size: int = 64,
) -> list[dict]:
    """Tile the audio into ``chunk_sec`` non-overlapping windows and classify
    each. Returns ``[{start_s, end_s, label, conf}, ...]``.

    Inference is split into mini-batches to bound GPU memory; on OOM we halve
    and retry down to bs=1.
    """
    import torch

    chunk_samples = int(round(chunk_sec * SOURCE_HZ))
    if chunk_samples <= 0 or audio.shape[0] < chunk_samples:
        return []
    n_chunks = audio.shape[0] // chunk_samples
    chunks_arr = np.zeros((n_chunks, chunk_samples), dtype=np.float32)
    for i in range(n_chunks):
        s = i * chunk_samples
        chunks_arr[i] = audio[s:s + chunk_samples]
    waveforms = [chunks_arr[i] for i in range(n_chunks)]

    out: list[dict] = []
    bs = max(1, int(batch_size))
    with _classifier_lock:
        i = 0
        while i < n_chunks:
            j = min(i + bs, n_chunks)
            try:
                labels, confs, _probs = classifier.classify_chunks(
                    waveforms[i:j], batch_size=j - i,
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                continue
            for k, (lbl, c) in enumerate(zip(labels, confs)):
                idx = i + k
                out.append({
                    "start_s": idx * chunk_sec,
                    "end_s": (idx + 1) * chunk_sec,
                    "label": lbl,
                    "conf": float(c),
                })
            i = j
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    return out


def _compress_bouts(chunks: list[dict]) -> list[dict]:
    """Merge adjacent same-label chunks into bouts (mean confidence)."""
    if not chunks:
        return []
    bouts: list[dict] = []
    cur_start = chunks[0]["start_s"]
    cur_end = chunks[0]["end_s"]
    cur_label = chunks[0]["label"]
    confs = [chunks[0]["conf"]]
    for c in chunks[1:]:
        if c["label"] == cur_label and abs(c["start_s"] - cur_end) < 1e-6:
            cur_end = c["end_s"]
            confs.append(c["conf"])
        else:
            bouts.append({
                "start_s": cur_start, "end_s": cur_end, "label": cur_label,
                "conf": float(np.mean(confs)), "n_chunks": len(confs),
            })
            cur_start, cur_end, cur_label, confs = (
                c["start_s"], c["end_s"], c["label"], [c["conf"]],
            )
    bouts.append({
        "start_s": cur_start, "end_s": cur_end, "label": cur_label,
        "conf": float(np.mean(confs)), "n_chunks": len(confs),
    })
    return bouts


def _gt_label_for_chunk(
    chunk_start_s: float,
    chunk_end_s: float,
    fg: list[dict],
    ano: list[dict],
    min_overlap_s: float = 0.25,
) -> str:
    """Mirror the chunk-labeling rule used at training time. Anomalies first."""
    best_lbl = None
    best_ov = min_overlap_s
    for e in ano:
        ov = max(0.0, min(e["end_s"], chunk_end_s) - max(e["start_s"], chunk_start_s))
        if ov > best_ov:
            best_ov, best_lbl = ov, e["label"]
    if best_lbl is not None:
        return best_lbl
    for e in fg:
        ov = max(0.0, min(e["end_s"], chunk_end_s) - max(e["start_s"], chunk_start_s))
        if ov > best_ov:
            best_ov, best_lbl = ov, e["label"]
    return best_lbl if best_lbl is not None else BACKGROUND_CLASS


def run_pre_pass(
    sample: dict,
    chunk_sec: float,
    classifier_mode: str,
    classifier_batch_size: int = 64,
) -> dict:
    """Produce the timeline used for prompting + scoring.

    Real mode:
        chunks: per-chunk classifier predictions with attached GT labels.
        bouts:  compressed adjacent-same-label runs.
        events: oracle JAMS events kept around for context-rendering reuse.

    Oracle mode:
        events: raw JAMS events (foreground + anomaly), no classifier forward.
    """
    audio_path = str(sample["audio_path"])
    audio_subroot = str(sample.get("audio_subroot", SUBROOT_NORMAL) or SUBROOT_NORMAL)

    # JAMS provides the GT for both modes (real uses it for per-chunk metrics;
    # oracle uses it as the timeline rendered to the LLM).
    try:
        fg, ano = _load_jams_events(_resolve_jams_path(audio_path, audio_subroot))
    except Exception:
        fg, ano = [], []

    out: dict = {"events_fg": fg, "events_ano": ano}

    if classifier_mode == "oracle":
        return out

    assert _classifier is not None, "AudioASTClassifier not loaded"
    audio = _load_soundscape(audio_path, audio_subroot)
    chunks = _pre_pass_chunks(audio, _classifier, chunk_sec, batch_size=classifier_batch_size)
    for c in chunks:
        c["gt"] = _gt_label_for_chunk(c["start_s"], c["end_s"], fg, ano)
    out["chunks"] = chunks
    out["bouts"] = _compress_bouts(chunks)
    return out


# ---------------------------------------------------------------------------
# Pre-pass metrics — classifier vs JAMS GT
# ---------------------------------------------------------------------------


def _per_class_f1(preds: list[str], gts: list[str], classes: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for c in classes:
        tp = sum(1 for p, g in zip(preds, gts) if p == c and g == c)
        fp = sum(1 for p, g in zip(preds, gts) if p == c and g != c)
        fn = sum(1 for p, g in zip(preds, gts) if p != c and g == c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        out[c] = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return out


def _confusion(preds: list[str], gts: list[str], classes: list[str]) -> dict:
    m: dict[str, dict[str, int]] = {g: {p: 0 for p in classes} for g in classes}
    for p, g in zip(preds, gts):
        if g in m and p in m[g]:
            m[g][p] += 1
    return m


def compute_pre_pass_metrics(pre_pass: dict, classes: list[str]) -> dict:
    chunks = pre_pass.get("chunks") or []
    if not chunks:
        return {"n_chunks_scored": 0}
    preds = [c["label"] for c in chunks if c.get("gt") is not None]
    gts = [c["gt"] for c in chunks if c.get("gt") is not None]
    if not preds:
        return {"n_chunks_scored": 0, "n_chunks_total": len(chunks)}
    per_class = _per_class_f1(preds, gts, classes)
    return {
        "n_chunks_scored": len(preds),
        "n_chunks_total": len(chunks),
        "accuracy": sum(1 for p, g in zip(preds, gts) if p == g) / len(preds),
        "macro_f1": float(np.mean(list(per_class.values()))),
        "per_class_f1": per_class,
        "support": {c: gts.count(c) for c in classes},
        "confusion": _confusion(preds, gts, classes),
    }


def _aggregate_pre_pass(rows: list[dict], classes: list[str]) -> dict:
    confusion = {g: {p: 0 for p in classes} for g in classes}
    support = {c: 0 for c in classes}
    n_scored = 0
    for r in rows:
        m = r.get("pre_pass_metrics") or {}
        n_scored += int(m.get("n_chunks_scored") or 0)
        for c, v in (m.get("support") or {}).items():
            if c in support:
                support[c] += int(v)
        for g, prow in (m.get("confusion") or {}).items():
            if g not in confusion:
                continue
            for p, v in prow.items():
                if p in confusion[g]:
                    confusion[g][p] += int(v)
    if n_scored == 0:
        return {}
    total = sum(confusion[g][p] for g in classes for p in classes)
    correct = sum(confusion[g][g] for g in classes)
    per_class: dict[str, float] = {}
    f1s = []
    for c in classes:
        tp = confusion[c][c]
        fp = sum(confusion[g][c] for g in classes if g != c)
        fn = sum(confusion[c][p] for p in classes if p != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[c] = f1
        if support[c] > 0:
            f1s.append(f1)
    return {
        "n_chunks_scored": n_scored,
        "accuracy": (correct / total) if total else None,
        "macro_f1": float(np.mean(f1s)) if f1s else None,
        "per_class_f1": per_class,
        "support": support,
        "confusion": confusion,
    }


# ---------------------------------------------------------------------------
# Context-file rendering
# ---------------------------------------------------------------------------


def render_context_file(
    pre_pass: dict,
    duration_sec: float,
    chunk_sec: float,
    classifier_mode: str = "real",
    max_events_listed: int = 2000,
) -> str:
    is_oracle = classifier_mode == "oracle"
    header_label = "Ground-truth" if is_oracle else "Classifier"
    lines: list[str] = [
        f"# {header_label} pre-pass summary "
        f"(window {_format_ts(0.0)} - {_format_ts(duration_sec)})"
    ]

    if is_oracle:
        # Anomalies are also marked as role=foreground in the JAMS, so they
        # appear in events_fg already. Merge with events_ano via a dedup key
        # so each unique (start, end, label) prints exactly once.
        merged: dict[tuple[float, float, str], dict] = {}
        for e in pre_pass.get("events_fg", []):
            key = (round(e["start_s"], 3), round(e["end_s"], 3), e["label"])
            merged.setdefault(key, e)
        for e in pre_pass.get("events_ano", []):
            key = (round(e["start_s"], 3), round(e["end_s"], 3), e["label"])
            merged.setdefault(key, e)
        all_events = sorted(merged.values(), key=lambda e: (e["start_s"], e["end_s"]))
        n_anom = sum(1 for e in all_events if e["label"] in ANOMALY_LABELS)
        n_norm = len(all_events) - n_anom
        lines.append("")
        lines.append(
            f"## Event timeline (ground truth) — {len(all_events)} events "
            f"({n_norm} foreground + {n_anom} anomaly)"
        )
        if not all_events:
            lines.append("  (no foreground or anomaly events; background only)")
        else:
            if len(all_events) > max_events_listed:
                lines.append(
                    f"  (listing first {max_events_listed} of "
                    f"{len(all_events)} events)"
                )
                all_events = all_events[:max_events_listed]
            for ev in all_events:
                lines.append(
                    f"  {_format_ts(ev['start_s'])} - {_format_ts(ev['end_s'])}  "
                    f"{_display_label(ev['label'])}"
                )
        return "\n".join(lines)

    bouts = pre_pass.get("bouts") or []
    chunks = pre_pass.get("chunks") or []
    n_bg = sum(1 for c in chunks if c["label"] == BACKGROUND_CLASS)
    n_fg_chunks = sum(1 for c in chunks if c["label"] in FOREGROUND_CLASSES)
    n_ano_chunks = sum(1 for c in chunks if c["label"] in ANOMALY_LABELS)
    lines.append("")
    lines.append(
        f"## Predicted event timeline (AudioASTClassifier, {chunk_sec}s "
        f"resolution): {len(chunks)} chunks  | "
        f"foreground={n_fg_chunks}  anomaly={n_ano_chunks}  "
        f"background={n_bg}  bouts={len(bouts)}"
    )
    # Skip pure-background bouts when listing to keep the prompt compact —
    # the LLM gets the background chunk count above; events are what matter.
    interesting = [b for b in bouts if b["label"] != BACKGROUND_CLASS]
    if not interesting:
        lines.append("  (classifier saw only background)")
    else:
        if len(interesting) > max_events_listed:
            lines.append(
                f"  (listing first {max_events_listed} of "
                f"{len(interesting)} non-background bouts; "
                f"call classify_audio on a sub-range to see more)"
            )
            interesting = interesting[:max_events_listed]
        for b in interesting:
            dur = b["end_s"] - b["start_s"]
            lines.append(
                f"  {_format_ts(b['start_s'])} - {_format_ts(b['end_s'])}  "
                f"{_display_label(b['label']):<18s} conf={b['conf']:.2f}  "
                f"({b['n_chunks']} chunk{'s' if b['n_chunks'] != 1 else ''}, {dur:.0f}s)"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------


def _tool_classify(
    start_time: str,
    end_time: str,
    chunks: list[dict],
    chunk_sec: float,
    duration_sec: float,
) -> str:
    try:
        s = _parse_ts(start_time)
        e = _parse_ts(end_time)
    except Exception as exc:
        return json.dumps({
            "error": f"bad timestamp: {exc}",
            "segment": f"{start_time} - {end_time}",
        })
    if e < s:
        return json.dumps({
            "error": "end_time < start_time",
            "segment": f"{start_time} - {end_time}",
        })
    max_sec = get_max_query_seconds(duration_sec)
    if e - s > max_sec:
        return json.dumps({
            "error": f"Segment too long: {e - s:.1f}s exceeds maximum {max_sec:.1f}s.",
            "segment": f"{start_time} - {end_time}",
        })
    if s < 0 or e > duration_sec + 1e-3:
        return json.dumps({
            "error": f"Segment outside recording window [0, {duration_sec:.1f}s]",
            "segment": f"{start_time} - {end_time}",
        })
    hits = [
        {
            "start": _format_ts(c["start_s"]),
            "end": _format_ts(c["end_s"]),
            "label": _display_label(c["label"]),
            "confidence": round(c["conf"], 3),
        }
        for c in chunks
        if c["end_s"] > s and c["start_s"] < e
    ]
    return json.dumps({
        "segment": f"{start_time} - {end_time}",
        "chunk_seconds": chunk_sec,
        "classifications": hits,
    })


# ---------------------------------------------------------------------------
# Per-sample agentic loop
# ---------------------------------------------------------------------------


def build_user_prompts(
    sample: dict,
    duration_sec: float,
    context_text: str,
    tool_names: list[str],
    classifier_mode: str = "real",
) -> tuple[str, str]:
    rec_start = _format_ts(0.0)
    rec_end = _format_ts(duration_sec)
    pre = (
        f"You are given a 16 kHz mono soundscape. The recording spans "
        f"{rec_start} to {rec_end} ({duration_sec:.0f} seconds).\n\n"
        f"{context_text}\n\n"
        f"Question: {sample['question']}"
    )
    post = get_instructions(duration_sec, tool_names, classifier_mode=classifier_mode)
    return pre, post


def run_sample(
    sample: dict,
    idx: int,
    provider,
    classifier_mode: str,
    chunk_sec: float,
    classifier_batch_size: int,
    max_tool_rounds: int,
    reasoning_effort: str,
) -> dict:
    duration_sec = float(sample.get("context_length_seconds", 0))
    if duration_sec <= 0:
        return {"index": idx, "error": "context_length_seconds missing/zero",
                "question": sample.get("question", "")}

    classify_tool = get_classify_tool(chunk_sec)
    llm_tools = [] if classifier_mode == "oracle" else [classify_tool]

    try:
        pre_pass = run_pre_pass(
            sample, chunk_sec=chunk_sec,
            classifier_mode=classifier_mode,
            classifier_batch_size=classifier_batch_size,
        )
    except Exception as exc:
        return {"index": idx, "error": f"pre-pass failed: {exc}",
                "question": sample.get("question", "")}

    pre_pass_metrics = (
        {} if classifier_mode == "oracle"
        else compute_pre_pass_metrics(pre_pass, AUDIO_CLASS_NAMES)
    )
    context_text = render_context_file(
        pre_pass, duration_sec, chunk_sec, classifier_mode=classifier_mode,
    )

    tool_names = [t["name"] for t in llm_tools]
    pre, post = build_user_prompts(
        sample, duration_sec, context_text, tool_names,
        classifier_mode=classifier_mode,
    )
    system_prompt = get_system_prompt()
    messages = provider.build_messages(system_prompt, pre, post, None)

    input_char_lengths = {
        "system": len(system_prompt),
        "pre_prompt": len(pre),
        "post_prompt": len(post),
        "context_text": len(context_text),
        "question": len(sample.get("question", "") or ""),
        "total": len(system_prompt) + len(pre) + len(post),
    }

    tool_call_count = 0
    tool_calls_success = 0
    tool_calls_error = 0
    rounds = 0
    final_text_parts: list[str] = []
    reasoning_summaries: list[str] = []

    for round_num in range(max_tool_rounds + 1):
        rounds = round_num + 1
        try:
            response: ModelResponse = provider.call(
                messages, llm_tools, reasoning_effort, max_tokens=16384,
            )
        except Exception as exc:
            return {
                "index": idx,
                "question": sample.get("question", ""),
                "error": f"API error: {exc}",
                "rounds": rounds,
            }

        for s in response.reasoning_summaries:
            reasoning_summaries.append(s)
        for t in response.text_parts:
            final_text_parts.append(t)
        provider.append_response(messages, response)

        if not response.tool_calls:
            break

        for tc in response.tool_calls:
            tool_call_count += 1
            args = tc.arguments or {}
            st = args.get("start_time", "")
            et = args.get("end_time", "")
            if tc.name == "classify_audio" and "chunks" in pre_pass:
                tool_result = _tool_classify(
                    st, et, pre_pass["chunks"], chunk_sec, duration_sec,
                )
            else:
                tool_result = json.dumps({
                    "error": f"tool {tc.name} unavailable in {classifier_mode} mode",
                })
            try:
                if "error" in json.loads(tool_result):
                    tool_calls_error += 1
                else:
                    tool_calls_success += 1
            except Exception:
                tool_calls_error += 1
            provider.append_tool_result(messages, tc.call_id, tool_result)

    if rounds > max_tool_rounds and (
        not final_text_parts or "Answer:" not in "\n".join(final_text_parts)
    ):
        provider.append_user_text(
            messages,
            "You have used all available tool calls. Provide your final answer "
            "now in the format specified in the instructions.",
        )
        try:
            forced = provider.call(messages, [], reasoning_effort, max_tokens=4096)
            for t in forced.text_parts:
                final_text_parts.append(t)
        except Exception:
            pass

    final_text = "\n".join(final_text_parts)
    answer_type = sample.get("answer_type", "category")
    predicted = extract_final_answer(final_text, answer_type)
    eval_result = evaluate_answer(sample["answer"], predicted, answer_type)

    return {
        "index": idx,
        "audio_path": sample.get("audio_path"),
        "audio_subroot": sample.get("audio_subroot"),
        "question": sample["question"],
        "ground_truth": sample["answer"],
        "predicted_answer": predicted,
        "final_text": final_text,
        "correct": eval_result["correct"],
        "iou": eval_result.get("iou"),
        "tool_call_count": tool_call_count,
        "tool_calls_success": tool_calls_success,
        "tool_calls_error": tool_calls_error,
        "rounds": rounds,
        "reasoning_summaries": reasoning_summaries,
        "task_type": sample.get("task_type"),
        "answer_type": answer_type,
        "context_length_s": duration_sec,
        "classifier_mode": classifier_mode,
        "pre_pass": {
            "n_chunks": len(pre_pass.get("chunks") or []),
            "n_bouts": len(pre_pass.get("bouts") or []),
            "n_fg_events": len(pre_pass.get("events_fg") or []),
            "n_ano_events": len(pre_pass.get("events_ano") or []),
        },
        "pre_pass_metrics": pre_pass_metrics,
        "input_char_lengths": input_char_lengths,
    }


# ---------------------------------------------------------------------------
# Parquet driver — running totals + JSONL trajectories
# ---------------------------------------------------------------------------


def load_completed_indices(jsonl_path: Path) -> set[int]:
    if not jsonl_path.exists():
        return set()
    completed: set[int] = set()
    with open(jsonl_path) as f:
        for line in f:
            try:
                completed.add(json.loads(line)["index"])
            except Exception:
                continue
    return completed


def _init_running_totals() -> dict:
    return {
        "classifier": {
            "confusion": {g: {p: 0 for p in AUDIO_CLASS_NAMES}
                          for g in AUDIO_CLASS_NAMES},
            "n_scored": 0,
        },
        "answers": {"correct": 0, "total": 0},
        "input_chars": {"sum": 0, "n": 0, "max": 0, "min": None},
    }


def _update_running_totals(running: dict, result: dict) -> None:
    running["answers"]["total"] += 1
    if result.get("correct"):
        running["answers"]["correct"] += 1
    m = result.get("pre_pass_metrics") or {}
    if m and m.get("n_chunks_scored"):
        running["classifier"]["n_scored"] += int(m["n_chunks_scored"])
        for g, prow in (m.get("confusion") or {}).items():
            if g not in running["classifier"]["confusion"]:
                continue
            for p, v in prow.items():
                if p in running["classifier"]["confusion"][g]:
                    running["classifier"]["confusion"][g][p] += int(v)
    icl = result.get("input_char_lengths") or {}
    total_chars = int(icl.get("total") or 0)
    if total_chars > 0:
        rc = running["input_chars"]
        rc["sum"] += total_chars
        rc["n"] += 1
        if total_chars > rc["max"]:
            rc["max"] = total_chars
        if rc["min"] is None or total_chars < rc["min"]:
            rc["min"] = total_chars


def _running_summary(running: dict) -> dict:
    out: dict = {}
    conf = running["classifier"]["confusion"]
    classes = AUDIO_CLASS_NAMES
    total = sum(conf[g][p] for g in classes for p in classes)
    if total > 0:
        correct = sum(conf[g][g] for g in classes)
        f1s = []
        for c in classes:
            tp = conf[c][c]
            fp = sum(conf[g][c] for g in classes if g != c)
            fn = sum(conf[c][p] for p in classes if p != c)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            support = sum(conf[c][p] for p in classes)
            if support > 0:
                f1s.append(f1)
        out["classifier"] = {
            "n": total,
            "accuracy": correct / total,
            "macro_f1": float(np.mean(f1s)) if f1s else None,
        }
    else:
        out["classifier"] = None
    ans = running["answers"]
    out["answers"] = {
        "n": ans["total"],
        "accuracy": (ans["correct"] / ans["total"]) if ans["total"] else None,
    }
    ic = running["input_chars"]
    out["input_chars"] = {
        "n": ic["n"],
        "mean": (ic["sum"] / ic["n"]) if ic["n"] else None,
        "max": ic["max"] if ic["n"] else None,
        "min": ic["min"],
    }
    return out


def _print_block_summary(running: dict, header: str) -> None:
    s = _running_summary(running)
    lines = [f"  [{header}]"]
    ans = s.get("answers") or {}
    if ans.get("n"):
        lines.append(f"    answer accuracy: {ans['accuracy'] * 100:.1f}% "
                     f"({running['answers']['correct']}/{ans['n']})")
    cls = s.get("classifier")
    if cls:
        lines.append(f"    classifier: acc={cls['accuracy'] * 100:.1f}%  "
                     f"macro_f1={cls['macro_f1']:.3f}  (n={cls['n']} chunks)")
    ic = s.get("input_chars") or {}
    if ic.get("n"):
        lines.append(
            f"    input chars: mean={ic['mean']:.0f}  "
            f"min={ic['min']}  max={ic['max']}  (n={ic['n']})"
        )
    print("\n".join(lines))


def process_parquet(
    parquet_path: Path,
    output_path: Path,
    provider,
    classifier_mode: str,
    chunk_sec: float,
    classifier_batch_size: int,
    max_samples: Optional[int],
    max_workers: int,
    max_tool_rounds: int,
    reasoning_effort: str,
) -> dict:
    df = pd.read_parquet(parquet_path)
    if max_samples is not None:
        df = df.head(max_samples)
    output_path.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_path / "trajectories.jsonl"
    completed = load_completed_indices(jsonl_path)
    todo = [i for i in range(len(df)) if i not in completed]
    stats = {"total": len(df), "success": 0, "failed": 0, "skipped": len(completed)}

    running = _init_running_totals()
    if completed:
        with open(jsonl_path) as f:
            for line in f:
                try:
                    _update_running_totals(running, json.loads(line))
                except Exception:
                    continue

    if not todo:
        stats["success"] = len(completed)
        _print_block_summary(running, f"already-complete {parquet_path.parent.name}")
        return stats

    write_lock = Lock()

    def _one(idx: int) -> dict:
        row = df.iloc[idx].to_dict()
        return run_sample(
            row, idx, provider, classifier_mode,
            chunk_sec, classifier_batch_size,
            max_tool_rounds, reasoning_effort,
        )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_one, i): i for i in todo}
        pbar = tqdm(as_completed(futs), total=len(todo), desc="  evaluating")
        for fut in pbar:
            try:
                result = fut.result()
                with write_lock:
                    with open(jsonl_path, "a") as f:
                        f.write(json.dumps(result, default=str) + "\n")
                    _update_running_totals(running, result)
                    live = _running_summary(running)
                stats["success"] += 1
                postfix: dict[str, str] = {}
                ans = live.get("answers") or {}
                if ans.get("accuracy") is not None:
                    postfix["ans"] = f"{ans['accuracy'] * 100:.0f}%"
                cls = live.get("classifier")
                if cls:
                    postfix["clf_f1"] = f"{cls['macro_f1']:.2f}"
                    postfix["clf_acc"] = f"{cls['accuracy'] * 100:.0f}%"
                ic = live.get("input_chars") or {}
                if ic.get("n"):
                    postfix["in_chars"] = f"{ic['mean'] / 1000:.1f}k"
                if postfix:
                    pbar.set_postfix(postfix)
            except Exception as exc:
                idx = futs[fut]
                print(f"  Error sample {idx}: {exc}")
                stats["failed"] += 1
        pbar.close()

    _print_block_summary(running, parquet_path.parent.name)
    return stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classifier-mode", choices=["real", "oracle"], default="real",
                    help="'real' runs the AudioASTClassifier pre-pass (default). "
                         "'oracle' fills the timeline with JAMS ground-truth events "
                         "and disables tools — the LLM reasons over the text alone.")
    ap.add_argument("--classifier-checkpoint", type=str, default=None,
                    help="Path to AudioASTClassifier checkpoint (required in real mode).")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--input-dir", type=str, default=str(DEFAULT_QA_ROOT))
    ap.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--context-lengths", type=int, nargs="+", default=None,
                    help="Context-length seconds (e.g. 100 900 1800 3600). Defaults to all.")
    ap.add_argument("--tasks", type=str, nargs="+", default=["all"])
    ap.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    ap.add_argument("--model", type=str, default="gpt-5.4-mini-2026-03-17")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--max-workers", type=int, default=4)
    ap.add_argument("--max-tool-rounds", type=int, default=None)
    ap.add_argument("--reasoning-effort", type=str, default="high",
                    choices=["none", "low", "medium", "high"])
    ap.add_argument("--provider", type=str, default=None,
                    choices=["openai", "anthropic", "bedrock"])
    ap.add_argument("--aws-region", type=str, default="us-east-1")
    ap.add_argument("--thinking-budget", type=int, default=None)
    ap.add_argument("--chunk-seconds", type=float, default=DEFAULT_CHUNK_SEC,
                    help="Pre-pass chunk grid (must match what the classifier was "
                         "trained on; default 1.0 s).")
    ap.add_argument("--classifier-batch-size", type=int, default=64,
                    help="Mini-batch for the classifier pre-pass forward. "
                         "Auto-halves on OOM down to 1.")
    args = ap.parse_args()

    # Provider routing — same logic as benchmark_gpt_sleep_prepass.
    if args.provider is not None:
        provider_name = args.provider
    elif any(args.model.startswith(p) for p in
             ("anthropic.", "us.anthropic.", "eu.anthropic.", "global.anthropic.")):
        provider_name = "bedrock"
    elif args.model.startswith("claude-"):
        provider_name = "anthropic"
    else:
        provider_name = "openai"

    if provider_name == "openai":
        if "OPENAI_API_KEY" not in os.environ:
            print("Error: OPENAI_API_KEY not set"); sys.exit(1)
        provider = OpenAIProvider(model=args.model)
    elif provider_name == "anthropic":
        if "ANTHROPIC_API_KEY" not in os.environ:
            print("Error: ANTHROPIC_API_KEY not set"); sys.exit(1)
        provider = AnthropicProvider(model=args.model, thinking_budget=args.thinking_budget)
    else:
        provider = AnthropicProvider(
            model=args.model, thinking_budget=args.thinking_budget,
            bedrock=True, aws_region=args.aws_region,
        )

    if args.classifier_mode == "real":
        if not args.classifier_checkpoint:
            print("Error: --classifier-checkpoint is required for real mode")
            sys.exit(1)
        import torch
        device = (args.device if (args.device != "cuda" or torch.cuda.is_available())
                  else "cpu")
        load_classifier(args.classifier_checkpoint, device)
    else:
        device = "cpu"
        print("Oracle mode: using JAMS ground-truth events (no classifier loaded).")

    tasks = list(ALL_TASKS) if "all" in args.tasks else list(args.tasks)
    ctxs = list(args.context_lengths) if args.context_lengths else list(ALL_CONTEXT_LENGTHS)

    base_dir = Path(args.input_dir)
    model_slug = args.model.replace("/", "_")
    suffix = ["audio", "prepass"]
    if args.classifier_mode == "oracle":
        suffix.append("oracle")
    elif args.classifier_checkpoint:
        suffix.append(Path(args.classifier_checkpoint).parent.name)
    output_root = Path(args.output_dir) / (model_slug + "_" + "_".join(suffix))

    print("=" * 60)
    print(f"Audio-Haystack pre-pass GPT benchmark — provider={provider_name} model={args.model}")
    print(f"classifier_mode={args.classifier_mode}")
    print(f"Input:  {base_dir}")
    print(f"Output: {output_root}")
    print(f"Tasks:  {tasks}")
    print(f"Ctx:    {ctxs}")
    print("=" * 60)

    total = {"total": 0, "success": 0, "failed": 0, "skipped": 0}
    for ctx in ctxs:
        ctx_dir = context_seconds_to_dir(ctx)
        ctx_seconds = float(ctx)
        tool_rounds = get_tool_rounds(ctx_seconds, cli_override=args.max_tool_rounds)
        for task in tasks:
            parquet_path = base_dir / ctx_dir / task / args.split / "data.parquet"
            if not parquet_path.exists():
                continue
            n_rows = pd.read_parquet(parquet_path, columns=["question"]).shape[0]
            effective = min(n_rows, args.max_samples) if args.max_samples else n_rows
            print(f"\n{ctx_dir}/{task}/{args.split}: {effective} samples, "
                  f"{tool_rounds} tool rounds")
            stats = process_parquet(
                parquet_path,
                output_root / ctx_dir / task / args.split,
                provider, args.classifier_mode,
                args.chunk_seconds, args.classifier_batch_size,
                args.max_samples, args.max_workers,
                tool_rounds, args.reasoning_effort,
            )
            for k in total:
                total[k] += stats[k]
            print(f"  success={stats['success']}, failed={stats['failed']}, "
                  f"skipped={stats['skipped']}")

    # Aggregate summary
    summary: dict = {"by_task": {}, "by_context": {}, "overall": {}, "pre_pass": {}}
    rows: list[dict] = []
    for jsonl in sorted(output_root.rglob("trajectories.jsonl")):
        with open(jsonl) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
    if rows:
        n = len(rows)
        c = sum(1 for r in rows if r.get("correct"))
        summary["overall"] = {"total": n, "correct": c, "accuracy": c / n}
        per_task: dict = {}
        for r in rows:
            per_task.setdefault(r.get("task_type", "unknown"), []).append(r)
        for t, lst in sorted(per_task.items()):
            ck = sum(1 for r in lst if r.get("correct"))
            summary["by_task"][t] = {
                "total": len(lst), "correct": ck, "accuracy": ck / len(lst),
            }
        per_ctx: dict = {}
        for r in rows:
            per_ctx.setdefault(str(r.get("context_length_s", "?")), []).append(r)
        for ctx, lst in sorted(per_ctx.items()):
            ck = sum(1 for r in lst if r.get("correct"))
            summary["by_context"][ctx] = {
                "total": len(lst), "correct": ck, "accuracy": ck / len(lst),
            }
        summary["pre_pass"] = _aggregate_pre_pass(rows, AUDIO_CLASS_NAMES)

    summary_path = output_root / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {summary_path}")
    if summary.get("overall"):
        ov = summary["overall"]
        print(f"Overall: {ov['correct']}/{ov['total']} = {ov['accuracy'] * 100:.1f}%")
    pp = summary.get("pre_pass") or {}
    if pp.get("n_chunks_scored"):
        print(f"Pre-pass classifier: acc={pp['accuracy']:.3f}  "
              f"macro_f1={pp['macro_f1']:.3f}  "
              f"(n={pp['n_chunks_scored']} chunks)")
    print(f"\nTotal: success={total['success']}, failed={total['failed']}, "
          f"skipped={total['skipped']}")


if __name__ == "__main__":
    main()
