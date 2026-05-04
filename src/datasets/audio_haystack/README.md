# Audio-Haystack

Long-context urban-audio QA benchmark over Scaper-synthesised soundscapes.
Audio is the only TS-Haystack source domain whose **needles are inserted at
synthesis time** (Scaper places UrbanSound8K foreground events over TUT
backgrounds), so this Stage-2 module *reads* JAMS files to derive answers
rather than mixing or style-transferring signals.

## Two-stage pipeline

```
Stage 1 — normal pool:
  scripts/data/audio_haystack/generate_soundscapes.py --mode normal
  → data/audio_haystack/output/<context>/<split>/<idx>/{wav,jams,txt}

Stage 1 — anomaly pool (every soundscape contains exactly one OOV event):
  scripts/data/audio_haystack/generate_soundscapes.py --mode anomaly
  → data/audio_haystack/output_anomalies/<context>/<split>/<idx>/{wav,jams,txt}

Stage 2 (this module):
  → data/audio_haystack/qa_tasks/<context>/<task>/<split>/data.parquet
```

Contexts: `100s`, `15min`, `30min`, `1h`. Splits: `train`, `val`, `test`.

## Data isolation

Two leakage protections live in Stage 1 and the audit script
`scripts/data/audio_haystack/check_no_leakage.py`:

1. **Source-clip stratification** — UrbanSound8K folds 1–8/9/10 map to
   train/val/test foregrounds. Zero cross-split source-clip overlap.
2. **Acoustic-absence guarantee** — each soundscape randomly excludes 0–3
   classes from foreground sampling. The `excluded_classes` list lives on
   the JAMS sandbox and is what `task_existence` uses to draw guaranteed
   negatives, even at 1 h contexts.

TUT scene backgrounds are shared across splits — they don't drive answers,
foreground events do.

## Task contract (10 active)

| task                   | answer type | pool   | derivation                                              |
|------------------------|-------------|--------|---------------------------------------------------------|
| existence              | boolean     | normal | balanced positives (label in `emitted_labels`) vs negatives (label in `excluded_classes`) |
| localization           | time range  | normal | `(event_time, event_time + event_duration)` of Nth event |
| counting               | integer     | normal | count of class C events; stratified zero/non-zero buckets |
| ordering               | boolean     | normal | first(A).event_time < first(B).event_time               |
| antecedent             | category    | normal | label of immediately preceding event (or "background" if gap > threshold) |
| comparison             | category    | normal | which class's first event has longer `event_duration` (ties rejected) |
| multi_hop              | category    | normal | "{argmax label}, {count} times" (ties rejected)         |
| state_query            | category    | normal | label active at sampled timestamp (highest-SNR overlap; "background" if none) |
| anomaly_detection      | boolean     | both   | 50/50 across normal pool (negatives) and anomaly pool (positives); answer = `sandbox.anomalies != []` |
| anomaly_localization   | time range  | anomaly| time range of the single anomaly event in `sandbox.anomalies` |

The anomaly tasks use a **separate audio pool** (`output_anomalies/`)
where every soundscape contains exactly one out-of-vocabulary event from
ESC-50: `glass_breaking` or `crying_baby`. The two classes are shared
across train/val/test (the per-class clip budget is too small to hold
classes out), but source clips are fold-stratified by ESC-50 fold so
no individual recording crosses splits. The QA wrapper resolves
`audio_path` against either `output/` or `output_anomalies/` based on the
parquet `audio_subroot` column.

## Audio I/O

`AudioHaystackQADataset.__getitem__` loads the WAV via `soundfile.read`
on demand. There is **no `signals.npy` sidecar** — the WAV is already
PCM_32 mono contiguous on disk.

The wrapper does **not** downsample. TSLM expects time series at
100–128 Hz; raw audio is 16 kHz. Picking a feature extractor
(mel-spectrogram, wav2vec, raw resample) is downstream of this class and
intentionally out of scope for v1.

## Generation

```bash
# Full run (8 active tasks × 4 contexts × 3 splits)
uv run python -m src.datasets.audio_haystack.generation.generator

# Smoke run
uv run python -m src.datasets.audio_haystack.generation.generator \
    --tasks existence --contexts 100 --max-samples-per-cell 50 --overwrite

# Verification
uv run python -m src.datasets.audio_haystack.scripts.verify_audio_haystack
uv run python -m src.datasets.audio_haystack.scripts.audit_class_balance
```

## Output schema (parquet, per task/ctx/split)

```
audio_path:               str   relative to data/audio_haystack/output/
context_length_seconds:   int
context_length_samples:   int   (= context_length_seconds * 16000)
split:                    str
task_type:                str
question:                 str
answer:                   str   rendered for the model
answer_type:              str   boolean | integer | category | time_range
answer_value:             str   canonical form for grading
target_label:             str   class the question is about ("" if N/A)
target_event_indices:     str   JSON list of JAMS event indices ("null" if N/A)
soundscape_seed:          int
sample_seed:              int
is_valid:                 bool
notes:                    str
metadata:                 str   JSON of task-specific extras
```

## Runtime smoke

```python
from src.datasets.audio_haystack import AudioHaystackQADataset

d = AudioHaystackQADataset(
    split="train",
    EOS_TOKEN="</s>",
    tasks=["existence"],
    context_lengths_seconds=[100],
)
print("size:", len(d))
sample = d[0]
print("Q:", sample["question"])
print("A:", sample["answer"])
```
