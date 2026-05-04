#!/usr/bin/env python3
"""Upload the Audio-Haystack QA benchmark to the Hugging Face Hub.

Target: ``nz00shuuuu/urbansound-haystack`` (public).

Two-pass architecture (avoids the ~1.6 TB blowup that would happen if every
QA row embedded its own copy of the audio bytes — soundscapes are referenced
by ~40 rows each, so embedding inline duplicates each WAV ~40 times):

  Pass 1 — audio files (one copy each, ~69 GB):
    audio/output/<ctx>/<split>/<idx>/{soundscape.wav, soundscape.jams, soundscape.txt}
    audio/output_anomalies/<ctx>/<split>/<idx>/{soundscape.wav, soundscape.jams, soundscape.txt}

  Pass 2 — QA parquet shards (~2 MB total, one DatasetDict per task):
    <task>/{train,validation,test}/data.parquet
    Each row has audio_path + audio_subroot — the wrapper resolves them
    against ``audio/output/`` or ``audio/output_anomalies/`` accordingly.

Reproducibility contract:
  - Audio bytes are byte-identical to the on-disk WAVs (PCM_32, 16 kHz mono).
  - Parquet schema matches the local Stage-2 shards exactly.
  - ``soundscape_seed`` and ``sample_seed`` are persisted so any QA row can be
    regenerated from scratch by re-running Stage 1 + Stage 2 with the same
    master seed (``42``) on the same source banks.

Loading example (also reproduced in the dataset card):

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    import soundfile as sf

    ds = load_dataset("nz00shuuuu/urbansound-haystack", "existence", split="train")
    sample = ds[0]
    subroot = "output_anomalies" if sample["audio_subroot"] == "anomaly" else "output"
    wav_path = hf_hub_download(
        "nz00shuuuu/urbansound-haystack",
        f"audio/{subroot}/{sample['audio_path']}",
        repo_type="dataset",
    )
    audio, sr = sf.read(wav_path)
    print(sample["question"], "→", sample["answer"])
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

from datasets import Dataset, DatasetDict
from huggingface_hub import HfApi, create_repo


REPO_ID = "nz00shuuuu/urbansound-haystack"
QA_ROOT = Path("data/audio_haystack/qa_tasks")
NORMAL_ROOT = Path("data/audio_haystack/output")
ANOMALY_ROOT = Path("data/audio_haystack/output_anomalies")

TASKS = [
    "existence",
    "localization",
    "counting",
    "ordering",
    "antecedent",
    "comparison",
    "multi_hop",
    "state_query",
    "anomaly_detection",
    "anomaly_localization",
]

CONTEXT_DIRS = ("100s", "15min", "30min", "1h")
SPLIT_LOCAL_TO_HUB = {"train": "train", "val": "validation", "test": "test"}


# --------------------------------------------------------------------------- #
# Pass 1 — audio files
# --------------------------------------------------------------------------- #


def _upload_audio_pool(
    api: HfApi,
    local_root: Path,
    repo_subdir: str,
    *,
    private: bool,
) -> None:
    """Upload one audio pool (normal or anomaly) to ``audio/<repo_subdir>/``.

    Uses ``upload_folder`` (rather than ``upload_large_folder``) so we can
    pin the in-repo path. ``upload_folder`` parallelises chunk uploads
    internally, which is sufficient for our ~1.5–3 k WAVs per pool.

    Restrict to the soundscape artefacts; skip ``generation_summary.json`` /
    ``errors.json`` / ``manifest.csv`` (they belong with the source code, not
    the dataset).
    """
    if not local_root.exists():
        print(f"  [skip] {local_root} missing")
        return
    print(f"  uploading {local_root} → audio/{repo_subdir}/")
    api.upload_folder(
        repo_id=REPO_ID,
        repo_type="dataset",
        folder_path=str(local_root),
        path_in_repo=f"audio/{repo_subdir}",
        allow_patterns=[
            "**/soundscape.wav",
            "**/soundscape.jams",
            "**/soundscape.txt",
        ],
        commit_message=f"Add audio pool: {repo_subdir}",
    )
    print(f"  ↑ uploaded audio/{repo_subdir}/")


# --------------------------------------------------------------------------- #
# Pass 2 — QA parquet shards
# --------------------------------------------------------------------------- #


def _local_parquet_paths_for(task: str, local_split: str) -> Iterable[Path]:
    """Return the four context-dir parquet paths for one (task, split)."""
    for ctx_dir in CONTEXT_DIRS:
        p = QA_ROOT / ctx_dir / task / local_split / "data.parquet"
        if p.exists():
            yield p


def _build_split_dataset(task: str, local_split: str) -> Dataset:
    """Concatenate the per-context parquet shards into one Dataset."""
    paths = [str(p) for p in _local_parquet_paths_for(task, local_split)]
    if not paths:
        raise FileNotFoundError(
            f"no parquet shards for task={task} split={local_split} under {QA_ROOT}"
        )
    return Dataset.from_parquet(paths)


def _push_one_task(task: str, *, private: bool, max_shard_size: str) -> None:
    print(f"\n=== {task} ===")
    splits: dict[str, Dataset] = {}
    for local_split, hub_split in SPLIT_LOCAL_TO_HUB.items():
        ds = _build_split_dataset(task, local_split)
        print(f"  {hub_split}: {len(ds)} rows")
        splits[hub_split] = ds
    DatasetDict(splits).push_to_hub(
        REPO_ID,
        config_name=task,
        private=private,
        max_shard_size=max_shard_size,
    )
    print(f"  ↑ pushed config '{task}'")


# --------------------------------------------------------------------------- #
# Dataset card
# --------------------------------------------------------------------------- #


def _build_configs_yaml() -> str:
    """Builds the configs section of the dataset card YAML frontmatter.

    Standard HF parquet pattern: each config is a (task) namespace with three
    splits whose parquet files match a glob. push_to_hub writes shards under
    ``<task>/<split>-NNNNN-of-MMMMM.parquet`` so the glob is ``<task>/<split>-*``.
    """
    out: list[str] = []
    for task in TASKS:
        out.append(f"- config_name: {task}")
        out.append("  data_files:")
        out.append(f'  - split: train\n    path: "{task}/train-*"')
        out.append(f'  - split: validation\n    path: "{task}/validation-*"')
        out.append(f'  - split: test\n    path: "{task}/test-*"')
    return "\n".join(out)


def _dataset_card() -> str:
    configs = _build_configs_yaml()
    return f"""\
---
license: cc-by-nc-3.0
task_categories:
- audio-classification
- question-answering
language:
- en
tags:
- audio
- long-context
- benchmark
- urban-sound
- needle-in-a-haystack
size_categories:
- 10K<n<100K
configs:
{configs}
---

# Urban-Sound-Haystack

A long-context urban-audio QA benchmark across **10 task types** and
**4 context lengths** (100 s, 15 min, 30 min, 1 h). Each soundscape is
synthesised by [Scaper](https://github.com/justinsalamon/scaper) from
UrbanSound8K foreground events over TUT acoustic-scene backgrounds, sampled
at **16 kHz mono PCM_32**. Two of the ten tasks
(``anomaly_detection``, ``anomaly_localization``) draw from a parallel pool
where every soundscape contains exactly one out-of-vocabulary event from
ESC-50 (``glass_breaking`` or ``crying_baby``).

This is the audio variant of the **Anon-TSLM** haystack benchmark family,
joining `ts_haystack` (accelerometer), `ltaf_haystack` (ECG), and
`sleep_psg_haystack` (13-channel polysomnography).

## Repo layout

```
audio/
  output/<ctx>/<split>/<idx>/{{soundscape.wav, soundscape.jams, soundscape.txt}}
  output_anomalies/<ctx>/<split>/<idx>/{{...}}
existence/{{train,validation,test}}-*.parquet
localization/...
...
anomaly_localization/...
README.md
```

QA parquet shards reference audio by ``audio_path`` + ``audio_subroot``
(``"normal"`` or ``"anomaly"``). Audio is uploaded once (each WAV serves
~40 QA rows across tasks/QA-per-soundscape multiplicity), so total repo
size is ~69 GB rather than the ~1.6 TB it would be if audio bytes were
embedded inline.

## Quick start

```python
from datasets import load_dataset
from huggingface_hub import hf_hub_download
import soundfile as sf

ds = load_dataset("nz00shuuuu/urbansound-haystack", "existence", split="train")
sample = ds[0]

# Resolve the audio path against the right pool subroot
subroot = "output_anomalies" if sample["audio_subroot"] == "anomaly" else "output"
wav_path = hf_hub_download(
    "nz00shuuuu/urbansound-haystack",
    f"audio/{{subroot}}/{{sample['audio_path']}}",
    repo_type="dataset",
)
audio, sr = sf.read(wav_path)  # bytes-identical to what the benchmark trained on

print(sample["question"])
print("Answer:", sample["answer"])
print("Audio:", audio.shape, sr)
```

A reusable helper:

```python
def load_sample(repo_id, sample):
    \"\"\"Return the (audio, sampling_rate) for an Audio-Haystack QA sample.\"\"\"
    sub = "output_anomalies" if sample["audio_subroot"] == "anomaly" else "output"
    wav_path = hf_hub_download(
        repo_id, f"audio/{{sub}}/{{sample['audio_path']}}", repo_type="dataset"
    )
    return sf.read(wav_path)
```

## Configs and splits

Available configs (10): ``existence``, ``localization``, ``counting``,
``ordering``, ``antecedent``, ``comparison``, ``multi_hop``, ``state_query``,
``anomaly_detection``, ``anomaly_localization``. Each has three splits with
all 4 context lengths interleaved (filterable via the
``context_length_seconds`` column).

Per-split row counts (identical for every task):

| split      | 100s | 15min | 30min | 1h | total |
|------------|-----:|------:|------:|----:|------:|
| train      | 1,600 | 640 | 320 | 192 | 2,752 |
| validation |   200 |  80 |  40 |  24 |   344 |
| test       |   200 |  80 |  40 |  24 |   344 |

Total: **34,400 QA pairs** across 10 tasks × 4 contexts × 3 splits.

## Task contract

| task                   | answer type | derivation                                              |
|------------------------|-------------|---------------------------------------------------------|
| `existence`            | boolean     | balanced positives / negatives via Stage-1 controlled exclusion |
| `localization`         | time range  | `(event_time, event_time + event_duration)` of Nth event |
| `counting`             | integer     | count of class C events; stratified zero/non-zero buckets |
| `ordering`             | boolean     | first(A).event_time < first(B).event_time               |
| `antecedent`           | category    | label of immediately preceding event (or `background` if gap > threshold) |
| `comparison`           | category    | which class's first event has longer duration (ties rejected) |
| `multi_hop`            | category    | `<argmax label>, <count> times`                         |
| `state_query`          | category    | label active at sampled timestamp (highest-SNR overlap; `background` if none) |
| `anomaly_detection`    | boolean     | 50/50 across normal pool (negatives) and anomaly pool (positives) |
| `anomaly_localization` | time range  | time range of the single anomaly event in the anomaly pool |

The 8 normal tasks draw from soundscapes whose foreground events come
exclusively from the 9 UrbanSound8K classes (`air_conditioner`, `car_horn`,
`children_playing`, `dog_bark`, `drilling`, `engine_idling`, `jackhammer`,
`siren`, `street_music`). The two anomaly tasks additionally draw from a
parallel pool where every soundscape contains exactly one event from a
distinct OOV vocabulary (`glass_breaking`, `crying_baby`); the model is told
the urban-9 vocabulary in the prompt and is expected to detect / localise
events outside it.

## Data isolation

Source-clip stratification — no audio file appears in more than one split:

- **UrbanSound8K** foreground: folds 1–8 → train, 9 → val, 10 → test.
- **ESC-50** anomaly: folds 1–3 → train, 4 → val, 5 → test (same two
  classes across splits — the per-class budget is too small to hold any out,
  ~24 train clips per class).
- **TUT** acoustic-scene backgrounds are shared across splits — they don't
  drive answers, only set ambience.

The audit script in the source repo (``scripts/data/audio_haystack/check_no_leakage.py``)
walks both pools and asserts pairwise-disjoint source-clip sets per split.

## License

`CC BY-NC 3.0`. Derived from:

- **UrbanSound8K** ([Salamon, Jacoby, Bello, MM 2014](https://urbansounddataset.weebly.com/urbansound8k.html)) — CC BY-NC 3.0.
- **ESC-50** ([Piczak, MM 2015](https://github.com/karolpiczak/ESC-50)) — CC BY-NC 3.0.
- **TUT Acoustic Scenes 2016** ([Mesaros et al., EUSIPCO 2016](http://www.cs.tut.fi/sgn/arg/dcase2016/)) — CC BY-NC-SA 4.0.

This dataset inherits the most restrictive (non-commercial) terms of its
sources. Use is permitted for **academic and research purposes only**.

## Citation

If you use this dataset, please cite the source corpora and the Anon-TSLM
benchmark family.
"""


def _push_dataset_card(api: HfApi) -> None:
    api.upload_file(
        path_or_fileobj=_dataset_card().encode("utf-8"),
        path_in_repo="README.md",
        repo_id=REPO_ID,
        repo_type="dataset",
    )
    print("\n  ↑ pushed README.md")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="Subset of tasks to push (default: all 10).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the repo private (default: public).",
    )
    parser.add_argument(
        "--max-shard-size",
        default="500MB",
        help="HF parquet shard-size cap for QA shards (default: 500MB).",
    )
    parser.add_argument(
        "--skip-audio", action="store_true", help="Skip the audio file upload pass."
    )
    parser.add_argument(
        "--skip-qa", action="store_true", help="Skip the QA parquet upload pass."
    )
    parser.add_argument(
        "--skip-card", action="store_true", help="Skip the README.md upload step."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the plan but don't push anything."
    )
    args = parser.parse_args()

    tasks = args.tasks or TASKS
    unknown = [t for t in tasks if t not in TASKS]
    if unknown:
        sys.exit(f"unknown tasks: {unknown}; available: {TASKS}")

    print(f"Target repo  : {REPO_ID}")
    print(f"Visibility   : {'PRIVATE' if args.private else 'PUBLIC'}")
    print(f"Tasks (QA)   : {tasks}")
    print(f"Audio (norm) : {NORMAL_ROOT}")
    print(f"Audio (anom) : {ANOMALY_ROOT}")
    print(f"QA root      : {QA_ROOT}")
    print(f"Skips        : audio={args.skip_audio} qa={args.skip_qa} card={args.skip_card}")

    if args.dry_run:
        print("\n[DRY RUN] no upload performed.")
        return 0

    api = HfApi()
    create_repo(REPO_ID, repo_type="dataset", private=args.private, exist_ok=True)

    if not args.skip_audio:
        print("\n[pass 1] audio files")
        _upload_audio_pool(api, NORMAL_ROOT, "output", private=args.private)
        _upload_audio_pool(api, ANOMALY_ROOT, "output_anomalies", private=args.private)

    if not args.skip_qa:
        print("\n[pass 2] QA parquet shards")
        for task in tasks:
            _push_one_task(task, private=args.private, max_shard_size=args.max_shard_size)

    if not args.skip_card:
        _push_dataset_card(api)

    print(f"\n[done] https://huggingface.co/datasets/{REPO_ID}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
