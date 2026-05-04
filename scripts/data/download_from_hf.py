#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0

"""
Download datasets from HuggingFace Hub.

The HuggingFace repos mirror the directory structure expected by the codebase,
so files are downloaded directly into the correct locations under data/.

HuggingFace datasets:
    - nz00shuuuu/capture24-ts-haystack-cot  → data/capture24/ts_haystack/cot/  (CoT QA samples)
    - nz00shuuuu/capture24-ts-haystack-cot  → data/capture24/ts_haystack/      (core artifacts)
    - nz00shuuuu/capture24-classification    → data/capture24/classification/
    - nz00shuuuu/capture24-raw              → data/capture24/
    - nz00shuuuu/sleep_psg_raw_npy          → data/sleep_psg/training/
    - nz00shuuuu/sleep_psg_ts_haystack      → data/sleep_psg/ts_haystack/
    - nz00shuuuu/ltaf-raw                   → data/ltafdb/training/
    - nz00shuuuu/ltaf-haystack              → data/ltafdb/ltaf_haystack/
    - nz00shuuuu/uk-dale-haystack           → data/uk_dale/uk_dale_haystack/
    - nz00shuuuu/urbansound-haystack        → data/audio_haystack/
                                                 (audio/* → output/, output_anomalies/;
                                                  per-task parquets re-sharded by context to qa_tasks/)

Usage:
    # Download everything
    python scripts/data/download_from_hf.py

    # Download only ts-haystack-cot QA samples
    python scripts/data/download_from_hf.py --dataset ts-haystack-cot

    # Download only core artifacts (timelines, bout index, transition matrix)
    python scripts/data/download_from_hf.py --dataset ts-haystack-core

    # Download only capture24-classification
    python scripts/data/download_from_hf.py --dataset capture24-classification

    # Download raw Capture24 sensor data
    python scripts/data/download_from_hf.py --dataset capture24-raw

    # Download Sleep PSG raw signals + annotations (training/{subject_id}/*.npy/.hea/.arousal)
    python scripts/data/download_from_hf.py --dataset sleep-psg-raw

    # Download Sleep PSG TS-Haystack QA artifacts (parquet tasks, participant split, timelines)
    python scripts/data/download_from_hf.py --dataset sleep-psg-ts-haystack

    # Download LTAF-Haystack QA artifacts (natural-only parquet tasks, split manifest, timelines, bout index)
    python scripts/data/download_from_hf.py --dataset ltaf-haystack

    # Download Urban-Sound-Haystack: full benchmark (audio + 10-task QA shards, ~69 GB)
    python scripts/data/download_from_hf.py --dataset urbansound-haystack

    # Download just one context length of urbansound-haystack
    python scripts/data/download_from_hf.py --dataset urbansound-haystack --subsets 100s

    # Download just one task of urbansound-haystack (audio still grabbed; pair with --no-audio
    # to skip audio if already present)
    python scripts/data/download_from_hf.py --dataset urbansound-haystack --subsets existence

    # Download specific context lengths / window sizes
    python scripts/data/download_from_hf.py --dataset ts-haystack-cot --subsets 100s 2_56s

    # Dry run (show what would be downloaded)
    python scripts/data/download_from_hf.py --dry-run
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent.parent  # project root
DATA_DIR = BASE_DIR / "data"

# Core artifact files/dirs in the HF repo (not CoT QA samples)
CORE_ARTIFACT_PREFIXES = {"timelines", "bout_index.parquet", "transition_matrix.json"}


# ---------------------------------------------------------------------------
# Custom downloader: nz00shuuuu/urbansound-haystack
#
# Hub layout:
#   audio/output/<ctx>/<split>/<idx>/{soundscape.wav, .jams, .txt}
#   audio/output_anomalies/<ctx>/<split>/<idx>/{...}
#   <task>/{train,validation,test}-NNNNN-of-MMMMM.parquet
#
# Local layout (matches what Stage-1 / Stage-2 produce, so the existing
# AudioHaystackQADataset wrapper works without configuration):
#   data/audio_haystack/output/<ctx>/<split>/<idx>/{...}
#   data/audio_haystack/output_anomalies/<ctx>/<split>/<idx>/{...}
#   data/audio_haystack/qa_tasks/<ctx>/<task>/<split>/data.parquet
#
# Two transforms applied at download time:
#   1. Audio: drop the `audio/` prefix from Hub paths.
#   2. QA: re-shard each task's HF parquet by `context_length_seconds`,
#      splitting into per-(ctx, task, split) `data.parquet` files. The
#      schema is preserved byte-for-byte; only row routing changes.
# ---------------------------------------------------------------------------

URBANSOUND_TASKS = (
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
)
URBANSOUND_CTX_DIR = {100: "100s", 900: "15min", 1800: "30min", 3600: "1h"}
URBANSOUND_CTX_NAMES = set(URBANSOUND_CTX_DIR.values())
URBANSOUND_SPLIT_HUB_TO_LOCAL = {"train": "train", "validation": "val", "test": "test"}


def _urbansound_partition_subsets(
    subsets: list[str] | None,
) -> tuple[list[str] | None, list[str] | None]:
    """Split --subsets into (context_dir_names, task_names).

    Either may be None to mean 'all'. Unknown tokens are reported but the
    download still proceeds — narrow filters that match nothing fall through
    to 'download everything' rather than silently producing an empty result.
    """
    if not subsets:
        return None, None
    ctxs = [s for s in subsets if s in URBANSOUND_CTX_NAMES]
    tasks = [s for s in subsets if s in URBANSOUND_TASKS]
    unknown = [s for s in subsets if s not in URBANSOUND_CTX_NAMES and s not in URBANSOUND_TASKS]
    if unknown:
        print(f"  [warn] urbansound-haystack: unknown subset tokens ignored: {unknown}")
        print(f"         valid contexts: {sorted(URBANSOUND_CTX_NAMES)}")
        print(f"         valid tasks   : {list(URBANSOUND_TASKS)}")
    return ctxs or None, tasks or None


def _urbansound_audio_patterns(ctxs: list[str] | None) -> list[str]:
    if not ctxs:
        return ["audio/output/**", "audio/output_anomalies/**"]
    out: list[str] = []
    for sub in ("output", "output_anomalies"):
        for ctx in ctxs:
            out.append(f"audio/{sub}/{ctx}/**")
    return out


def _urbansound_move_audio_into_place(local_root: Path, force: bool) -> None:
    """Rename ``local_root/audio/<sub>/`` → ``local_root/<sub>/`` (no copy).

    When the destination already has files (e.g. a prior partial download
    already moved the normal pool into place and we're now landing the
    anomaly pool), we walk + move per file. Otherwise it's a directory rename.
    """
    audio_dir = local_root / "audio"
    if not audio_dir.exists():
        return
    for sub in ("output", "output_anomalies"):
        src = audio_dir / sub
        if not src.exists():
            continue
        dst = local_root / sub
        if not dst.exists():
            shutil.move(str(src), str(dst))
            continue
        # Destination exists — merge per file.
        for path in src.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(src)
            target = dst / rel
            if target.exists() and not force:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(target))
    # Drop the now-empty audio/ subdir (best-effort).
    try:
        shutil.rmtree(audio_dir)
    except OSError:
        pass


def _urbansound_reshard_qa(
    repo_id: str,
    local_root: Path,
    tasks: list[str] | None,
    selected_ctxs: list[str] | None,
    force: bool,
) -> None:
    """Download per-task QA parquets and re-shard them by context length."""
    import polars as pl  # local import — only this dataset needs polars

    qa_root = local_root / "qa_tasks"
    tasks_to_process = tasks or list(URBANSOUND_TASKS)

    # snapshot_download → staging dir, then re-shard out of it.
    qa_patterns = [f"{task}/*.parquet" for task in tasks_to_process]
    staging = local_root / "_hf_qa_staging"
    if staging.exists() and force:
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    print(f"  fetching QA shards for {len(tasks_to_process)} task(s) → {staging}")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(staging),
        allow_patterns=qa_patterns,
    )

    for task in tasks_to_process:
        task_staging = staging / task
        if not task_staging.exists():
            print(f"    [warn] no shards downloaded for task={task}, skipping")
            continue
        for hub_split, local_split in URBANSOUND_SPLIT_HUB_TO_LOCAL.items():
            shards = sorted(task_staging.glob(f"{hub_split}-*.parquet"))
            if not shards:
                continue
            df = pl.concat([pl.read_parquet(p) for p in shards])
            n_total = len(df)
            n_written = 0
            for ctx_int_value, ctx_df in df.group_by("context_length_seconds"):
                # polars group_by yields (value,) tuples in newer versions; unwrap.
                ctx_int = int(
                    ctx_int_value[0] if isinstance(ctx_int_value, tuple) else ctx_int_value
                )
                if ctx_int not in URBANSOUND_CTX_DIR:
                    print(f"    [warn] {task}/{hub_split}: unknown ctx={ctx_int}, skipping")
                    continue
                ctx_name = URBANSOUND_CTX_DIR[ctx_int]
                if selected_ctxs and ctx_name not in selected_ctxs:
                    continue
                out_dir = qa_root / ctx_name / task / local_split
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / "data.parquet"
                if out_path.exists() and not force:
                    continue
                ctx_df.write_parquet(out_path)
                n_written += len(ctx_df)
            print(f"    [{task:22}/{local_split:5}] re-sharded {n_written}/{n_total} rows")

    shutil.rmtree(staging, ignore_errors=True)


def _download_urbansound_haystack(
    repo_id: str,
    local_root: Path,
    subsets: list[str] | None,
    dry_run: bool,
    force: bool,
    skip_audio: bool = False,
    skip_qa: bool = False,
) -> None:
    """Two-pass download with the audio/QA layout transforms documented above."""
    selected_ctxs, selected_tasks = _urbansound_partition_subsets(subsets)

    if not skip_audio:
        audio_patterns = _urbansound_audio_patterns(selected_ctxs)
        print(f"\n[pass 1] audio (~69 GB full; subset by ctxs={selected_ctxs or 'all'})")
        if dry_run:
            print(f"  [dry] snapshot_download patterns: {audio_patterns}")
        else:
            local_root.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(local_root),
                allow_patterns=audio_patterns,
            )
            _urbansound_move_audio_into_place(local_root, force=force)
            print("  audio in place under output/ + output_anomalies/")

    if not skip_qa:
        print(f"\n[pass 2] QA shards (re-shard by ctx into qa_tasks/)")
        if dry_run:
            tasks = selected_tasks or list(URBANSOUND_TASKS)
            print(f"  [dry] would download {len(tasks)} task config(s) and re-shard by ctx")
        else:
            _urbansound_reshard_qa(
                repo_id=repo_id,
                local_root=local_root,
                tasks=selected_tasks,
                selected_ctxs=selected_ctxs,
                force=force,
            )

HF_DATASETS = {
    "ts-haystack-cot": {
        "repo_id": "nz00shuuuu/capture24-ts-haystack-cot",
        "local_root": DATA_DIR / "capture24" / "ts_haystack" / "cot",
        "description": "TS-Haystack benchmark with chain-of-thought rationales",
        "exclude_prefixes": CORE_ARTIFACT_PREFIXES,
    },
    "ts-haystack-core": {
        "repo_id": "nz00shuuuu/capture24-ts-haystack-cot",
        "local_root": DATA_DIR / "capture24" / "ts_haystack",
        "description": "TS-Haystack core artifacts (timelines, bout index, transition matrix)",
        "only_prefixes": CORE_ARTIFACT_PREFIXES,
    },
    "capture24-classification": {
        "repo_id": "nz00shuuuu/capture24-classification",
        "local_root": DATA_DIR / "capture24" / "classification",
        "description": "Capture24 activity classification dataset",
    },
    "capture24-raw": {
        "repo_id": "nz00shuuuu/capture24-raw",
        "local_root": DATA_DIR / "capture24",
        "description": "Raw Capture24 sensor data (100Hz) + metadata",
    },
    "sleep-psg-raw": {
        "repo_id": "nz00shuuuu/sleep_psg_raw_npy",
        "local_root": DATA_DIR / "sleep_psg" / "training",
        "description": "Sleep PSG raw signals (.npy memmap), headers (.hea), and WFDB annotations (.arousal, -arousal.mat)",
    },
    "sleep-psg-ts-haystack": {
        "repo_id": "nz00shuuuu/sleep_psg_ts_haystack",
        "local_root": DATA_DIR / "sleep_psg" / "ts_haystack",
        "description": "Sleep PSG TS-Haystack QA artifacts (parquet tasks, participant split, timelines)",
    },
    "ltaf-raw": {
        "repo_id": "nz00shuuuu/ltaf-raw",
        "local_root": DATA_DIR / "ltafdb" / "training",
        "description": "LTAF raw ECG signals as float32 (N, 2) .npy memmaps per record + conversion manifest",
    },
    "ltaf-haystack": {
        "repo_id": "nz00shuuuu/ltaf-haystack",
        "local_root": DATA_DIR / "ltafdb" / "ltaf_haystack",
        "description": "LTAF-Haystack QA artifacts (natural-only parquet tasks, split manifest, timelines, bout index)",
    },
    "ltaf-haystack-fixed": {
        "repo_id": "nz00shuuuu/ltaf-haystack-fixed",
        "local_root": DATA_DIR / "ltafdb" / "ltaf_haystack",
        "description": "LTAF-Haystack QA artifacts with sub-second timestamp precision (HH:MM:SS.mmm) and aligned scoring thresholds",
    },
    "uk-dale-haystack": {
        "repo_id": "nz00shuuuu/uk-dale-haystack",
        "local_root": DATA_DIR / "uk_dale" / "uk_dale_haystack",
        "description": "UK-DALE-Haystack: long-context NILM QA benchmark (signals memmaps + 10 task families across 5 context lengths)",
    },
    "urbansound-haystack": {
        "repo_id": "nz00shuuuu/urbansound-haystack",
        "local_root": DATA_DIR / "audio_haystack",
        "description": "Urban-Sound-Haystack: 10-task long-context audio QA benchmark "
                       "(audio at output/ + output_anomalies/, QA at qa_tasks/)",
        # Custom downloader handles the two layout transforms — see
        # _download_urbansound_haystack docstring above.
        "download_fn": _download_urbansound_haystack,
    },
}

# Files to skip during download
SKIP_FILES = {".gitattributes", ".DS_Store"}


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

def list_repo_files(repo_id: str) -> list[str]:
    """List all files in a HuggingFace dataset repo."""
    api = HfApi()
    return api.list_repo_files(repo_id, repo_type="dataset")


def _get_top_prefix(filepath: str) -> str:
    """Get top-level directory or filename from a repo path."""
    return filepath.split("/")[0] if "/" in filepath else filepath


def filter_files(
    files: list[str],
    subsets: list[str] | None = None,
    exclude_prefixes: set[str] | None = None,
    only_prefixes: set[str] | None = None,
) -> list[str]:
    """
    Filter file list to only include relevant files.

    Args:
        files: All files in the repo
        subsets: If provided, only include files under these top-level directories
                 (e.g., ["100s", "2_56s"] for ts-haystack-cot, or
                  ["10s_50hz", "2_56s_50hz"] for capture24-classification)
        exclude_prefixes: Top-level prefixes to exclude (used to separate
                          core artifacts from CoT data in the same repo)
        only_prefixes: If set, only include files matching these top-level prefixes
    """
    filtered = []
    for f in files:
        basename = os.path.basename(f)

        # Skip system files
        if basename in SKIP_FILES:
            continue

        top_prefix = _get_top_prefix(f)

        # Exclude specific prefixes (e.g., core artifacts from CoT download)
        if exclude_prefixes and top_prefix in exclude_prefixes:
            continue

        # Only include specific prefixes (e.g., core artifacts only)
        if only_prefixes and top_prefix not in only_prefixes:
            continue

        # If subsets specified, only include files under those directories
        if subsets:
            if top_prefix not in subsets:
                continue

        filtered.append(f)
    return filtered


def download_dataset(
    dataset_key: str,
    subsets: list[str] | None = None,
    dry_run: bool = False,
    force: bool = False,
    skip_audio: bool = False,
    skip_qa: bool = False,
) -> None:
    """
    Download a dataset from HuggingFace Hub into the local data directory.

    Args:
        dataset_key: Key into HF_DATASETS dict
        subsets: Optional list of top-level subdirectories to download
        dry_run: If True, only print what would be downloaded
        force: If True, re-download even if files exist locally
        skip_audio: For datasets with a custom download_fn that supports it
                    (urbansound-haystack), skip the audio pass.
        skip_qa: Same, but skip the QA pass.
    """
    config = HF_DATASETS[dataset_key]
    repo_id = config["repo_id"]
    local_root = config["local_root"]

    print(f"\n{'=' * 60}")
    print(f"Dataset: {config['description']}")
    print(f"HF repo: {repo_id}")
    print(f"Local:   {local_root}")
    print(f"{'=' * 60}")

    # Datasets with a custom downloader (e.g. urbansound-haystack which has
    # to reshape Hub paths into the local layout) take their own code path.
    if "download_fn" in config:
        config["download_fn"](
            repo_id=repo_id,
            local_root=local_root,
            subsets=subsets,
            dry_run=dry_run,
            force=force,
            skip_audio=skip_audio,
            skip_qa=skip_qa,
        )
        return

    # List all files in the repo
    print(f"\nFetching file list from {repo_id}...")
    all_files = list_repo_files(repo_id)
    files = filter_files(
        all_files,
        subsets,
        exclude_prefixes=config.get("exclude_prefixes"),
        only_prefixes=config.get("only_prefixes"),
    )

    if not files:
        print("No files match the filter criteria.")
        return

    # Separate parquet data files from metadata
    parquet_files = [f for f in files if f.endswith(".parquet")]
    other_files = [f for f in files if not f.endswith(".parquet")]

    total_files = len(parquet_files) + len(other_files)
    print(f"Found {total_files} files ({len(parquet_files)} parquet, {len(other_files)} other)")

    if subsets:
        print(f"Filtering to subsets: {subsets}")

    # Show what would be downloaded
    if dry_run:
        print("\n[DRY RUN] Would download:")
        for f in files:
            local_path = local_root / f
            exists = local_path.exists()
            status = " (exists, would skip)" if exists and not force else ""
            print(f"  {f} → {local_path}{status}")
        return

    # Download files
    skipped = 0
    downloaded = 0
    errors = []

    for i, filepath in enumerate(files, 1):
        local_path = local_root / filepath

        # Skip if already exists (unless force)
        if local_path.exists() and not force:
            skipped += 1
            continue

        # Create parent directory
        local_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            print(f"  [{i}/{total_files}] Downloading {filepath}...")
            hf_hub_download(
                repo_id=repo_id,
                filename=filepath,
                repo_type="dataset",
                local_dir=str(local_root),
            )
            downloaded += 1
        except Exception as e:
            print(f"    ERROR: {e}")
            errors.append((filepath, str(e)))

    print(f"\nDone: {downloaded} downloaded, {skipped} skipped (already exist)")
    if errors:
        print(f"Errors ({len(errors)}):")
        for filepath, err in errors:
            print(f"  {filepath}: {err}")


def show_available_subsets(dataset_key: str) -> None:
    """Show available top-level subdirectories for a dataset."""
    config = HF_DATASETS[dataset_key]
    repo_id = config["repo_id"]

    print(f"\nAvailable subsets for {repo_id}:")
    all_files = list_repo_files(repo_id)

    # Get unique top-level directories
    top_dirs = set()
    for f in all_files:
        if "/" in f:
            top_dir = f.split("/")[0]
            if top_dir not in SKIP_FILES and not top_dir.startswith("."):
                top_dirs.add(top_dir)

    for d in sorted(top_dirs):
        n_files = sum(1 for f in all_files if f.startswith(d + "/") and f.endswith(".parquet"))
        print(f"  {d}/ ({n_files} parquet files)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Download TS-Haystack and Capture24 datasets from HuggingFace Hub.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download everything
  python scripts/data/download_from_hf.py

  # Download only TS-Haystack CoT QA samples
  python scripts/data/download_from_hf.py --dataset ts-haystack-cot

  # Download core artifacts (timelines, bout index) for dataset generation
  python scripts/data/download_from_hf.py --dataset ts-haystack-core

  # Download raw Capture24 sensor data
  python scripts/data/download_from_hf.py --dataset capture24-raw

  # Download specific context lengths
  python scripts/data/download_from_hf.py --dataset ts-haystack-cot --subsets 100s 2_56s

  # Show available subsets
  python scripts/data/download_from_hf.py --dataset ts-haystack-cot --list-subsets

  # Dry run
  python scripts/data/download_from_hf.py --dry-run

  # Force re-download
  python scripts/data/download_from_hf.py --force
        """,
    )
    parser.add_argument(
        "--dataset",
        choices=list(HF_DATASETS.keys()) + ["all"],
        default="all",
        help="Which dataset to download (default: all)",
    )
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=None,
        help="Only download specific top-level subdirectories "
             "(e.g., '100s 2_56s' for ts-haystack-cot, '10s_50hz' for classification)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be downloaded without downloading",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist locally",
    )
    parser.add_argument(
        "--list-subsets",
        action="store_true",
        help="List available subsets (top-level directories) and exit",
    )
    parser.add_argument(
        "--skip-audio",
        action="store_true",
        help="urbansound-haystack only: skip the audio download pass.",
    )
    parser.add_argument(
        "--skip-qa",
        action="store_true",
        help="urbansound-haystack only: skip the QA parquet pass.",
    )

    args = parser.parse_args()

    # Determine which datasets to process
    if args.dataset == "all":
        dataset_keys = list(HF_DATASETS.keys())
    else:
        dataset_keys = [args.dataset]

    # List subsets mode
    if args.list_subsets:
        for key in dataset_keys:
            show_available_subsets(key)
        return

    # Download
    for key in dataset_keys:
        download_dataset(
            dataset_key=key,
            subsets=args.subsets,
            dry_run=args.dry_run,
            force=args.force,
            skip_audio=args.skip_audio,
            skip_qa=args.skip_qa,
        )

    print("\n" + "=" * 60)
    print("Download complete!")
    print(f"Data directory: {DATA_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
