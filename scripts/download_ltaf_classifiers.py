#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Download the LTAF ECG beat (HTF) and rhythm (RhythmResNet1D) classifier
checkpoints from Hugging Face into ``checkpoints/ltaf/``.

HF models
---------
- ``rmxjck/ltaf-ecg-beats-classifier-htf``  → 1.14 M params, 2 s beat windows
- ``rmxjck/ltaf-ecg-rhythm-classifier``     → 8.79 M params, 10 s rhythm windows

Both repos publish a single ``best_classifier.pt`` (the same filename the
training scripts write locally). This script calls ``hf_hub_download`` with
``local_dir=<target>`` so the files land directly under
``checkpoints/ltaf/{beats_htf,rhythm_resnet1d}/best_classifier.pt``.

Usage:
    python scripts/download_ltaf_classifiers.py
    python scripts/download_ltaf_classifiers.py --which rhythm
    python scripts/download_ltaf_classifiers.py --output-root my_ckpts/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BEAT_REPO = "rmxjck/ltaf-ecg-beats-classifier-htf"
RHYTHM_REPO = "rmxjck/ltaf-ecg-rhythm-classifier"
CHECKPOINT_FILENAME = "best_classifier.pt"

DEFAULT_OUTPUT_ROOT = Path("checkpoints") / "ltaf"


def _download(repo_id: str, target_dir: Path, filename: str = CHECKPOINT_FILENAME) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("ERROR: huggingface_hub is required. Install with: pip install huggingface_hub")
        sys.exit(1)

    target_dir.mkdir(parents=True, exist_ok=True)
    dst = target_dir / filename
    if dst.exists():
        print(f"[skip] {dst} already exists")
        return dst

    print(f"[hf]  {repo_id}/{filename}  ->  {dst}")
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(target_dir),
    )
    path = Path(path).resolve()
    print(f"       downloaded: {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--which", choices=["both", "beat", "rhythm"], default="both")
    ap.add_argument("--output-root", type=str, default=str(DEFAULT_OUTPUT_ROOT),
                    help=f"Base dir for downloads (default: {DEFAULT_OUTPUT_ROOT})")
    args = ap.parse_args()

    root = Path(args.output_root)
    if args.which in ("both", "beat"):
        _download(BEAT_REPO, root / "beats_htf")
    if args.which in ("both", "rhythm"):
        _download(RHYTHM_REPO, root / "rhythm_resnet1d")


if __name__ == "__main__":
    main()
