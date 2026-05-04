#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-4.0
"""
Convert Audio-Haystack soundscape WAVs to per-file float32 .npy sidecars.

Motivation
----------
``soundfile.read("soundscape.wav", dtype="float32")`` decodes PCM_32 → float32
and reads the whole file into memory on every dataloader access. Cold reads
for a 1 h WAV (230 MB) take ~35 s; warm reads still take ~275 ms because of
the int32→float32 conversion. With WAV pool > OS page cache (~38 GB total
across all bins) and 4 dataloader workers, the GPU stalls bursty-style
between samples.

This script writes a sibling ``soundscape.npy`` (float32, shape (L,) for mono
or (L, C) for multi-channel) next to each ``soundscape.wav``. The QA loader
prefers the .npy via ``np.load(mmap_mode='r')`` — zero-copy, page-cache
friendly, no decode at runtime. ~1 ms per access vs ~35 000 ms cold.

Usage
-----
    .venv/bin/python3 scripts/data/audio_haystack/convert_wavs_to_mmap.py \\
        data/audio_haystack/output

Idempotent: existing .npy sidecars with matching frame count are skipped.

Disk cost: PCM_32 WAVs become same-width float32 .npy + ~128 B numpy header,
so total ≈ doubled audio footprint.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf


def _convert_one(wav_path: Path, force: bool) -> tuple[bool, str]:
    """Return (converted, reason). converted=False means skipped."""
    npy_path = wav_path.with_suffix(".npy")
    info = sf.info(str(wav_path))
    if not force and npy_path.exists():
        try:
            mm = np.load(str(npy_path), mmap_mode="r")
            if mm.shape[0] == info.frames and mm.dtype == np.float32:
                return False, "skip (sidecar matches)"
        except Exception:
            pass  # fall through and rewrite
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if sr != info.samplerate:
        return False, f"sr mismatch ({sr} vs info {info.samplerate})"
    tmp = npy_path.with_name(npy_path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, audio)  # file-handle form: no auto .npy suffix
    tmp.replace(npy_path)
    return True, f"wrote {audio.shape} float32"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="Audio root containing <ctx>/<split>/<idx>/soundscape.wav")
    ap.add_argument("--force", action="store_true", help="Rewrite sidecars even if they look up-to-date.")
    ap.add_argument("--glob", default="**/soundscape.wav", help="Override the WAV discovery glob.")
    args = ap.parse_args()

    root: Path = args.root.resolve()
    if not root.exists():
        print(f"ERROR: {root} does not exist", file=sys.stderr)
        sys.exit(2)

    wavs = sorted(root.glob(args.glob))
    if not wavs:
        print(f"No WAVs matched {root}/{args.glob}")
        sys.exit(0)

    print(f"Found {len(wavs)} WAVs under {root}")
    n_done = n_skip = n_err = 0
    t0 = time.perf_counter()
    for i, wav in enumerate(wavs, 1):
        try:
            converted, reason = _convert_one(wav, args.force)
        except Exception as e:  # noqa: BLE001
            n_err += 1
            print(f"  [{i}/{len(wavs)}] FAIL {wav}: {e!r}")
            continue
        if converted:
            n_done += 1
        else:
            n_skip += 1
        if i % 100 == 0 or i == len(wavs):
            dt = time.perf_counter() - t0
            print(f"  [{i}/{len(wavs)}] {wav.relative_to(root)}: {reason}  (elapsed {dt:.1f}s)")

    print(f"\nDone: converted={n_done} skipped={n_skip} errors={n_err} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
