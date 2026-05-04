#!/usr/bin/env python3
"""Synthesize TS-Haystack-Audio soundscapes with Scaper.

Per-soundscape parameters follow the dataset spec:
  - duration: target context length in seconds
  - background: uniform over 4 scenes (home, residential_area, city_center, park)
                source_time uniform within the scene's concat file
  - n_events  : uniform over [max(1, 0.5*minutes), 12*minutes]
  - label     : uniform over 9 UrbanSound8K classes (gun_shot dropped)
  - source_file       : uniform over clips of chosen class
  - event_time        : uniform [0, duration]
  - event_duration    : uniform [1.0, 8.0] s (capped by clip length)
  - snr               : uniform [6, 20] dB above background
  - pitch_shift       : uniform [-1.0, 1.0] semitones
  - time_stretch      : uniform [0.95, 1.05]
  - reverb            : 0.1 (mild global reverb)
  - ref_db            : -50

Per-soundscape output (under <out_root>/<context_dir>/<index>/):
  - soundscape.wav    : 16 kHz mono synthesis
  - soundscape.jams   : full Scaper annotation (event_time, duration, label,
                        source_file, transformations, etc.)
  - soundscape.txt    : Audacity-style label file (start\tend\tlabel)

A per-context manifest.csv summarizes seed, n_events, scene, and durations.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import random
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np
import scaper
import soundfile as sf

# ---------------------------------------------------------------------------
# Streaming mix monkey-patch
#
# scaper 1.6.5's `_generate_audio` pads every event to the full soundscape
# duration and appends it to a list, then sums the list. For long contexts
# with many events this is O(events × duration) memory and OOMs (a 30 min
# soundscape with ~360 events at 16 kHz mono float64 needs ~83 GB). We
# replace it with a streaming mix that maintains a single soundscape buffer
# and accumulates each event in-place. Algorithm and per-event transforms
# (pitch_shift, time_stretch, LUFS gain, fades) match scaper's exactly.
# ---------------------------------------------------------------------------
def _patch_scaper_streaming_mix() -> None:
    import sox
    import tempfile as _tempfile
    import warnings as _warnings
    import logging as _logging
    from scaper.core import _set_temp_logging_level, _close_temp_files
    from scaper.audio import get_integrated_lufs, peak_normalize
    from scaper.scaper_exceptions import ScaperError
    from scaper.scaper_warnings import ScaperWarning

    def _streaming_generate_audio(
        self,
        audio_path,
        ann,
        reverb=None,
        fix_clipping=False,
        peak_normalization=False,
        quick_pitch_time=False,
        save_isolated_events=False,
        isolated_events_path=None,
        disable_sox_warnings=True,
    ):
        if ann.namespace != "scaper":
            raise ScaperError(
                "Annotation namespace must be scaper, found: {:s}".format(ann.namespace)
            )
        if save_isolated_events:
            raise NotImplementedError(
                "Streaming mix patch does not support save_isolated_events"
            )

        temp_logging_level = "CRITICAL" if disable_sox_warnings else _logging.getLogger().level
        scale_factor = 1.0
        ref_db_change = 0.0
        duration_in_samples = int(self.duration * self.sr)
        soundscape_audio = np.zeros((duration_in_samples, self.n_channels), dtype=np.float64)

        with _set_temp_logging_level(temp_logging_level):
            for e in ann.data:
                role = e.value["role"]
                src = e.value["source_file"]
                event_sr = sf.info(src).samplerate
                src_dur = sf.info(src).duration

                if role == "background":
                    ntiles = int(max(self.duration // src_dur + 1, 1))
                    start = int(e.value["source_time"] * event_sr)
                    stop = int((e.value["source_time"] + e.value["event_duration"]) * event_sr)
                    event_audio, _ = sf.read(src, always_2d=True, start=start, stop=stop)
                    event_audio = np.tile(event_audio, (ntiles, 1))[:stop]
                    tfm = sox.Transformer()
                    tfm.convert(samplerate=self.sr, n_channels=self.n_channels, bitdepth=None)
                    tfm.set_output_format(rate=self.sr, channels=self.n_channels)
                    event_audio = tfm.build_array(input_array=event_audio, sample_rate_in=event_sr)
                    event_audio = event_audio.reshape(-1, self.n_channels)
                    bg_lufs = get_integrated_lufs(event_audio, self.sr)
                    gain = self.ref_db - bg_lufs
                    event_audio = np.exp(gain * np.log(10) / 20) * event_audio
                    event_audio = event_audio[:duration_in_samples]
                    n = event_audio.shape[0]
                    soundscape_audio[:n] += event_audio
                    continue

                if role != "foreground":
                    raise ScaperError(f"Unsupported event role: {role}")

                tfm = sox.Transformer()
                tfm.convert(samplerate=self.sr, n_channels=self.n_channels, bitdepth=None)
                tfm.set_output_format(rate=self.sr, channels=self.n_channels)
                if e.value["pitch_shift"] is not None:
                    tfm.pitch(e.value["pitch_shift"], quick=quick_pitch_time)
                if e.value["time_stretch"] is not None:
                    factor = 1.0 / float(e.value["time_stretch"])
                    tfm.tempo(factor, audio_type="s", quick=quick_pitch_time)

                start = int(e.value["source_time"] * event_sr)
                stop = int((e.value["source_time"] + e.value["event_duration"]) * event_sr)
                event_audio, _ = sf.read(src, always_2d=True, start=start, stop=stop)
                event_audio = tfm.build_array(input_array=event_audio, sample_rate_in=event_sr)
                event_audio = event_audio.reshape(-1, self.n_channels)

                fg_lufs = get_integrated_lufs(event_audio, self.sr)
                gain = self.ref_db + e.value["snr"] - fg_lufs
                event_audio = np.exp(gain * np.log(10) / 20) * event_audio

                if self.fade_in_len > 0:
                    n_fi = int(self.fade_in_len * self.sr)
                    win = np.sin(np.linspace(0, np.pi / 2, n_fi))[..., None]
                    event_audio[:n_fi] *= win
                if self.fade_out_len > 0:
                    n_fo = int(self.fade_out_len * self.sr)
                    win = np.sin(np.linspace(np.pi / 2, 0, n_fo))[..., None]
                    event_audio[-n_fo:] *= win

                prepad = int(self.sr * e.value["event_time"])
                if prepad >= duration_in_samples:
                    continue
                avail = duration_in_samples - prepad
                if event_audio.shape[0] > avail:
                    event_audio = event_audio[:avail]
                soundscape_audio[prepad : prepad + event_audio.shape[0]] += event_audio

            max_sample = float(np.max(np.abs(soundscape_audio)))
            clipping = max_sample > 1.0
            if clipping:
                _warnings.warn("Soundscape audio is clipping!", ScaperWarning)

            if peak_normalization or (clipping and fix_clipping):
                if max_sample > 0:
                    scale_factor = 1.0 / max_sample
                    soundscape_audio *= scale_factor
                    ref_db_change = 20 * np.log10(scale_factor)

            if reverb is not None:
                tfm = sox.Transformer()
                tfm.reverb(reverberance=reverb * 100)
                soundscape_audio = tfm.build_array(
                    input_array=soundscape_audio, sample_rate_in=self.sr
                )

            soundscape_audio = soundscape_audio.reshape(-1, self.n_channels)

            if audio_path is not None:
                sf.write(audio_path, soundscape_audio, self.sr, subtype="PCM_32")

        # event_audio_list intentionally empty — the streaming mix throws away
        # per-event arrays. scaper.generate() never inspects this list when
        # save_isolated_events=False, so returning [] is safe for our use.
        return soundscape_audio, [], scale_factor, ref_db_change

    scaper.Scaper._generate_audio = _streaming_generate_audio


_patch_scaper_streaming_mix()

# ---------------------------------------------------------------------------
# Spec constants
# ---------------------------------------------------------------------------

DEFAULT_FG = Path("data/audio_haystack/source/foreground")
DEFAULT_BG = Path("data/audio_haystack/source/background")
DEFAULT_ANOM = Path("data/audio_haystack/source/anomalies")
DEFAULT_OUT_NORMAL = Path("data/audio_haystack/output")
DEFAULT_OUT_ANOMALY = Path("data/audio_haystack/output_anomalies")
# Back-compat alias used elsewhere in the file before the two-pool split.
DEFAULT_OUT = DEFAULT_OUT_NORMAL

# Two-pool design:
#  - mode="normal"   → existing pool, p_anomaly forced to 0; the 8 normal
#                      tasks AND the negative side of anomaly_detection draw
#                      from here.
#  - mode="anomaly"  → separate pool, p_anomaly forced to 1.0; the positive
#                      side of anomaly_detection AND all of
#                      anomaly_localization draw from here.
# Anomaly classes share train/val/test splits (the data budget is too small
# to hold any out — ~24 train clips/class), but source clips are always
# fold-stratified so individual recordings never cross splits.
MODE_NORMAL = "normal"
MODE_ANOMALY = "anomaly"
# Anomaly SNR slightly higher than urban events so they sit clearly above
# the background — they are by definition unusual sounds.
ANOMALY_SNR_RANGE_DB = (10.0, 22.0)
# Anomalies use natural envelopes (not silence-stripped); cap event_duration
# at 6 s so a single anomaly never dominates the recording.
ANOMALY_EVENT_DURATION_RANGE_S = (0.4, 6.0)

# Map context length (seconds) → output subdirectory name
CONTEXT_DIRS: dict[int, str] = {
    100: "100s",
    900: "15min",
    1800: "30min",
    3600: "1h",
}

# Synthesis params
SAMPLE_RATE = 16000
REF_DB = -50
REVERB = 0.1
EVENT_DURATION_RANGE_S = (1.0, 8.0)
SNR_RANGE_DB = (6.0, 20.0)
PITCH_RANGE_SEMITONES = (-1.0, 1.0)
TIME_STRETCH_RANGE = (0.95, 1.05)


@dataclass
class GenSpec:
    index: int
    duration_s: int
    n_events: int
    seed: int
    bg_scene: str
    bg_source_time: float
    split: str
    excluded_classes: tuple[str, ...]   # classes to be excluded from FG sampling
    included_classes: tuple[str, ...]   # complement; what Scaper actually sees
    # Anomaly insertion (set by `_build_specs`). When `anomaly_label` is None
    # the soundscape is a negative for the anomaly tasks. Otherwise the named
    # OOV clip is inserted at `anomaly_event_time` for `anomaly_event_duration`s.
    anomaly_label: str | None = None
    anomaly_source_file: str | None = None
    anomaly_event_time: float = 0.0
    anomaly_event_duration: float = 0.0
    anomaly_snr: float = 0.0


def _ensure_dirs(*paths: Path) -> None:
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


def sample_n_events(duration_s: int, rng: random.Random) -> int:
    """Spec: ('uniform', max(1, 0.5*minutes), 12*minutes); take int(round(.))."""
    minutes = duration_s / 60.0
    lo = max(1.0, 0.5 * minutes)
    hi = max(lo + 1, 12.0 * minutes)
    return max(1, int(round(rng.uniform(lo, hi))))


# Number of classes to exclude from FG sampling for a given soundscape, sampled
# uniformly. ~0 → no controlled negatives; ~3 → 3 guaranteed negatives. Average
# 1.5 negatives/soundscape is enough to balance the existence task at long
# contexts where natural absence is essentially impossible.
EXCLUDED_CLASS_COUNTS = (0, 1, 2, 3)


def _list_fg_classes(fg_split_root: Path) -> list[str]:
    """Return the 9 UrbanSound8K classes present under fg_split_root."""
    return sorted(
        d.name
        for d in fg_split_root.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )


def _bg_sources(bg_root: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for scene_dir in sorted(bg_root.iterdir()):
        if not scene_dir.is_dir():
            continue
        cands = sorted(scene_dir.glob("*_concat.wav"))
        if not cands:
            continue
        out[scene_dir.name] = cands[0]
    return out


def _bg_durations(bg_paths: dict[str, Path]) -> dict[str, float]:
    return {
        scene: float(sf.info(str(p)).duration)
        for scene, p in bg_paths.items()
    }


def _make_merged_fg_root(fg_root: Path, anom_root: Path | None) -> tuple[Path, bool]:
    """Build a temp dir with symlinks to fg + anomaly class subdirs.

    Scaper's `add_event(label=("const", X))` validates X against subdirs of
    `fg_path`. Anomaly classes live under a separate root so Scaper would
    reject them. We materialise a transient parent that contains symlinks to
    every class subdir from BOTH banks, then pass that to Scaper. The
    urban-9 list is still what the *random* foreground sampler is allowed
    to draw from (via `included` in `add_event`), so this only affects
    Scaper's label-validation step.

    Returns ``(merged_root, owned)``. ``owned=True`` means the caller created
    the temp dir and is responsible for ``shutil.rmtree`` at the end.
    """
    if anom_root is None or not anom_root.exists():
        return fg_root, False
    tmp = Path(tempfile.mkdtemp(prefix="audio_hs_fg_merged_"))
    for src in fg_root.iterdir():
        if src.is_dir() and not src.name.startswith("."):
            (tmp / src.name).symlink_to(src.resolve())
    for src in anom_root.iterdir():
        if src.is_dir() and not src.name.startswith("."):
            link = tmp / src.name
            if link.exists():
                # Anomaly class name collides with an urban-9 class — should
                # never happen with the current bank but guard against it.
                continue
            link.symlink_to(src.resolve())
    return tmp, True


def _list_anomaly_classes(anom_split_root: Path) -> list[str]:
    """Return anomaly class names available under <anom_root>/<split>/."""
    if not anom_split_root.exists():
        return []
    return sorted(
        d.name
        for d in anom_split_root.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )


def _list_anomaly_clips(anom_split_root: Path) -> dict[str, list[Path]]:
    """Return ``{class_name: [clip_path, ...]}`` from preprocessed anomalies."""
    out: dict[str, list[Path]] = {}
    for cls in _list_anomaly_classes(anom_split_root):
        clips = sorted((anom_split_root / cls).glob("*.wav"))
        if clips:
            out[cls] = clips
    return out


def _build_specs(
    duration_s: int,
    n_soundscapes: int,
    base_seed: int,
    bg_paths: dict[str, Path],
    bg_durations: dict[str, float],
    split: str,
    all_fg_classes: list[str],
    anomaly_clips: dict[str, list[Path]],
    p_anomaly: float,
) -> list[GenSpec]:
    rng = random.Random(base_seed)
    scenes = sorted(bg_paths.keys())
    anomaly_classes = sorted(anomaly_clips.keys())
    specs: list[GenSpec] = []
    for i in range(n_soundscapes):
        seed = rng.randint(0, 2**31 - 1)
        sub_rng = random.Random(seed)
        scene = sub_rng.choice(scenes)
        bg_dur = bg_durations[scene]
        # Leave headroom so source_time + duration <= bg_dur. Scaper would
        # otherwise tile the bg internally; we'd rather pull a clean slice.
        max_source_time = max(0.0, bg_dur - duration_s - 1.0)
        bg_source_time = sub_rng.uniform(0.0, max_source_time)
        n_events = sample_n_events(duration_s, sub_rng)

        # Sample N classes to exclude from this soundscape, then take complement.
        # Cap at len(all_fg_classes) - 1 so at least one class remains available.
        n_excluded = sub_rng.choice(EXCLUDED_CLASS_COUNTS)
        n_excluded = min(n_excluded, max(0, len(all_fg_classes) - 1))
        excluded = tuple(sorted(sub_rng.sample(all_fg_classes, n_excluded)))
        included = tuple(c for c in all_fg_classes if c not in excluded)

        # Anomaly insertion (Bernoulli p_anomaly). When triggered, pick a
        # class uniformly, then a clip within that class; the actual clip
        # length sets the upper bound on event_duration so we never request
        # more audio than the source provides.
        anom_label: str | None = None
        anom_source: str | None = None
        anom_event_time = 0.0
        anom_event_duration = 0.0
        anom_snr = 0.0
        if anomaly_classes and sub_rng.random() < p_anomaly:
            anom_label = sub_rng.choice(anomaly_classes)
            anom_clip = sub_rng.choice(anomaly_clips[anom_label])
            anom_source = str(anom_clip)
            try:
                clip_dur = float(sf.info(str(anom_clip)).duration)
            except Exception:
                clip_dur = ANOMALY_EVENT_DURATION_RANGE_S[0]
            max_dur = min(ANOMALY_EVENT_DURATION_RANGE_S[1], clip_dur)
            min_dur = min(ANOMALY_EVENT_DURATION_RANGE_S[0], max_dur)
            anom_event_duration = sub_rng.uniform(min_dur, max_dur)
            # Place the anomaly somewhere within the soundscape; leave headroom
            # so it ends before the soundscape ends.
            latest_start = max(0.0, float(duration_s) - anom_event_duration - 0.1)
            anom_event_time = sub_rng.uniform(0.0, latest_start)
            anom_snr = sub_rng.uniform(*ANOMALY_SNR_RANGE_DB)

        specs.append(
            GenSpec(
                index=i,
                duration_s=duration_s,
                n_events=n_events,
                seed=seed,
                bg_scene=scene,
                bg_source_time=bg_source_time,
                split=split,
                excluded_classes=excluded,
                included_classes=included,
                anomaly_label=anom_label,
                anomaly_source_file=anom_source,
                anomaly_event_time=anom_event_time,
                anomaly_event_duration=anom_event_duration,
                anomaly_snr=anom_snr,
            )
        )
    return specs


def _generate_one(
    spec: GenSpec,
    fg_root: Path,
    bg_root: Path,
    out_dir: Path,
) -> dict:
    """Run one Scaper synthesis. Returns a dict for the manifest.

    `fg_root` here points to the per-split foreground bank
    (e.g. data/audio_haystack/source/foreground/train) so Scaper only sees clips
    belonging to that split — no cross-split source-clip leakage.
    """
    sample_dir = out_dir / f"{spec.index:06d}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    audio_path = sample_dir / "soundscape.wav"
    jams_path = sample_dir / "soundscape.jams"
    txt_path = sample_dir / "soundscape.txt"

    # Scaper internally uses numpy.random; re-seeding both keeps reproducibility.
    np.random.seed(spec.seed)
    random.seed(spec.seed)

    sc = scaper.Scaper(
        duration=float(spec.duration_s),
        fg_path=str(fg_root),
        bg_path=str(bg_root),
        random_state=spec.seed,
    )
    sc.ref_db = REF_DB
    sc.sr = SAMPLE_RATE

    sc.add_background(
        label=("const", spec.bg_scene),
        source_file=("const", str(bg_root / spec.bg_scene / f"{spec.bg_scene}_concat.wav")),
        source_time=("const", float(spec.bg_source_time)),
    )

    # Restrict label sampling to the included classes for this soundscape so
    # excluded classes are *acoustically guaranteed absent*. Scaper resolves
    # ('choose', [labels]) by uniform sampling over labels.
    included = list(spec.included_classes)
    for _ in range(spec.n_events):
        sc.add_event(
            label=("choose", included),
            source_file=("choose", []),
            source_time=("const", 0.0),  # foreground clips already silence-stripped
            event_time=("uniform", 0.0, float(spec.duration_s)),
            event_duration=("uniform", *EVENT_DURATION_RANGE_S),
            snr=("uniform", *SNR_RANGE_DB),
            pitch_shift=("uniform", *PITCH_RANGE_SEMITONES),
            time_stretch=("uniform", *TIME_STRETCH_RANGE),
        )

    # Anomaly insertion. Scaper accepts arbitrary `label` / `source_file`
    # constants, so the anomaly clip enters the JAMS event list as a
    # foreground event with role="foreground"; downstream code distinguishes
    # it via the sandbox.audio_haystack.anomalies entry (see below) and via
    # the fact that its label is not in the urban-9 vocabulary. Pitch shift
    # and time stretch are disabled so the anomaly stays close to its
    # natural acoustic shape.
    if spec.anomaly_label is not None and spec.anomaly_source_file is not None:
        sc.add_event(
            label=("const", spec.anomaly_label),
            source_file=("const", spec.anomaly_source_file),
            source_time=("const", 0.0),
            event_time=("const", float(spec.anomaly_event_time)),
            event_duration=("const", float(spec.anomaly_event_duration)),
            snr=("const", float(spec.anomaly_snr)),
            pitch_shift=None,
            time_stretch=None,
        )

    t0 = time.time()
    sc.generate(
        audio_path=str(audio_path),
        jams_path=str(jams_path),
        txt_path=str(txt_path),
        reverb=REVERB,
        allow_repeated_label=True,
        allow_repeated_source=True,
        fix_clipping=True,
        disable_sox_warnings=True,
        disable_instantiation_warnings=True,
    )
    elapsed = time.time() - t0

    # Stash the controlled-exclusion metadata + anomaly payload directly on the
    # JAMS sandbox so the QA-gen pipeline can read it back without re-running
    # synthesis logic. Anomaly events are *not* counted in emitted_labels —
    # they're a separate channel because they're explicitly out-of-vocabulary.
    n_emitted = 0
    emitted_labels: set[str] = set()
    anomaly_label_set = {spec.anomaly_label} if spec.anomaly_label else set()
    anomalies: list[dict] = []
    if jams_path.exists():
        import jams as _jams

        jam = _jams.load(str(jams_path))
        ann = jam.search(namespace="scaper")[0]
        for obs in ann.data:
            v = obs.value or {}
            if v.get("role") != "foreground":
                continue
            label = v.get("label")
            # The anomaly event sits in the same data list; identify it by
            # exact (label, source_file, event_time) match against the spec.
            is_anomaly = (
                spec.anomaly_label is not None
                and label == spec.anomaly_label
                and v.get("source_file") == spec.anomaly_source_file
                and abs(float(v.get("event_time", -1.0)) - float(spec.anomaly_event_time)) < 1e-6
            )
            if is_anomaly:
                anomalies.append(
                    {
                        "label": str(label),
                        "source_file": str(v["source_file"]),
                        "event_time": float(v["event_time"]),
                        "event_duration": float(v["event_duration"]),
                        "snr": float(v.get("snr", 0.0)),
                    }
                )
                continue
            n_emitted += 1
            if label not in anomaly_label_set:
                emitted_labels.add(label)
        ann.sandbox.audio_haystack = {
            "split": spec.split,
            "excluded_classes": list(spec.excluded_classes),
            "included_classes": list(spec.included_classes),
            "emitted_labels": sorted(emitted_labels),
            "anomalies": anomalies,
            "soundscape_seed": spec.seed,
            "context_seconds": spec.duration_s,
        }
        jam.save(str(jams_path))

    return {
        **asdict(spec),
        "audio_path": str(audio_path.relative_to(out_dir.parent.parent.parent)),
        "n_emitted_events": n_emitted,
        "n_emitted_labels": len(emitted_labels),
        "synth_seconds": round(elapsed, 2),
    }


def _worker(spec: GenSpec, fg_root: str, bg_root: str, out_dir: str) -> dict:
    try:
        return _generate_one(GenSpec(**asdict(spec)) if not isinstance(spec, GenSpec) else spec,
                             Path(fg_root), Path(bg_root), Path(out_dir))
    except Exception as e:  # don't let one bad spec kill the pool
        return {"index": spec.index, "duration_s": spec.duration_s, "error": repr(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fg-root", type=Path, default=DEFAULT_FG,
                    help="Foreground bank root. Per-split subdirs <fg_root>/<split>/<class>/ "
                         "are expected (after preprocess_foreground.py).")
    ap.add_argument("--bg-root", type=Path, default=DEFAULT_BG)
    ap.add_argument(
        "--anom-root",
        type=Path,
        default=DEFAULT_ANOM,
        help="Anomaly bank root. Per-split subdirs <anom_root>/<split>/<class>/ "
             "are expected (after preprocess_anomalies.py). Required when "
             "--mode anomaly; ignored when --mode normal.",
    )
    ap.add_argument(
        "--mode",
        choices=[MODE_NORMAL, MODE_ANOMALY],
        default=MODE_NORMAL,
        help=(
            "Which pool to synthesise. 'normal' (default) emits anomaly-free "
            "soundscapes used by the 8 baseline tasks and the negative side of "
            "anomaly_detection; 'anomaly' emits soundscapes each containing one "
            "guaranteed anomaly event, used as the positive pool for the two "
            "anomaly tasks. Mode also selects the default --out-root."
        ),
    )
    ap.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help=(
            "Output root. Defaults to data/audio_haystack/output for --mode normal "
            "and data/audio_haystack/output_anomalies for --mode anomaly. Pass "
            "explicitly to override."
        ),
    )
    ap.add_argument(
        "--split",
        choices=["train", "val", "test"],
        required=True,
        help="Which split's foreground bank to draw from. Output goes to "
             "<out_root>/<context>/<split>/<idx>/.",
    )
    ap.add_argument(
        "--contexts",
        nargs="+",
        type=int,
        default=list(CONTEXT_DIRS.keys()),
        help="Context lengths in seconds to generate.",
    )
    ap.add_argument(
        "--n-per-context",
        type=int,
        nargs="+",
        required=True,
        help="Soundscapes per context (one int per --contexts entry, or a single int reused).",
    )
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    ap.add_argument("--base-seed", type=int, default=20260502)
    ap.add_argument("--clean", action="store_true",
                    help="Wipe each (context, split) dir first")
    args = ap.parse_args()

    fg_root = (args.fg_root / args.split).resolve()
    bg_root = args.bg_root.resolve()
    anom_root = (args.anom_root / args.split).resolve() if args.anom_root else None
    out_root_default = (
        DEFAULT_OUT_ANOMALY if args.mode == MODE_ANOMALY else DEFAULT_OUT_NORMAL
    )
    out_root = (args.out_root if args.out_root is not None else out_root_default).resolve()
    # Mode dictates p_anomaly: normal pool = 0 (clean), anomaly pool = 1.0
    # (every soundscape must contain exactly one anomaly).
    p_anomaly = 1.0 if args.mode == MODE_ANOMALY else 0.0
    if args.mode == MODE_ANOMALY and anom_root is None:
        sys.exit("--mode anomaly requires --anom-root")
    if not fg_root.exists():
        sys.exit(f"per-split foreground root missing: {fg_root} — "
                 "did you re-run preprocess_foreground.py?")
    if not bg_root.exists():
        sys.exit(f"background root missing: {bg_root}")
    out_root.mkdir(parents=True, exist_ok=True)

    fg_classes = _list_fg_classes(fg_root)
    if len(fg_classes) < 2:
        sys.exit(f"per-split foreground bank has <2 classes: {fg_classes}")
    print(f"[info] split={args.split} fg_classes={fg_classes}")

    anomaly_clips = _list_anomaly_clips(anom_root) if anom_root else {}
    if args.mode == MODE_ANOMALY:
        if not anomaly_clips:
            sys.exit(f"--mode anomaly but no clips found at {anom_root}")
        sizes = {k: len(v) for k, v in anomaly_clips.items()}
        print(f"[info] mode=anomaly out_root={out_root} bank={sizes}")
    else:
        if anomaly_clips:
            anomaly_clips = {}
        print(f"[info] mode=normal out_root={out_root} (no anomalies)")

    # In anomaly mode, hand Scaper a temp parent that knows about both class
    # banks so it accepts `add_event(label=("const", "glass_breaking"))`.
    scaper_fg_root, _own_tmp_fg = _make_merged_fg_root(
        fg_root, anom_root if args.mode == MODE_ANOMALY else None
    )

    if len(args.n_per_context) == 1:
        counts = [args.n_per_context[0]] * len(args.contexts)
    elif len(args.n_per_context) == len(args.contexts):
        counts = list(args.n_per_context)
    else:
        sys.exit(
            f"--n-per-context length {len(args.n_per_context)} doesn't match --contexts length {len(args.contexts)}"
        )

    bg_paths = _bg_sources(bg_root)
    if not bg_paths:
        sys.exit(f"no scene concats found under {bg_root}")
    bg_durations = _bg_durations(bg_paths)
    print(f"[info] bg scenes: {bg_paths.keys()}; durations: { {k: round(v, 1) for k, v in bg_durations.items()} }")

    summary = {}
    for ctx_s, n_per in zip(args.contexts, counts):
        if ctx_s not in CONTEXT_DIRS:
            sys.exit(f"unsupported context length {ctx_s}; known={list(CONTEXT_DIRS)}")
        # Check bg can host this context.
        for scene, dur in bg_durations.items():
            if dur < ctx_s + 1:
                sys.exit(f"scene {scene} dur {dur:.1f}s < context {ctx_s}s — re-run preprocess_background")
        ctx_dir = out_root / CONTEXT_DIRS[ctx_s] / args.split
        if args.clean and ctx_dir.exists():
            shutil.rmtree(ctx_dir)
        ctx_dir.mkdir(parents=True, exist_ok=True)

        # Different split → different base seed contribution so the same
        # soundscape index in train vs val/test gets different RNG streams.
        split_seed_offset = {"train": 0, "val": 1_000_000, "test": 2_000_000}[args.split]
        specs = _build_specs(
            duration_s=ctx_s,
            n_soundscapes=n_per,
            base_seed=args.base_seed + ctx_s + split_seed_offset,
            bg_paths=bg_paths,
            bg_durations=bg_durations,
            split=args.split,
            all_fg_classes=fg_classes,
            anomaly_clips=anomaly_clips,
            p_anomaly=p_anomaly,
        )

        manifest_rows: list[dict] = []
        t0 = time.time()
        if args.workers <= 1:
            for s in specs:
                manifest_rows.append(_generate_one(s, scaper_fg_root, bg_root, ctx_dir))
        else:
            # Use spawn ctx for sox safety inside child processes.
            ctx = mp.get_context("spawn")
            with ctx.Pool(args.workers) as pool:
                fn = partial(_worker, fg_root=str(scaper_fg_root), bg_root=str(bg_root), out_dir=str(ctx_dir))
                for i, row in enumerate(pool.imap_unordered(fn, specs, chunksize=1), start=1):
                    manifest_rows.append(row)
                    if i % 10 == 0 or i == len(specs):
                        avg = (time.time() - t0) / i
                        print(f"  [{ctx_s}s] {i}/{len(specs)} done, avg {avg:.2f}s/sample")
        elapsed = time.time() - t0
        print(f"[done] {ctx_s}s: {len(manifest_rows)} samples in {elapsed:.1f}s")

        # Write manifest.csv
        manifest_path = ctx_dir / "manifest.csv"
        ok_rows = [r for r in manifest_rows if "error" not in r]
        err_rows = [r for r in manifest_rows if "error" in r]
        if ok_rows:
            with manifest_path.open("w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=sorted(ok_rows[0].keys()))
                writer.writeheader()
                for r in sorted(ok_rows, key=lambda x: x["index"]):
                    writer.writerow(r)
        if err_rows:
            err_path = ctx_dir / "errors.json"
            err_path.write_text(json.dumps(err_rows, indent=2))
            print(f"  [warn] {len(err_rows)} errors → {err_path}")

        summary[f"{CONTEXT_DIRS[ctx_s]}/{args.split}"] = {
            "n_requested": n_per,
            "n_succeeded": len(ok_rows),
            "n_failed": len(err_rows),
            "avg_synth_seconds": (
                round(np.mean([r["synth_seconds"] for r in ok_rows]), 3)
                if ok_rows else None
            ),
            "avg_excluded_classes": (
                round(np.mean([len(r["excluded_classes"]) for r in ok_rows]), 2)
                if ok_rows else None
            ),
            "n_anomalies_inserted": sum(
                1 for r in ok_rows if r.get("anomaly_label")
            ),
            "wall_seconds": round(elapsed, 1),
        }

    print(f"\n[summary split={args.split}]")
    print(json.dumps(summary, indent=2))

    # Merge into a top-level summary file rather than overwriting per split.
    summary_path = out_root / "generation_summary.json"
    if summary_path.exists():
        existing = json.loads(summary_path.read_text())
    else:
        existing = {}
    existing.update(summary)
    summary_path.write_text(json.dumps(existing, indent=2))

    # Drop the symlink scratch dir if we created one.
    if _own_tmp_fg:
        try:
            shutil.rmtree(scaper_fg_root)
        except OSError:
            pass


if __name__ == "__main__":
    main()
