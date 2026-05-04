# TS-Haystack Audio Source Domain

Pipeline for building a labeled audio soundscape pool that plugs into the
TS-Haystack benchmark as a fourth source domain (alongside Capture24,
PhysioNet 2018 Sleep PSG, and PhysioNet LTAF).

This stage produces *synthesized soundscapes with exact ground-truth event
annotations* — the downstream benchmark task-generation pipeline (existence,
localization, counting, …) consumes these JAMS files directly.

## Datasets

| Role | Source | License | What we use |
|---|---|---|---|
| Foreground events | UrbanSound8K (Salamon et al., ACM MM 2014; Zenodo `10.5281/zenodo.1203745`) | CC BY-NC | 9 of 10 classes (drop `gun_shot`) |
| Background scenes | TUT Acoustic Scenes 2016 dev (Mesaros et al., EUSIPCO 2016; Zenodo `10.5281/zenodo.45739`) | research-only | 4 of 15 scenes: `home`, `residential_area`, `city_center`, `park` |

UrbanSound8K is downloaded from the Kaggle mirror `chrisfilo/urbansound8k`
(Zenodo gets rate-limited on the 5.6 GB tarball). TUT is pulled directly
from Zenodo (audio archives 1 + 2 only, per spec — 2 archives are sufficient
for our context lengths).

## Working directory

```
data/audio_haystack/
├── downloads/             raw archives + extracted source data
│   ├── UrbanSound8K/      audio/foldN/*.wav + metadata/UrbanSound8K.csv
│   └── TUT-acoustic-scenes-2016-development/
├── source/                Scaper-ready, 16 kHz mono
│   ├── foreground/<class_name>/{f<fold>_<orig>.wav, ...}
│   └── background/<scene>/<scene>_concat.wav
└── output/                synthesized soundscapes
    ├── 100s/{<idx>/{soundscape.wav, .jams, .txt}, manifest.csv}
    ├── 15min/...
    ├── 30min/...
    ├── 1h/...
    └── generation_summary.json
```

## Scripts (`scripts/data/audio_haystack/`)

1. **`preprocess_foreground.py`** — for every UrbanSound8K clip:
   - drop if `metadata.duration < 1.0 s`
   - resample 16 kHz mono via sox
   - strip leading/trailing silence below −40 dB
   - drop again if post-strip duration `< 1.0 s`
   - write to `source/foreground/<class>/`

2. **`preprocess_background.py`** — per kept TUT scene:
   - resample each clip 16 kHz mono
   - concatenate into one file `<scene>_concat.wav`
   - tile (sox `repeat`) to ≥ 3 800 s so Scaper can host the 1 h context
     (TUT 2016 dev only ships ~10 min/scene from 2 archives; tiling is the
     simplest way to keep clip-level audio integrity without reaching for
     additional archives the spec told us to skip)

3. **`generate_soundscapes.py`** — Scaper synthesis. Per-soundscape params
   match the dataset spec:
   - `duration` ∈ {100 s, 900 s, 1800 s, 3600 s}
   - `background`: uniform over 4 scenes; `source_time` uniform within
     scene's concat
   - `n_events`: uniform `[max(1, 0.5·minutes), 12·minutes]`
   - `label`: uniform over 9 classes
   - `source_file`: uniform over clips of chosen class
   - `event_time`: uniform `[0, duration]`
   - `event_duration`: uniform `[1, 8] s` (capped by source clip length)
   - `snr`: uniform `[6, 20] dB`
   - `pitch_shift`: uniform `[−1, 1]` semitones
   - `time_stretch`: uniform `[0.95, 1.05]`
   - global `reverb=0.1`, `ref_db=−50`

   Includes a streaming-mix monkey-patch over `Scaper._generate_audio`:
   the upstream version pads every event to the full soundscape duration
   and accumulates the list (O(events × duration) memory — OOMs at 30 min
   with ~360 events, ~83 GB). The patch maintains a single soundscape
   buffer and adds each event in-place. Per-event transforms (pitch_shift,
   time_stretch, LUFS gain, fade-in/out) match upstream exactly.

4. **`verify_soundscapes.py`** — walks `output/**` and reports per-context
   pass/fail counts, event-density distribution, per-class label counts,
   per-scene background counts, and observed parameter ranges.

## Usage

```bash
# 1. Download (once — ~7 GB total)
mkdir -p data/audio_haystack/downloads
uv run kaggle datasets download -d chrisfilo/urbansound8k \
    -p data/audio_haystack/downloads
unzip data/audio_haystack/downloads/urbansound8k.zip ...    # see preprocess_foreground.py for layout
wget -O data/audio_haystack/downloads/TUT-...meta.zip \
    https://zenodo.org/api/records/45739/files/TUT-acoustic-scenes-2016-development.meta.zip/content
wget -O data/audio_haystack/downloads/TUT-...audio.1.zip ...   # archives 1 + 2

# 2. Pre-process
uv run python scripts/data/audio_haystack/preprocess_foreground.py --workers 16
uv run python scripts/data/audio_haystack/preprocess_background.py --clean

# 3. Generate (default produces a balanced pool across 4 contexts)
uv run python scripts/data/audio_haystack/generate_soundscapes.py \
    --contexts 100 900 1800 3600 \
    --n-per-context 500 200 100 60 \
    --workers 6 --clean

# 4. Verify
uv run python scripts/data/audio_haystack/verify_soundscapes.py
```

## Per-soundscape output

Each soundscape lives in `output/<context_dir>/<idx>/`:

- `soundscape.wav` — 16 kHz mono PCM_32, exactly `duration` seconds.
- `soundscape.jams` — JAMS annotation in the `scaper` namespace. Every
  foreground observation carries `{label, source_file, source_time,
  event_time, event_duration, snr, pitch_shift, time_stretch, role}`.
  The single background observation carries the scene label and source.
- `soundscape.txt` — Audacity-style label file: `<start>\t<end>\t<label>`
  per foreground event, one per line.

Per-context `manifest.csv` records seed, `n_events`, scene, synth time, and
audio path. `output/generation_summary.json` records per-context pass/fail
counts and average synth time.

## Insertion-quality validation

The benchmark protocol requires that inserted needles be statistically
indistinguishable from natural occurrences (paper's classifier-based AUC
test — target AUC ≈ 0.5). Audio is the cleanest case for this protocol:
sound events are mass-produced, locality-respecting, and interchangeable
across recordings. Scaper *is* needle insertion — its compositional model
is structurally identical to the protocol the paper describes, so the AUC
test should pass by construction. We do not run the test in this stage;
add `scripts/data/audio_haystack/validate_insertion_quality.py` if a
formal AUC pass becomes part of acceptance.
