# TS-Haystack

Code release for the paper *TS-Haystack* — a long-context retrieval and reasoning benchmark for time-series language models, together with **ARTS**, a reference agentic baseline.

The benchmark instantiates ten retrieval/reasoning task families at controlled context lengths on five expert-annotated long-form recordings spanning physiological, residential-energy, and acoustic domains.

## Datasets

Five instantiations are included. Three (Capture24, Sleep PSG, LTAF) are described in §4 of the paper; UK-DALE and Urban-Sound extend the construction protocol to NILM electricity and audio signals.

| Dataset | Registry key(s) | Domain | Construction protocol |
|---|---|---|---|
| **Capture24** | `ts_haystack_classification`, `ts_haystack_cot`, `ts_haystack_aflec_sft` | wrist accelerometer (100 Hz) | semi-synthetic needle insertion |
| **Sleep PSG** (PhysioNet Challenge 2018) | `sleep_psg_haystack` | 13-channel polysomnography (100 Hz) | natural-segment sampling |
| **LTAF** (Long-Term AF) | `ltaf_haystack`, `ltaf_haystack_cot` | 2-lead ambulatory ECG (128 Hz) | natural-segment sampling |
| **UK-DALE** | `uk_dale_haystack` | residential mains active power (1/6 Hz) | semi-synthetic needle insertion |
| **Urban-Sound** | `audio_haystack` | environmental audio | semi-synthetic needle insertion |

The sample-construction choice (semi-synthetic vs natural-segment) is determined by whether short local windows of the signal can be treated as approximately context-independent — see §4.2 of the paper for the decision criterion and Appendix for the classifier-based validation.

## Tasks

Each dataset is materialised into ten retrieval / reasoning task families with paraphrased natural-language templates and deterministic ground-truth answers computed from the underlying expert annotations:

`existence`, `counting`, `localization`, `anomaly_detection`, `anomaly_localization`, `comparison`, `ordering`, `state_query`, `antecedent`, `multi_hop`.

Full templates and ground-truth derivation logic are in the paper Appendix.

## Installation

```bash
uv sync
```

`scaper` (used only by the audio-haystack soundscape generation scripts) requires the system library `sox-devel` / `libsox-dev`. Skip it if you only run the pre-built benchmark.

## Data

Pre-built parquet shards and raw signals are hosted on the Hugging Face Hub:

```bash
# Per-dataset
python scripts/data/download_from_hf.py --dataset ts-haystack-cot          # Capture24-derived QA
python scripts/data/download_from_hf.py --dataset sleep-psg-ts-haystack    # Sleep PSG natural-segment QA
python scripts/data/download_from_hf.py --dataset ltaf-haystack            # LTAF natural-segment QA
python scripts/data/download_from_hf.py --dataset uk-dale-haystack         # UK-DALE haystack QA
python scripts/data/download_from_hf.py --dataset urbansound-haystack      # Urban-Sound haystack QA

# Or all at once
python scripts/data/download_from_hf.py
```

Raw signals (for retraining classifiers or regenerating QA shards) are available as separate `*-raw` and `sleep-psg-raw` / `ltaf-raw` subsets.

## Training a TSLM baseline

All TSLM training is configured via YAML.

```bash
python main.py --config configs/paper/itformer_ts_haystack_cot.yaml
```

Per-paper-run configs live under `configs/paper/`. Backbone choices (LLaMA, Qwen, Gemma) and architecture variants (Flamingo, ITFormer, ChatTime, ChatTS) are selected via the YAML; see the existing files for examples.

## Evaluating a checkpoint

```bash
python scripts/evaluate.py --config <run-config>.yaml
```

Per-task and per-context-length breakdowns of an output log:

```bash
python scripts/eval/eval_haystack_log.py results/<run>/output_logs/<split>_epoch_<N>.json
```

Reports accuracy, macro-F1 (discrete answer types), mean IoU (time-range answers), and mean timestamp error (single-timestamp answers), broken down by task × context length.

## ARTS — Agentic Retrieval for Time Series

ARTS is the paper's reference baseline. It frames long-context retrieval as an iterative tool-calling loop between an off-the-shelf LLM orchestrator and small per-domain classifier tools. Tooling and classifier code live under `scripts/eval/` (e.g. `benchmark_gpt_uk_dale_prepass.py`) and `src/models/ts_llm/`.

## Repository layout

```
.
├── src/
│   ├── datasets/
│   │   ├── ts_haystack/         # Capture24 semi-synthetic
│   │   ├── sleep_psg_haystack/  # Sleep PSG natural-segment
│   │   ├── ltaf_haystack/       # LTAF natural-segment
│   │   ├── uk_dale_haystack/    # UK-DALE semi-synthetic
│   │   ├── audio_haystack/      # Urban-Sound semi-synthetic
│   │   ├── capture24/           # raw Capture24 loader (used by ARTS classifier)
│   │   ├── multi_corpus_beats.py        # ECG classifier training data
│   │   └── multi_corpus_rhythms.py
│   ├── models/                  # encoders, projectors, full architectures
│   ├── backbones/               # LLM backbones
│   ├── training/                # training loop
│   ├── evaluation/              # metrics, decoding
│   └── prompt/                  # prompt formatting
├── configs/                     # YAML experiment configs
│   ├── paper/                   # configs for the paper's main runs
│   └── ...
├── scripts/
│   ├── data/                    # data download + generation
│   ├── eval/                    # eval + ARTS pre-pass benchmarks
│   ├── train_*.py               # classifier training entrypoints
│   └── evaluate.py
├── data/                        # downloaded data (gitignored)
└── results/                     # training outputs (gitignored)
```

## License

CC BY-NC 4.0. See `LICENSE`.
