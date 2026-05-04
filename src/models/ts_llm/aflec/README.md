# AFLEC — Agentic FLamingo with Encoder Classifier

## Overview

AFLEC is a two-component agentic system for the TS-Haystack benchmark. It combines **[1] an Orchestrator** (a Flamingo-based model that ingests the full time series) with **[2] a Classifier** (a frozen HAR model) that the orchestrator can call as a tool to label short activity bouts. The orchestrator emits `<bout>` tags with timestamps, receives classifier results, and reasons iteratively to a final answer.

This should outperform brute-force approaches (windowing the entire time series and classifying each segment) by letting the LLM selectively query only suspicious segments — faster and more targeted.

## TS-Haystack Dataset

TS-Haystack is a question-answering benchmark for Time Series Language Models built on top of **Capture24**, a dataset of real triaxial accelerometer recordings from wrist-worn devices, each spanning ~24 hours of continuous wear. The benchmark tests whether a TSLM can detect, locate, and classify short activity "needles" embedded in long background contexts — essentially a needle-in-a-haystack problem for time series.

Each sample consists of:

- A **time series window** (e.g. 10,000 samples at 100 Hz = 100 seconds) drawn from a single participant's recording.
- One or more **needles**: short activity segments spliced from other participants that break the background pattern (e.g. a sports bout injected into a sleep recording).
- Optional **distractors**: additional segments from the same activity regime as the background, designed to confuse the model.
- A **question** about the window (anomaly detection, activity classification, temporal localization, etc.).
- A **chain-of-thought answer** describing the signal patterns and concluding with the final answer.

Difficulty is controlled by context length, needle size, needle position, distractor density, and background purity.

### Example Sample

```json
{
  "task_type": "anomaly_detection",
  "context_length_samples": 10000,
  "background_pid": "P044",
  "recording_time_start": "6:04:31.635 AM",
  "recording_time_end": "6:06:11.635 AM",
  "question": "Determine if there is an anomaly in this data.",
  "answer": "Yes, there is an anomalous sports bout in the sedentary background.",
  "answer_type": "boolean",
  "needles": [
    {
      "activity": "sports",
      "source_pid": "P140",
      "timestamp_start": "6:04:54.687 AM",
      "timestamp_end": "6:05:02.368 AM",
      "duration_ms": 7681,
      "insert_position_frac": 0.2305
    },
    {
      "activity": "sitting",
      "source_pid": "P130",
      "timestamp_start": "6:05:13.949 AM",
      "timestamp_end": "6:05:27.680 AM",
      "duration_ms": 13731,
      "insert_position_frac": 0.4231
    }
  ],
  "difficulty_config": {
    "background_regime": "sedentary",
    "anomaly_activity": "sports",
    "background_activities": ["sleep"],
    "is_positive": true,
    "n_distractors": 2
  }
}
```

---

## Architecture

### Core Idea

We know that HAR classification can be done with good accuracy. We also know from oracle experiments that given the right labels for the needle insertions and insertion points, the LLM has enough reasoning capabilities to reach ~90% accuracy on the benchmark. If we can create a classifier with near-perfect HAR accuracy and connect it as a tool for an LLM agent that requests classification of shorter activity bouts in a loop, we should theoretically beat the benchmark.

This should also perform better (or at least faster) than brute-forcing the problem by windowing the whole time series and classifying each segment.

### Agentic Loop

1. The **Orchestrator** receives the full time series via a Flamingo architecture with a frozen time series encoder (Chronos-2). It reasons about signal patterns it observes.

2. The orchestrator emits `<bout>` tags identifying suspicious time segments:
   ```
   <think>The background seems to be low oscillation, sedentary.
   I notice high oscillation sections:
   <bout>6:04:54.687 AM - 6:05:02.368 AM</bout>
   <bout>6:05:13.949 AM - 6:05:27.680 AM</bout></think>
   ```

3. The bouts are parsed, the corresponding time series segments are extracted and downsampled from 100 Hz to 30 Hz, then sent to the frozen **HAR Classifier**.

4. Classifier results are injected back as text:
   ```
   [Classifier results]
   6:04:54.687 AM - 6:05:02.368 AM: sports (0.97)
   6:05:13.949 AM - 6:05:27.680 AM: sitting (0.91)
   ```

5. The orchestrator continues reasoning with the classifier feedback and either queries more bouts or produces a final `<answer>`.

6. The loop repeats (up to `max_bout_queries` rounds) until an `<answer>` tag is emitted.

### AFLEC Trace Format

Each training sample is a multi-turn conversation:

```json
{
  "turns": [
    {
      "role": "orchestrator",
      "content": "<think>The background shows low variance... I identify segments:\n<bout>6:04:54.687 AM - 6:05:02.368 AM</bout>\n<bout>6:05:13.949 AM - 6:05:27.680 AM</bout></think>"
    },
    {
      "role": "classifier_results",
      "content": "[Classifier results]\n6:04:54.687 AM - 6:05:02.368 AM: sports (0.97)\n6:05:13.949 AM - 6:05:27.680 AM: sitting (0.91)"
    },
    {
      "role": "orchestrator",
      "content": "<think>The sitting segment is consistent with the sedentary background. The sports segment breaks the pattern.</think>\n<answer>Yes, there is an anomalous sports bout in the sedentary background.</answer>"
    }
  ]
}
```

**Key design decisions:**

- **Cross-attention stays on the full TS** throughout the agentic loop. The classifier provides textual results — we don't re-condition cross-attention on segments.
- **Oracle labels during SFT**: Traces use ground-truth activity labels, not classifier predictions. This prevents baking classifier errors into orchestrator reasoning.
- **Real classifier during inference and GRPO**: Actual classifier predictions are used at test time and during RL exploration.
- **Timestamps in `<bout>` tags** (not sample fractions): matches the human-readable format in TS-Haystack questions/answers.
- **Negative probes**: ~30% of training traces include the orchestrator querying a background segment that returns a background-consistent label, teaching the model to be skeptical and iterate.

### Training Labels

During SFT, only **orchestrator** turns contribute to the loss. `[Classifier results]` blocks are masked with `-100` in the labels so the model learns to generate orchestrator reasoning, not classifier output.

---

## Components

| File | Description |
|------|-------------|
| `oxwearables_encoder.py` | Classifier encoder backends: `OxWearablesEncoder` (1024-dim, domain-specific) and `Chronos2ClassifierEncoder` (d_model-dim, general-purpose) |
| `har_classifier.py` | Pluggable encoder + trainable classification head. Supports `oxwearables`, `chronos2`, or `dual` (fused) encoder modes. 10 WillettsSpecific2018 classes. Variable-length bouts split into independent 10s chunks. |
| `bout_utils.py` | `<bout>` tag parsing, timestamp-to-sample-index conversion, classifier results formatting, trace flattening |
| `model.py` | `AFLECModel` extending `OpenTSLMFlamingo` with AFLEC tokens, label masking, and the agentic generation loop |

### Classifier Encoder Modes

The HAR classifier supports three encoder backends via `--encoder-type`:

| Mode | Feature Dim | Description |
|------|-------------|-------------|
| `oxwearables` | 1024 | OxWearables SSL ResNet-V2 1D, pretrained on 700k person-days of UK-Biobank wearable data. Domain-specific — optimized for accelerometer HAR. |
| `chronos2` | d_model | Chronos-2 foundation model, pretrained on diverse time series forecasting tasks. General-purpose — stronger representations but not accelerometer-specific. |
| `dual` | 1024 + d_model | Both encoders fused via feature concatenation. Combines domain expertise with general time series understanding. |

The `dual` mode concatenates features from both encoders before the classification head, letting the model leverage domain-specific accelerometer features (OxWearables) alongside general time series representations (Chronos-2).

### WillettsSpecific2018 Classes (10)

| Class | Train Distribution |
|-------|-------------------|
| sleep | 36.9% |
| sitting | 24.5% |
| standing | 5.5% |
| walking | 11.5% |
| bicycling | 1.3% |
| vehicle | 7.2% |
| mixed-activity | 5.1% |
| manual-work | 2.2% |
| sports | 1.9% |
| household-chores | 3.9% |

---

## Step-by-Step Guide

### Prerequisites

```bash
cd /path/to/TSLM-Bench
source .venv/bin/activate
```

### Step 0: Download Datasets from HuggingFace

```bash
# Download Capture24 raw data (needed for classifier training)
python3 scripts/data/download_from_hf.py --dataset capture24-raw

# Download Capture24 classification windows (pre-extracted)
python3 scripts/data/download_from_hf.py --dataset capture24-classification

# Download TS-Haystack CoT dataset (needed for AFLEC trace generation)
python3 scripts/data/download_from_hf.py --dataset ts-haystack-cot
```

### Step 1: Prepare Classification Data

Extract accelerometer windows at multiple sizes (all downsampled to 30 Hz) for mixed window-size training:

```bash
for W in 1 3 6 10; do
    python3 src/datasets/capture24/windows.py --window-size-s $W --source-hz 100 --downsample-hz 30

    python3 src/datasets/capture24/classification.py --window-size-s $W --effective-hz 30 --label-scheme WillettsSpecific2018 --min-confidence 0.6
done
```

### Step 2: Train the HAR Classifier

Train the classifier on mixed window sizes. Three encoder options:

```bash
# OxWearables only (default — domain-specific, fast)
python3 scripts/train_classifier.py --epochs 50 --lr 1e-3 --batch-size 128 --window-sizes 1 3 6 10 --wandb

# Chronos-2 only (general-purpose foundation model)
python3 scripts/train_classifier.py --encoder-type chronos2 --epochs 50 --lr 1e-3 --batch-size 64 --window-sizes 1 3 6 10 --wandb

# Dual encoder (OxWearables + Chronos-2 fused — best accuracy)
python3 scripts/train_classifier.py --encoder-type dual --epochs 50 --lr 1e-3 --batch-size 64 --window-sizes 1 3 6 10 --wandb
```

This produces `results/classifier/best_classifier.pt`. The checkpoint stores the encoder type, so `HARClassifier.load()` automatically uses the correct encoder(s).

Mixed window training (1s, 3s, 6s, 10s) teaches the model to handle zero-padded short bouts natively — critical since the orchestrator will query variable-length segments at inference.

### Step 3: Generate AFLEC SFT Traces

Use GPT-4.1-mini to rewrite the existing CoT rationales into multi-turn AFLEC traces with `<bout>` tags, classifier results, and `<answer>` tags:

```bash
export OPENAI_API_KEY=sk-...

python3 scripts/data/generate_aflec_traces.py --context-lengths 100 --tasks all --max-workers 8

# Test with a few samples first:
python3 scripts/data/generate_aflec_traces.py --context-lengths 100 --tasks existence --max-samples 5
```

This reads from `data/capture24/ts_haystack/cot/` and writes to `data/capture24/ts_haystack/aflec_sft/` with an added `aflec_trace` column. The script has full resume support — interrupted runs pick up where they left off.

The traces use **oracle labels** (ground truth from needle metadata) with high confidence (0.90-0.99), not classifier predictions. This ensures the orchestrator learns correct reasoning patterns.

### Step 4: Train AFLEC with SFT

Run supervised fine-tuning on the AFLEC traces:

```bash
python3 main.py --config configs/ts_haystack_full/aflec_chronos2_qwen.yaml
```

Key config details:
- Architecture: `aflec` (Flamingo + frozen HAR classifier)
- Encoder: Chronos-2 (frozen)
- Backbone: Qwen3-0.6B with LoRA
- `[Classifier results]` blocks are masked in the loss (model only learns orchestrator turns)
- `max_bout_queries: 3` (up to 3 rounds of bout querying per sample)

### Step 5: GRPO Reinforcement Learning (Optional)

After SFT, refine the model with Group Relative Policy Optimization using **real classifier calls** during rollouts:

```bash
python3 scripts/train_grpo.py --config configs/aflec-grpo/aflec_chronos2_qwen.yaml
```

GRPO generates `group_size=4` completions per prompt, scores them with a reward function, and updates the policy using clipped policy gradients with a KL penalty against the frozen SFT model.

**Reward function components:**
| Component | Weight | Description |
|-----------|--------|-------------|
| `answer_correct` | 1.0 | `<answer>` matches ground truth |
| `format_valid` | 0.2 | Valid `<think>`/`<answer>` structure |
| `classifier_used` | 0.1 | At least one `<bout>` query emitted |
| `efficiency_penalty` | -0.05/bout | Penalizes excessive bout queries (>2) |

Key difference from SFT: during GRPO the model uses the **real classifier** (not oracle labels), so it learns to handle classifier noise and uncertainty.

---

## Config Reference

### SFT Config (`configs/ts_haystack_full/aflec_chronos2_qwen.yaml`)

```yaml
model:
  architecture: aflec
  extra_kwargs:
    max_bout_queries: 3
    classifier:
      checkpoint_path: results/classifier/best_classifier.pt
```

### GRPO Config (`configs/aflec-grpo/aflec_chronos2_qwen.yaml`)

```yaml
model:
  extra_kwargs:
    grpo:
      group_size: 4
      kl_coeff: 0.1
      temperature: 0.7
      reward_weights:
        answer_correct: 1.0
        format_valid: 0.2
        classifier_used: 0.1
        efficiency_penalty: 0.05
runtime:
  resume_from: results/ts_haystack_full_aflec_chronos2_qwen/best_model.pt
```

---

## File Map

```
src/models/ts_llm/aflec/
    __init__.py                  # Package init
    oxwearables_encoder.py       # OxWearables SSL encoder (torch.hub)
    har_classifier.py            # HAR classifier (encoder + head)
    bout_utils.py                # Bout parsing, formatting, timestamp utils
    model.py                     # AFLECModel (Flamingo + agentic loop)
    README.md                    # This file

src/datasets/ts_haystack/
    aflec_sft_dataset.py         # AFLEC SFT dataset class

src/training/
    grpo.py                      # GRPO trainer + reward function

scripts/
    train_classifier.py          # Classifier training (Phase 1)
    train_grpo.py                # GRPO training (Phase 4)
    data/
        generate_aflec_traces.py # Trace generation with GPT-4.1-mini (Phase 2)

configs/
    ts_haystack_full/
        aflec_chronos2_qwen.yaml # SFT config (Phase 3)
    aflec-grpo/
        aflec_chronos2_qwen.yaml # GRPO config (Phase 4)
```
