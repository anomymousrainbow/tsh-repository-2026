# FlamingoMamba

Flamingo + complementary multi-scale SSM memory bank for long-context time series understanding.

## Motivation

Flamingo (Perceiver Resampler + gated cross-attention) is our best-performing TSLM architecture. However, the Perceiver Resampler uses attention-based compression which treats all timesteps equally — it has no built-in sequential inductive bias for capturing long-range temporal structure.

FlamingoMamba keeps Flamingo's proven architecture **completely intact** and adds a parallel SSM memory bank that captures temporal patterns at multiple scales. The key design principle: **if the SSM path doesn't help, the model degrades gracefully to vanilla Flamingo** — it can never perform worse.

## Architecture

```
Time Series (B, C, L)
      │
      ▼
┌─────────────┐
│  TS Encoder  │  (e.g. Chronos-2, frozen)
│  (B*C, L)    │
│  → (B, N, D) │
└──────┬──────┘
       │
       ├──────────────────────────────────────┐
       │                                      │
       ▼                                      ▼
┌──────────────────┐                ┌───────────────────────┐
│ Perceiver        │                │ Multi-Scale SSM       │
│ Resampler        │                │ Memory Bank           │
│                  │                │                       │
│ 64 learned       │                │ Scale 1:  SSM → Pool  │
│ latent queries   │                │ Scale 4:  SSM → Pool  │
│ cross-attend to  │                │ Scale 16: SSM → Pool  │
│ encoder output   │                │ → 16 tokens/scale     │
│                  │                │ → 48 total tokens     │
│ → (B, 64, D)     │                │                       │
└────────┬─────────┘                │ → AlignmentProjector  │
         │                          │ → (B, 48, D)          │
         │                          └───────────┬───────────┘
         │                                      │
         │                              ┌───────▼────────┐
         │                              │  SSM Gate      │
         │                              │  tanh(g) * mem │
         │                              │  g init = 0    │
         │                              │  → starts as   │
         │                              │    zeros       │
         │                              └───────┬────────┘
         │                                      │
         └──────────────┬───────────────────────┘
                        │
                  concat(dim=tokens)
                        │
                  (B, 112, D)
                        │
                        ▼
         ┌──────────────────────────┐
         │ Flamingo's               │
         │ GatedCrossAttentionBlock │
         │ (every N-th LLM layer)   │
         │                          │
         │ x + tanh(attn_gate) *    │
         │     cross_attn(x, ctx)   │
         │ x + tanh(ff_gate) *      │
         │     ff(x)                │
         └──────────────────────────┘
```

## Graceful Degradation: Two-Level Gating

The architecture has two independent gates that ensure it can never perform worse than vanilla Flamingo:

### Level 1: SSM Gate (new)

```python
self.ssm_gate = nn.Parameter(torch.zeros(1))  # init = 0
memory = tanh(ssm_gate) * memory              # starts as zeros
```

- **At initialization**: `tanh(0) = 0` → SSM memory tokens are all zeros
- The model is **exactly Flamingo** at the start of training
- As training progresses, the gate opens *only if* the SSM path produces useful features
- If SSM doesn't help, the gate stays near 0 → the model **remains Flamingo**

### Level 2: Flamingo's attn_gate (existing)

```python
# Inside GatedCrossAttentionBlock (open_flamingo):
self.attn_gate = nn.Parameter(torch.tensor([0.0]))
x = self.attn(x, media) * self.attn_gate.tanh() + x
```

- Controls overall cross-attention contribution vs residual (LLM hidden state)
- Applies to all context tokens (perceiver + SSM memory) uniformly
- Also initialized to 0 → model starts as vanilla LLM

**Result**: At initialization, the model is exactly the pretrained LLM. As training progresses:
1. First the Flamingo `attn_gate` opens to use perceiver tokens (proven to work)
2. Then the `ssm_gate` can gradually open to add SSM memory (only if beneficial)

## What Each Path Captures

| Path | Compression | Strength | Tokens |
|------|-------------|----------|--------|
| **Perceiver Resampler** | Attention-based (content retrieval) | Finds most relevant features regardless of position | 64 |
| **SSM Scale 1** | Sequential scan on full-resolution features | Fine-grained temporal patterns, local anomalies | 16 |
| **SSM Scale 4** | Sequential scan on 4x-pooled features | Medium-range trends, periodic cycles | 16 |
| **SSM Scale 16** | Sequential scan on 16x-pooled features | Coarse global structure, long-term trends | 16 |

The Perceiver and SSM paths are **complementary**: the Perceiver excels at content-based retrieval (finding specific patterns anywhere in the sequence), while the SSM excels at sequential compression (summarizing temporal evolution across the full context).

## SSM Memory Bank Internals

Each scale in the memory bank processes features through:

1. **LayerNorm** — normalize scale-specific features
2. **SelectiveSSMBlock** (Mamba-style) — content-dependent sequential compression
   - Input/output projections with channel expansion
   - Causal depthwise convolution for local context
   - Content-dependent dt, B, C matrices (selective mechanism)
   - Sequential scan: `h_t = exp(dt·A) * h_{t-1} + dt·B·u_t`
   - Pure PyTorch (no CUDA kernels needed)
3. **AttentionPooling** — K learned query tokens cross-attend to SSM output
   - Fully differentiable, content-aware compression to fixed K tokens
   - Replaces the naive evenly-spaced sampling used in standalone MambaFusion

The AlignmentProjector (LayerNorm → Linear → GELU → Linear) maps from encoder dim to vis_dim.

## Trainable Parameter Groups

| Group | What | Always trained? |
|-------|------|-----------------|
| `projector` | Perceiver Resampler | Yes |
| `cross_attention` | Flamingo's GatedCrossAttentionBlocks | Yes |
| `memory_bank` | SSM blocks + attention pooling (per-scale) | Yes |
| `ssm_alignment` | AlignmentProjector + MultiScalePooling norms + SSM gate | Yes |
| `encoder` | TS encoder (e.g. Chronos-2) | Only if `freeze: false` |
| `embeddings` | LLM input embeddings | Only if `freeze_lm_embeddings: false` |

The LLM backbone is frozen by default (optionally fine-tuned via LoRA).

## Configuration

```yaml
model:
  architecture: flamingo_mamba

  encoder:
    type: chronos2
    model_id: amazon/chronos-2
    freeze: true

  projector:
    type: perceiver_resampler
    num_latents: 64            # M perceiver tokens

  extra_kwargs:
    cross_attn_every_n_layers: 1
    freeze_lm_embeddings: false
    # SSM memory bank
    scales: [1, 4, 16]         # temporal pooling scales
    num_tokens_per_scale: 16   # K tokens per scale
    d_state: 16                # SSM state dimension
    d_conv: 4                  # SSM conv kernel width
    expand: 2                  # SSM channel expansion
```

### Key hyperparameters

- **`num_latents`**: Number of Perceiver tokens (M). Default 64 (matches Flamingo).
- **`num_tokens_per_scale`**: SSM memory tokens per scale (K). Default 16. Total SSM tokens = `len(scales) * K`.
- **`scales`**: Temporal pooling factors. `[1, 4, 16]` means full-resolution + 4x-pooled + 16x-pooled.
- **`d_state`**: SSM hidden state dimension. Controls memory capacity per timestep.
- **`expand`**: Channel expansion in SSM. Higher = more capacity but more parameters.

## Running

```bash
# TS-Haystack (long-context benchmark)
.venv/bin/python3 main.py --config configs/ts_haystack_full/flamingo_mamba_chronos2_qwen.yaml
```

## File Structure

```
src/models/ts_llm/flamingo_mamba/
├── __init__.py     # exports FlamingoMambaModel
├── model.py        # FlamingoMambaEncoder + FlamingoMambaModel
└── README.md       # this file

# SSM modules are reused from mamba_fusion (no duplication):
# src/models/ts_llm/mamba_fusion/modules.py
#   → MultiScalePooling, MemoryBank, AlignmentProjector, SelectiveSSMBlock
```

## Comparison with Other Architectures

| | Flamingo | MambaFusion | FlamingoMamba |
|---|---------|-------------|---------------|
| **Base** | Proven | Novel | Proven (Flamingo) |
| **Compression** | Perceiver only | SSM only | Perceiver + SSM |
| **Graceful degradation** | To vanilla LLM | To vanilla LLM | To vanilla Flamingo, then to vanilla LLM |
| **Multi-scale** | No | Yes | Yes |
| **Sequential inductive bias** | No | Yes | Yes (SSM path) |
| **Context tokens** | 64 | 96 | 112 (64 + 48) |
| **SSM gate** | N/A | tanh(gate) on cross-attn | Dedicated SSM gate + Flamingo attn_gate |
| **Worst case** | — | Random SSM pollutes signal | Falls back to Flamingo |
