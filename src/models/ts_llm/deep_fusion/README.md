# DeepFusion

Multi-scale steerable cross-attention TSLM — a self-contained alternative to Flamingo that injects time-series information at every (or every N-th) LLM decoder layer.

## Architecture

```
Time Series (B, C, L)
        │
        ▼
  TS Encoder (e.g. Chronos-2)          ── (B*C, L) → (B, C*N, enc_dim)
        │
        ▼
  MultiScalePooling                     ── avg-pool at scales [1, 4, 16],
        │                                  concat → (B, N_total, enc_dim)
        ▼
  AlignmentProjector                    ── 2-layer MLP: enc_dim → llm_dim
        │                                  (B, N_total, llm_dim)
        ▼
  ┌─────────────────────────────────┐
  │  LLM Decoder (e.g. Llama)       │
  │                                 │
  │  Layer 0  ─────────────────►    │
  │  DeepFusionLayer 1:             │   ← cross-attn every N layers
  │    decoder_layer → cross_attn   │
  │  Layer 2  ─────────────────►    │
  │  DeepFusionLayer 3:             │
  │    decoder_layer → cross_attn   │
  │  ...                            │
  └─────────────────────────────────┘
        │
        ▼
     Output logits
```

## How It Works

### 1. Multi-Scale Pooling

The encoder output `(B, N, D)` is pooled at multiple temporal scales (default `[1, 4, 16]`):

- **Scale 1**: identity (full resolution) — `N` tokens
- **Scale 4**: avg-pool with kernel=4, stride=4 — `ceil(N/4)` tokens
- **Scale 16**: avg-pool with kernel=16, stride=16 — `ceil(N/16)` tokens

All scales are LayerNorm'd and **concatenated** into a single sequence of `N_total` tokens. This means the context length seen by cross-attention grows with input length.

### 2. Steerable Cross-Attention

Each fusion layer performs:

```
output = x + tanh(gate) * cross_attn(norm(x), norm(ts_features))
```

- **Gate initialized to 0** — the model starts as the vanilla LLM and smoothly learns to incorporate time-series information.
- Uses `F.scaled_dot_product_attention` for automatic flash-attention dispatch.
- Q comes from the LLM hidden states, K/V from the projected time-series features.

### 3. Conditioning Mechanism

Before the LLM forward pass, `ts_features` is set on each fusion layer. After the decoder layer runs, the cross-attention attends to these features. The features are cleared after use to prevent stale state.

## Key Differences vs. Flamingo

| Aspect | Flamingo | DeepFusion |
|--------|----------|------------|
| **Dependency** | Requires `open_flamingo` library; monkey-patches LLM via `FlamingoLMMixin` | Self-contained — no external dependencies beyond HuggingFace transformers |
| **Projector** | Perceiver Resampler (compresses to fixed `num_latents` tokens) | AlignmentProjector (2-layer MLP, preserves token count) |
| **Context tokens** | Fixed count (`num_latents`, typically 64) regardless of input length | Variable count — grows with input length (`N + ceil(N/4) + ceil(N/16)`) |
| **Multi-scale** | No — single-scale via Perceiver Resampler | Yes — pools at [1, 4, 16] scales and concatenates |
| **Cross-attn gating** | Flamingo's internal `tanh(gate)` mechanism | Own `SteerableCrossAttention` with `tanh(gate)` (same principle) |
| **Special tokens** | `<image>` + `<\|endofchunk\|>` (from vision Flamingo) | `<ts>` only |
| **Feed-forward** | Flamingo includes gated FF after cross-attn by default | Cross-attention only (no FF block) |
| **Scalability** | O(num_latents) per layer — fixed cost | O(N_total) per layer — cost grows with input length |

## Config Example

```yaml
model:
  type: deep_fusion
  encoder:
    type: chronos2
    freeze: true
  projector: {}  # not used — AlignmentProjector is built-in
  extra_kwargs:
    scales: [1, 4, 16]
    cross_attn_every_n_layers: 1
    cross_attn_heads: 8
    cross_attn_dim_head: 64
    cross_attn_dropout: 0.0
    freeze_lm_embeddings: false
```

## Trainable Parameter Groups

| Group | What |
|-------|------|
| `cross_attention` | All `SteerableCrossAttention` modules (Q/K/V projections, output projection, gate) |
| `alignment` | `AlignmentProjector` + `MultiScalePooling` LayerNorms |
| `encoder` | TS encoder (if not frozen) |
| `embeddings` | LLM input embeddings (if not frozen) |

The LLM backbone itself is frozen by default and optionally fine-tuned via LoRA.