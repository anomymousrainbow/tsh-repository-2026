# MambaFusion

Multi-scale recurrent memory TSLM — extends the DeepFusion architecture with Mamba-style SSM compression to produce a **fixed-size memory** regardless of input length.

## Architecture Overview

```
Time Series (B, C, L)
        │
        ▼
┌──────────────────┐
│   TS Encoder     │   (B*C, L) → (B, C*N, enc_dim)
│  (e.g. Chronos-2)│
└──────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│                   MultiScalePooling                          │
│                                                              │
│   Encoder output (B, C*N, D) is split into parallel branches │
│                                                              │
│   ┌─────────────┐   ┌─────────────┐   ┌─────────────┐       │
│   │  Scale = 1   │   │  Scale = 4   │   │  Scale = 16  │     │
│   │  (identity)  │   │  avg_pool    │   │  avg_pool    │     │
│   │  (B, N, D)   │   │ k=4, s=4    │   │ k=16, s=16   │     │
│   │              │   │ (B,⌈N/4⌉,D) │   │ (B,⌈N/16⌉,D)│     │
│   │  LayerNorm   │   │  LayerNorm   │   │  LayerNorm   │     │
│   └──────┬───────┘   └──────┬───────┘   └──────┬───────┘     │
│          │                  │                   │             │
└──────────┼──────────────────┼───────────────────┼────────────┘
           │                  │                   │
           ▼                  ▼                   ▼
┌──────────────────────────────────────────────────────────────┐
│                      MemoryBank                              │
│                                                              │
│  Each scale has its OWN independent SSM + sampling pipeline  │
│                                                              │
│   ┌─────────────┐   ┌─────────────┐   ┌─────────────┐       │
│   │  LayerNorm   │   │  LayerNorm   │   │  LayerNorm   │     │
│   │      ▼       │   │      ▼       │   │      ▼       │     │
│   │  SSMBlock_0  │   │  SSMBlock_1  │   │  SSMBlock_2  │     │
│   │  (recurrent  │   │  (recurrent  │   │  (recurrent  │     │
│   │   scan over  │   │   scan over  │   │   scan over  │     │
│   │   N tokens)  │   │   ⌈N/4⌉ tok) │   │  ⌈N/16⌉ tok)│     │
│   │      ▼       │   │      ▼       │   │      ▼       │     │
│   │  Sample K    │   │  Sample K    │   │  Sample K    │     │
│   │  evenly-     │   │  evenly-     │   │  evenly-     │     │
│   │  spaced      │   │  spaced      │   │  spaced      │     │
│   │  (B, K, D)   │   │  (B, K, D)   │   │  (B, K, D)   │     │
│   └──────┬───────┘   └──────┬───────┘   └──────┬───────┘     │
│          │                  │                   │             │
│          └──────────────────┼───────────────────┘             │
│                        concat                                │
│                    (B, 3*K, D)                                │
└─────────────────────────┬────────────────────────────────────┘
                          │
                          ▼
                ┌──────────────────┐
                │AlignmentProjector│   2-layer MLP: enc_dim → llm_dim
                │ (B, 3*K, llm_dim)│
                └────────┬─────────┘
                         │
              ┌──────────┴──────────┐
              │  ts_features set    │   same features shared by
              │  on all fusion      │   every fusion layer
              │  layers             │
              └──────────┬──────────┘
                         │
   ┌─────────────────────┼──────────────────────────────────────┐
   │  LLM Decoder        │                                      │
   │                     ▼                                      │
   │  ┌────────────────────────────────────┐                    │
   │  │ Layer 0 (unwrapped — no fusion)    │                    │
   │  └──────────────────┬─────────────────┘                    │
   │                     ▼                                      │
   │  ┌────────────────────────────────────┐                    │
   │  │ MambaFusionLayer 1 (wrapped):      │                    │
   │  │                                    │                    │
   │  │  decoder_layer(hidden)             │                    │
   │  │       │                            │                    │
   │  │       ▼                            │                    │
   │  │  cross_attn(hidden, ts_features)   │  ◄── gated: x + tanh(gate)*attn │
   │  │       │                            │                    │
   │  │       ▼  (only if cross_attn_ff)   │                    │
   │  │  gated_ff(hidden)                  │  ◄── gated: x + tanh(gate)*MLP  │
   │  │       │                            │                    │
   │  └───────┼────────────────────────────┘                    │
   │          ▼                                                 │
   │  ┌────────────────────────────────────┐                    │
   │  │ Layer 2 (unwrapped — no fusion)    │                    │
   │  └──────────────────┬─────────────────┘                    │
   │                     ▼                                      │
   │  ┌────────────────────────────────────┐                    │
   │  │ MambaFusionLayer 3 (wrapped)       │                    │
   │  │  decoder → cross_attn → [ff]       │                    │
   │  └──────────────────┬─────────────────┘                    │
   │                     ▼                                      │
   │                   ...                                      │
   └─────────────────────┬──────────────────────────────────────┘
                         ▼
                    Output logits
```

## Component Details

### 1. Multi-Scale Pooling — parallel temporal branches

The encoder output `(B, N, D)` is processed at three temporal resolutions **in parallel**:

| Branch | Operation | Output length | What it captures |
|--------|-----------|---------------|------------------|
| Scale 1 | Identity (no pooling) | `N` | Fine-grained local patterns |
| Scale 4 | `avg_pool1d(k=4, s=4)` | `ceil(N/4)` | Medium-range trends |
| Scale 16 | `avg_pool1d(k=16, s=16)` | `ceil(N/16)` | Coarse global structure |

Each branch is independently LayerNorm'd. Unlike DeepFusion which concatenates all branches into one tensor, MambaFusion keeps them as a **list of separate tensors** — each scale feeds into its own SSM block.

### 2. Memory Bank — independent SSM compression per scale

The MemoryBank contains **one SSM block per scale** (3 independent `SelectiveSSMBlock` instances). Each operates on its own branch:

1. **Normalize** the scale's features with a dedicated LayerNorm
2. **Run the SSM** — a sequential recurrent scan that compresses temporal information into a hidden state. The SSM sees the full sequence but outputs a transformed sequence of the same length.
3. **Sample K tokens** — pick `K` evenly-spaced hidden states from the SSM output (e.g. indices `[0, 3, 6, ..., N-1]` for K=32 out of N=96). If the sequence is shorter than K, zero-pad.
4. **Concatenate** all scales' K-token outputs: `(B, num_scales * K, D)`

The result is a **fixed-size memory** (e.g. `3 * 32 = 96` tokens) regardless of input length. Each token in this memory carries information from a different temporal scale and position.

### 3. SelectiveSSMBlock — how the compression works

A pure-PyTorch implementation of Mamba's selective state space model (no CUDA kernels required):

```
Input x: (B, L, D)
    │
    ├──► in_proj ──► [x_hidden, z] split    (channel expansion: D → 2*expand*D)
    │                    │
    │               x_hidden
    │                    │
    │               depthwise causal conv1d (width=d_conv)
    │                    │
    │                  SiLU
    │                    │
    │               x_proj ──► [dt, B, C]   (content-dependent SSM params)
    │                    │
    │               dt_proj + softplus       (discretization step)
    │                    │
    │               sequential scan:
    │                 h_t = exp(dt*A) * h_{t-1} + dt*B*u_t
    │                 y_t = C_t · h_t
    │                    │
    │                    + D * x_hidden      (skip connection)
    │                    │
    │                    * SiLU(z)           (gated output)
    │                    │
    └──────────────► out_proj ──► (B, L, D)
```

Key design choices:
- **Content-dependent**: dt, B, C are computed from the input, so the SSM selectively decides what to remember at each step
- **S4D-Real initialization**: the A matrix is initialized as `log([1, 2, ..., d_state])` for stable long-range dynamics
- **No CUDA dependency**: runs on CPU/CUDA/MPS via standard PyTorch ops

### 4. Steerable Cross-Attention

Identical to DeepFusion: `x + tanh(gate) * cross_attn(norm(x), norm(ts_features))` with gate initialized to 0.

The **same** `ts_features` tensor (the 96-token memory) is used as context (K, V) for every fusion layer. Q comes from the current LLM hidden states.

### 5. Optional Gated Feed-Forward (`cross_attn_ff`)

When enabled, each fusion layer applies a feed-forward block **after** cross-attention:

```
Without FF (default):     decoder_layer → cross_attn
With FF (cross_attn_ff):  decoder_layer → cross_attn → gated_ff
```

The GatedFeedForward follows the same pattern as cross-attention:
- `x + tanh(ff_gate) * MLP(LayerNorm(x))`
- Gate initialized to 0 (starts as identity)
- MLP: `dim → dim*mult → dim` with GELU activation

This mirrors Flamingo's `GatedCrossAttentionBlock` which always pairs cross-attention with a feed-forward. The FF gives the model extra capacity to transform the fused representation at each layer.

## Why Fixed-Size Memory Matters

Consider a time series with 10,000 encoder tokens:

| Model | Cross-attn context per layer | Cost per layer |
|-------|------------------------------|----------------|
| **DeepFusion** | `10000 + 2500 + 625 = 13,125 tokens` | O(13,125 * seq_len) |
| **MambaFusion** | `32 + 32 + 32 = 96 tokens` (always) | O(96 * seq_len) |
| **Flamingo** | `64 tokens` (Perceiver Resampler) | O(64 * seq_len) |

MambaFusion pays a one-time O(N) cost for the SSM scan, then every decoder layer only attends to 96 tokens. This makes it scalable to arbitrarily long time series.

## Key Differences vs. DeepFusion

| Aspect | DeepFusion | MambaFusion |
|--------|------------|-------------|
| **Compression** | None — all multi-scale tokens passed directly | SSM compression + K-token sampling per scale |
| **Context size** | Variable: `N + ceil(N/4) + ceil(N/16)` — grows with input | Fixed: `num_scales * K` (e.g. 96) — constant |
| **Complexity** | O(N_total) per cross-attn layer | O(N) for encoding + O(K) per cross-attn layer |
| **Long sequences** | Cost grows linearly with length | Cost stays constant after SSM encoding |
| **Feed-forward** | No FF block | Optional gated FF after cross-attn |
| **Extra params** | Cross-attn + alignment only | Cross-attn + alignment + SSM blocks + (optional FF) |
| **Multi-scale pooling** | Returns concatenated tensor | Returns per-scale list (each scale gets its own SSM) |

## Key Differences vs. Flamingo

| Aspect | Flamingo | MambaFusion |
|--------|----------|-------------|
| **Dependency** | Requires `open_flamingo` library | Self-contained |
| **Compression** | Perceiver Resampler (attention-based, fixed latents) | SSM (recurrent, learned state compression) |
| **Context tokens** | Fixed `num_latents` (typically 64) | Fixed `num_scales * K` (e.g. 96) |
| **Multi-scale** | No | Yes — independent SSM per scale |
| **Encoding cost** | O(N * num_latents) from Perceiver cross-attention | O(N) from sequential SSM scan |
| **Feed-forward** | Always included (Flamingo's GatedCrossAttentionBlock) | Optional (`cross_attn_ff` flag) |
| **Special tokens** | `<image>` + `<\|endofchunk\|>` | `<ts>` only |

## Config Example

```yaml
model:
  type: mamba_fusion
  encoder:
    type: chronos2
    freeze: true
  projector: {}
  extra_kwargs:
    # Multi-scale (3 parallel branches)
    scales: [1, 4, 16]
    # SSM compression (one SSM per branch)
    num_tokens_per_scale: 32       # K tokens sampled per scale
    d_state: 16                    # SSM state dimension
    d_conv: 4                      # SSM convolution width
    expand: 2                      # SSM channel expansion factor
    # Cross-attention injection
    cross_attn_every_n_layers: 1
    cross_attn_heads: 8
    cross_attn_dim_head: 64
    cross_attn_dropout: 0.0
    # Optional feed-forward
    cross_attn_ff: false           # set true to add GatedFeedForward
    cross_attn_ff_mult: 4          # FF expansion factor (only if ff=true)
    freeze_lm_embeddings: false
```

## Trainable Parameter Groups

| Group | What |
|-------|------|
| `cross_attention` | All `SteerableCrossAttention` modules + `GatedFeedForward` (if enabled) |
| `memory_bank` | SSM blocks (one per scale) + LayerNorms |
| `alignment` | `AlignmentProjector` + `MultiScalePooling` LayerNorms |
| `encoder` | TS encoder (if not frozen) |
| `embeddings` | LLM input embeddings (if not frozen) |

The LLM backbone itself is frozen by default and optionally fine-tuned via LoRA.
