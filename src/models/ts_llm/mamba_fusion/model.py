# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0
"""MambaFusion: multi-scale recurrent memory TSLM.

Compresses time-series features through selective SSM blocks at multiple
temporal scales, producing a fixed-size memory of K tokens per scale
regardless of input length. This gives O(N) encoding + O(K) per-layer
injection — scalable to arbitrarily long contexts while preserving
multi-layer injection and multi-scale temporal resolution.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import torch
import torch._dynamo
import torch.nn as nn

from src.backbones.base import BaseBackbone
from src.models.base import BaseModel
from src.models.ts_encoder import get_encoder
from src.datasets.util import extend_time_series_to_match_patch_size_and_aggregate
from src.components.decoder_layers import (
    _infer_decoder_layers_attr_name,
    _get_decoder_layers,
    _set_decoder_layers,
)
from src.models.ts_llm.mamba_fusion.modules import (
    AlignmentProjector,
    GatedFeedForward,
    MemoryBank,
    MultiScalePooling,
    SteerableCrossAttention,
    MambaFusionLayer,
)

if TYPE_CHECKING:
    from src.utils.config import ExperimentConfig


# ---------------------------------------------------------------------------
# MambaFusionModel
# ---------------------------------------------------------------------------


class MambaFusionModel(BaseModel):
    """Multi-scale recurrent memory TSLM with SSM compression."""

    TS_TOKEN = "<ts>"

    def __init__(
        self,
        device: str,
        backbone: BaseBackbone,
        ts_encoder: nn.Module,
        multi_scale_pool: MultiScalePooling,
        memory_bank: MemoryBank,
        alignment_proj: AlignmentProjector,
        llm_model: nn.Module,
        text_tokenizer: Any,
        fusion_layers: nn.ModuleList,
        freeze_lm_embeddings: bool = False,
    ):
        super().__init__(device)

        self.backbone = backbone
        self.ts_encoder = ts_encoder
        self.multi_scale_pool = multi_scale_pool
        self.memory_bank = memory_bank
        self.alignment_proj = alignment_proj
        self.llm_model = llm_model
        self.text_tokenizer = text_tokenizer
        self.fusion_layers = fusion_layers
        self.freeze_lm_embeddings = freeze_lm_embeddings

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: "ExperimentConfig", device: str) -> "MambaFusionModel":
        from src.backbones import get_backbone

        enc_cfg = dict(config.model.encoder)
        extra = config.model.extra_kwargs

        # --- Backbone ---
        backbone_cls = get_backbone(config.backbone.name)
        backbone = backbone_cls(model_id=config.backbone.model_id)

        # --- Tokenizer ---
        text_tokenizer = backbone.load_tokenizer()
        text_tokenizer.add_special_tokens({"additional_special_tokens": [cls.TS_TOKEN]})

        # --- LLM ---
        llm_model = backbone.load_model(device_map={"": device})

        # Fix Gemma3 hidden_size
        if hasattr(llm_model.config, "text_config") and hasattr(llm_model.config.text_config, "hidden_size"):
            if not hasattr(llm_model.config, "hidden_size"):
                llm_model.config.hidden_size = llm_model.config.text_config.hidden_size

        llm_model.resize_token_embeddings(len(text_tokenizer))
        llm_dim = llm_model.config.hidden_size

        # --- Encoder ---
        encoder_type = enc_cfg.pop("type", "chronos2")
        freeze_encoder = enc_cfg.pop("freeze", True)
        encoder_cls = get_encoder(encoder_type)
        ts_encoder = encoder_cls(**enc_cfg).to(device)
        if freeze_encoder:
            ts_encoder.requires_grad_(False)
            ts_encoder.freeze = True

        enc_dim = ts_encoder.output_dim

        # --- Multi-scale pooling (returns per-scale list) ---
        scales = extra.get("scales", [1, 4, 16])
        multi_scale_pool = MultiScalePooling(enc_dim, scales=scales, return_list=True)

        # --- Memory bank (SSM compression + attention pooling) ---
        num_tokens_per_scale = extra.get("num_tokens_per_scale", 32)
        d_state = extra.get("d_state", 16)
        d_conv = extra.get("d_conv", 4)
        expand = extra.get("expand", 2)
        pool_heads = extra.get("pool_heads", 8)
        pool_dim_head = extra.get("pool_dim_head", 64)
        memory_bank = MemoryBank(
            enc_dim=enc_dim,
            num_tokens_per_scale=num_tokens_per_scale,
            scales=scales,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            pool_heads=pool_heads,
            pool_dim_head=pool_dim_head,
        )

        # --- Alignment projector ---
        alignment_proj = AlignmentProjector(enc_dim, llm_dim)

        # --- Cross-attention layers ---
        cross_attn_every_n = extra.get("cross_attn_every_n_layers", 1)
        num_heads = extra.get("cross_attn_heads", 8)
        dim_head = extra.get("cross_attn_dim_head", 64)
        cross_attn_dropout = extra.get("cross_attn_dropout", 0.0)
        use_ff = extra.get("cross_attn_ff", False)
        ff_mult = extra.get("cross_attn_ff_mult", 4)

        decoder_attr = _infer_decoder_layers_attr_name(llm_model)
        orig_layers = _get_decoder_layers(llm_model, decoder_attr)
        num_llm_layers = len(orig_layers)

        new_layers = nn.ModuleList()
        fusion_wrappers: list[MambaFusionLayer] = []

        for i, layer in enumerate(orig_layers):
            if (i + 1) % cross_attn_every_n == 0:
                cross_attn = SteerableCrossAttention(
                    dim=llm_dim,
                    num_heads=num_heads,
                    dim_head=dim_head,
                    dropout=cross_attn_dropout,
                )
                ff = GatedFeedForward(llm_dim, mult=ff_mult) if use_ff else None
                wrapper = MambaFusionLayer(layer, cross_attn, ff=ff)
                new_layers.append(wrapper)
                fusion_wrappers.append(wrapper)
            else:
                new_layers.append(layer)

        _set_decoder_layers(llm_model, decoder_attr, new_layers)
        fusion_layers = nn.ModuleList(fusion_wrappers)

        # --- Align dtypes to LLM ---
        llm_dtype = next(llm_model.parameters()).dtype
        ts_encoder.to(llm_dtype)
        multi_scale_pool.to(llm_dtype)
        memory_bank.to(llm_dtype)
        alignment_proj.to(llm_dtype)
        for fl in fusion_wrappers:
            fl.cross_attn.to(llm_dtype)
            if fl.ff is not None:
                fl.ff.to(llm_dtype)

        freeze_lm_embeddings = extra.get("freeze_lm_embeddings", False)

        model = cls(
            device=device,
            backbone=backbone,
            ts_encoder=ts_encoder,
            multi_scale_pool=multi_scale_pool,
            memory_bank=memory_bank,
            alignment_proj=alignment_proj,
            llm_model=llm_model,
            text_tokenizer=text_tokenizer,
            fusion_layers=fusion_layers,
            freeze_lm_embeddings=freeze_lm_embeddings,
        )

        total_tokens = len(scales) * num_tokens_per_scale
        ff_str = f", ff_mult={ff_mult}" if use_ff else ", no ff"
        print(
            f"MambaFusion: {len(fusion_wrappers)}/{num_llm_layers} layers wrapped "
            f"(every {cross_attn_every_n}), scales={scales}, "
            f"K={num_tokens_per_scale}/scale, total={total_tokens} memory tokens{ff_str}"
        )

        return model

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def tokenizer(self):
        return self.text_tokenizer

    # ------------------------------------------------------------------
    # TS encoding
    # ------------------------------------------------------------------

    def _encode_ts(self, time_series: torch.Tensor) -> torch.Tensor:
        """Encode time series, compress via SSM, and project to LLM space.

        Args:
            time_series: ``(B, C, L)``

        Returns:
            ``(B, num_scales * K, llm_dim)`` fixed-size memory tokens.
        """
        B, C, L = time_series.shape
        # Flatten channels: (B*C, L)
        flat = time_series.reshape(B * C, L)
        # Encoder: (B*C, N, enc_dim)
        encoded = self.ts_encoder(flat)
        # Reshape: (B, C*N, enc_dim)
        _, N, D = encoded.shape
        encoded = encoded.reshape(B, C * N, D)
        # Multi-scale pooling: list of (B, N_s, enc_dim)
        scale_features = self.multi_scale_pool(encoded)
        # SSM compression + sampling: (B, num_scales * K, enc_dim)
        memory = self.memory_bank(scale_features)
        # Alignment: (B, num_scales * K, llm_dim)
        return self.alignment_proj(memory)

    # ------------------------------------------------------------------
    # Conditioning helpers
    # ------------------------------------------------------------------

    def _condition_fusion_layers(self, ts_features: torch.Tensor) -> None:
        for fl in self.fusion_layers:
            fl.ts_features = ts_features

    def _clear_fusion_layers(self) -> None:
        for fl in self.fusion_layers:
            fl.ts_features = None

    # ------------------------------------------------------------------
    # BaseModel interface
    # ------------------------------------------------------------------

    def prepare_batch(
        self,
        batch: list[dict[str, Any]],
        training: bool = True,
        normalize: bool = False,
    ) -> dict[str, torch.Tensor]:
        patch_size = getattr(self.ts_encoder, "patch_size", 1)
        batch = extend_time_series_to_match_patch_size_and_aggregate(
            batch, patch_size=patch_size, normalize=normalize,
        )

        # Pad TS to max length in batch
        time_series_list = [item["time_series"] for item in batch]
        max_length = max(ts.shape[1] for ts in time_series_list)
        padded = []
        for ts in time_series_list:
            if ts.shape[1] < max_length:
                pad_shape = list(ts.shape)
                pad_shape[1] = max_length - ts.shape[1]
                padding = torch.zeros(pad_shape, device=ts.device, dtype=ts.dtype)
                padded.append(torch.cat([ts, padding], dim=1))
            else:
                padded.append(ts[:, :max_length])

        cast_dtype = next(self.llm_model.parameters()).dtype
        time_series = torch.stack(padded).to(self.device, dtype=cast_dtype, non_blocking=True)

        tokenizer = self.text_tokenizer

        # Build text
        text_inputs = []
        prompt_lengths = []

        for item in batch:
            prompt_text = item["pre_prompt"]
            for ts_text in item["time_series_text"]:
                prompt_text += f" {self.TS_TOKEN} {ts_text}"
            if item["post_prompt"]:
                prompt_text += f" {item['post_prompt']}"

            if not training:
                text_inputs.append(prompt_text)
                continue

            prompt_tokens = tokenizer(prompt_text, add_special_tokens=False).input_ids
            prompt_lengths.append(len(prompt_tokens))
            full_text = prompt_text + f" {item['answer']}"
            text_inputs.append(full_text)

        # Tokenize
        original_padding_side = tokenizer.padding_side
        if not training:
            tokenizer.padding_side = "left"

        tokenized = tokenizer(text_inputs, padding="longest", return_tensors="pt")
        input_ids = tokenized.input_ids.to(self.device, non_blocking=True)
        attention_mask = tokenized.attention_mask.to(self.device, non_blocking=True)

        tokenizer.padding_side = original_padding_side

        if not training:
            return {
                "time_series": time_series,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": None,
            }

        # Labels: mask prompt with -100
        labels = torch.full_like(input_ids, -100)
        for i, prompt_length in enumerate(prompt_lengths):
            non_pad = torch.where(input_ids[i] != tokenizer.pad_token_id)[0]
            answer_idx = non_pad[non_pad >= prompt_length]
            if len(answer_idx) > 0:
                labels[i, answer_idx] = input_ids[i, answer_idx]

        return {
            "time_series": time_series,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def forward(
        self,
        time_series: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        ts_features = self._encode_ts(time_series)
        self._condition_fusion_layers(ts_features)
        try:
            outputs = self.llm_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
        finally:
            self._clear_fusion_layers()
        return {"loss": outputs.loss}

    def generate(
        self,
        time_series: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **generate_kwargs: Any,
    ) -> torch.Tensor:
        original_disable = torch._dynamo.config.disable
        torch._dynamo.config.disable = True
        try:
            with torch.inference_mode():
                ts_features = self._encode_ts(time_series)
                self._condition_fusion_layers(ts_features)
                try:
                    gen_ids = self.llm_model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        pad_token_id=self.text_tokenizer.pad_token_id,
                        **generate_kwargs,
                    )
                finally:
                    self._clear_fusion_layers()
                return gen_ids[:, input_ids.shape[1]:]
        finally:
            torch._dynamo.config.disable = original_disable

    def get_backbone_module(self) -> nn.Module:
        return self.llm_model

    def get_trainable_parameters(self) -> dict[str, list[nn.Parameter]]:
        cross_attn_params = [p for fl in self.fusion_layers for p in fl.cross_attn.parameters()]
        ff_params = [p for fl in self.fusion_layers if fl.ff is not None for p in fl.ff.parameters()]
        groups: dict[str, list[nn.Parameter]] = {
            "cross_attention": cross_attn_params + ff_params,
            "memory_bank": list(self.memory_bank.parameters()),
            "alignment": list(self.alignment_proj.parameters()) + list(self.multi_scale_pool.parameters()),
        }
        if not getattr(self.ts_encoder, "freeze", False):
            groups["encoder"] = list(self.ts_encoder.parameters())
        if not self.freeze_lm_embeddings:
            groups["embeddings"] = list(self.llm_model.get_input_embeddings().parameters())
        return groups

    def get_eos_token(self) -> str:
        return self.text_tokenizer.eos_token
