# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0
"""FlamingoMamba: Flamingo + complementary multi-scale SSM memory bank.

Keeps Flamingo's proven architecture (Perceiver Resampler + gated cross-attention)
intact and adds multi-scale SSM memory tokens as complementary context.  The SSM
memory bank captures long-range temporal patterns at multiple scales while the
Perceiver handles attention-based compression — each path contributes
complementary information to the decoder's cross-attention layers.

Context tokens = Perceiver latents (M) + SSM memory tokens (num_scales * K).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, TYPE_CHECKING

import torch
import torch._dynamo
import torch.nn as nn
from einops import rearrange

from open_flamingo.src.flamingo_lm import FlamingoLMMixin, FlamingoLayer
from open_flamingo.src.utils import extend_instance

from src.backbones.base import BaseBackbone
from src.models.base import BaseModel
from src.models.ts_encoder import get_encoder
from src.models.projector import get_projector, get_projector_output_dim
from src.models.ts_llm.opentslm_flamingo.flamingo_encoder import (
    TimeSeriesFlamingoWithTrainableEncoder,
)
from src.components.alignment import AlignmentProjector
from src.components.multi_scale_pooling import MultiScalePooling
from src.components.ssm import MemoryBank
from src.datasets.util import (
    extend_time_series_to_match_patch_size_and_aggregate,
)

if TYPE_CHECKING:
    from src.utils.config import ExperimentConfig


# Monkey-patch FlamingoLayer for newer transformers compatibility (idempotent)
if not isinstance(getattr(FlamingoLayer, "attention_type", None), property):

    def _attention_type_property(self):
        return getattr(self.decoder_layer, "attention_type", None)

    FlamingoLayer.attention_type = property(_attention_type_property)  # type: ignore


from src.components.decoder_layers import _infer_decoder_layers_attr_name


# ---------------------------------------------------------------------------
# FlamingoMambaEncoder — extended inner model
# ---------------------------------------------------------------------------


class FlamingoMambaEncoder(TimeSeriesFlamingoWithTrainableEncoder):
    """Flamingo encoder extended with a complementary SSM memory bank.

    Produces both Perceiver Resampler tokens and multi-scale SSM memory
    tokens, concatenated along the token dimension before conditioning
    the decoder's cross-attention layers.
    """

    def __init__(
        self,
        *args,
        multi_scale_pool: MultiScalePooling,
        memory_bank: MemoryBank,
        ssm_alignment_proj: AlignmentProjector,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.multi_scale_pool = multi_scale_pool
        self.memory_bank = memory_bank
        self.ssm_alignment_proj = ssm_alignment_proj

        # Gate for the SSM memory path, independent of Flamingo's attn_gate.
        # Initialized to 0 → tanh(0)=0 → SSM tokens are zeroed out at init,
        # so the model starts as pure Flamingo.  The gate opens gradually as
        # the SSM path learns useful features.  If SSM doesn't help, the gate
        # stays near 0 and the model degrades gracefully to vanilla Flamingo.
        self.ssm_gate = nn.Parameter(torch.zeros(1))

    def _encode_vision_x(self, vision_x):
        """Encode TS via both Perceiver Resampler and SSM memory bank.

        Overrides parent to concatenate SSM memory tokens with perceiver
        tokens before conditioning decoder layers.  The SSM path is gated
        by ``tanh(ssm_gate)`` (initialized to 0) so the model starts as
        pure Flamingo and can gracefully degrade if SSM doesn't help.
        """
        if vision_x.ndim != 4:
            # Non-time-series path — fall through to parent
            super()._encode_vision_x(vision_x)
            return

        b, T, F, features = vision_x.shape

        # --- Encoder stage (identical to parent) ---
        if getattr(self.vision_encoder, "multi_variable", False):
            vision_x = rearrange(vision_x, "b T F c -> (b T) c F")
            vision_x = self.vision_encoder(vision_x)
            vision_x = rearrange(vision_x, "(b T) V N D -> b T V N D", b=b, T=T)
            vision_x = rearrange(vision_x, "b T V N D -> b T (V N) D")
            vision_x = vision_x.unsqueeze(2)
            F = 1
        else:
            vision_x = rearrange(vision_x, "b T F c -> (b T F) c")
            vision_x = self.vision_encoder(vision_x)
            vision_x = rearrange(vision_x, "(b T F) p d -> b T F p d", b=b, T=T, F=F)

        # Save encoder output for the SSM path (perceiver does not modify in-place)
        encoded = vision_x  # (b, T, F_eff, patches, enc_dim)

        # --- Perceiver path (identical to parent) ---
        if self._projector_handles_5d:
            perceiver_out = self.perceiver(encoded)
        else:
            perceiver_out = self.perceiver(rearrange(encoded, "b T F p d -> b T (F p) d"))
        # perceiver_out: (b, T, M, vis_dim)

        # --- SSM memory path (gated) ---
        ssm_input = rearrange(encoded, "b T F p d -> (b T) (F p) d")
        scale_features = self.multi_scale_pool(ssm_input)
        memory = self.memory_bank(scale_features)  # (b*T, K_total, enc_dim)
        memory = self.ssm_alignment_proj(memory)  # (b*T, K_total, vis_dim)
        memory = rearrange(memory, "(b T) K d -> b T K d", b=b, T=T)

        # Gate: tanh(0)=0 at init → SSM tokens start as zeros → pure Flamingo.
        # Two-level gating: this gate controls SSM contribution independently
        # from Flamingo's attn_gate which controls overall cross-attention.
        memory = torch.tanh(self.ssm_gate) * memory

        # --- Concatenate perceiver + gated SSM memory tokens ---
        vision_x = torch.cat([perceiver_out, memory], dim=2)

        # --- Condition decoder layers ---
        for layer in self.lang_encoder._get_decoder_layers():
            layer.condition_vis_x(vision_x)


# ---------------------------------------------------------------------------
# FlamingoMambaModel — outer model
# ---------------------------------------------------------------------------


class FlamingoMambaModel(BaseModel):
    """Flamingo + complementary multi-scale SSM memory bank.

    Builds on Flamingo's proven architecture (Perceiver Resampler + gated
    cross-attention) and adds multi-scale SSM memory tokens that capture
    long-range temporal patterns.  The SSM tokens are concatenated with
    the Perceiver tokens so the decoder cross-attention attends to both.
    """

    EOC_TOKEN = "<|endofchunk|>"
    MEDIA_TOKEN = "<image>"

    def __init__(
        self,
        device: str,
        backbone: BaseBackbone,
        model: FlamingoMambaEncoder,
        text_tokenizer: Any,
        freeze_lm_embeddings: bool = False,
    ):
        super().__init__(device)
        self.backbone = backbone
        self.model = model
        self.llm = model  # alias used by generate()
        self.text_tokenizer = text_tokenizer
        self.freeze_lm_embeddings = freeze_lm_embeddings

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: "ExperimentConfig", device: str) -> "FlamingoMambaModel":
        from src.backbones import get_backbone

        enc = dict(config.model.encoder)
        flam = config.model.extra_kwargs
        proj = dict(config.model.projector)

        # --- Backbone ---
        backbone_cls = get_backbone(config.backbone.name)
        backbone = backbone_cls(model_id=config.backbone.model_id)

        # --- Tokenizer ---
        text_tokenizer = backbone.load_tokenizer()
        text_tokenizer.add_special_tokens({"additional_special_tokens": [cls.EOC_TOKEN, cls.MEDIA_TOKEN]})

        # --- LLM ---
        lang_encoder = backbone.load_model(device_map={"": device})
        extend_instance(lang_encoder, FlamingoLMMixin)

        decoder_layers_attr_name = _infer_decoder_layers_attr_name(lang_encoder)
        lang_encoder.set_decoder_layers_attr_name(decoder_layers_attr_name)
        lang_encoder.resize_token_embeddings(len(text_tokenizer))

        # Fix Gemma3 hidden_size
        if hasattr(lang_encoder.config, "text_config") and hasattr(lang_encoder.config.text_config, "hidden_size"):
            if not hasattr(lang_encoder.config, "hidden_size"):
                lang_encoder.config.hidden_size = lang_encoder.config.text_config.hidden_size

        # --- Encoder ---
        encoder_type = enc.pop("type", "cnn_tokenizer")
        trained_patches = enc.pop("trained_patches", 2500)
        max_patches = enc.pop("max_patches", 3500)
        freeze_encoder = enc.pop("freeze", False)

        if "embed_dim" in enc:
            enc["output_dim"] = enc.pop("embed_dim")
        enc.pop("num_channels", None)

        encoder_cls = get_encoder(encoder_type)
        default_encoder_kwargs: dict[str, Any] = {
            "max_patches": max_patches,
            "trained_patches": trained_patches,
        }
        default_encoder_kwargs.update(enc)
        time_series_encoder = encoder_cls(**default_encoder_kwargs).to(device)

        if freeze_encoder:
            time_series_encoder.requires_grad_(False)
            time_series_encoder.freeze = True  # type: ignore[attr-defined]

        enc_dim = time_series_encoder.output_dim

        # --- Projector (Perceiver Resampler by default) ---
        projector_type = proj.pop("type", "perceiver_resampler")
        if "num_latents" not in proj:
            num_latents_compat = flam.get("num_latents")
            if num_latents_compat is not None:
                proj["num_latents"] = num_latents_compat
        projector_kwargs = proj if proj else None

        proj_cls = get_projector(projector_type)
        proj_kw: dict[str, Any] = {"dim": enc_dim}
        if projector_kwargs:
            proj_kw.update(projector_kwargs)
        projector_instance = proj_cls(**proj_kw)
        vis_dim = get_projector_output_dim(projector_instance, enc_dim)

        # --- SSM memory bank components ---
        scales = flam.get("scales", [1, 4, 16])
        num_tokens_per_scale = flam.get("num_tokens_per_scale", 16)
        d_state = flam.get("d_state", 16)
        d_conv = flam.get("d_conv", 4)
        expand = flam.get("expand", 2)

        multi_scale_pool = MultiScalePooling(enc_dim, scales=scales, return_list=True)
        memory_bank = MemoryBank(
            enc_dim=enc_dim,
            num_tokens_per_scale=num_tokens_per_scale,
            scales=scales,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        ssm_alignment_proj = AlignmentProjector(enc_dim, vis_dim)

        # --- Inner model (Flamingo + SSM memory) ---
        cross_attn_every_n = flam.get("cross_attn_every_n_layers", 1)

        model = FlamingoMambaEncoder(
            SimpleNamespace(visual=time_series_encoder),
            lang_encoder,
            text_tokenizer.encode(cls.EOC_TOKEN)[-1],
            text_tokenizer.encode(cls.MEDIA_TOKEN)[-1],
            vis_dim=vis_dim,
            cross_attn_every_n_layers=cross_attn_every_n,
            projector_instance=projector_instance,
            multi_scale_pool=multi_scale_pool,
            memory_bank=memory_bank,
            ssm_alignment_proj=ssm_alignment_proj,
        )

        # Ensure vision_encoder is a PyTorch module
        if not hasattr(model.vision_encoder, "parameters"):
            if hasattr(model.vision_encoder, "visual"):
                model.vision_encoder = model.vision_encoder.visual
            else:
                raise ValueError(f"vision_encoder is not a PyTorch module. Got type: {type(model.vision_encoder)}")

        # Align all components to the LLM's dtype
        llm_dtype = next(lang_encoder.parameters()).dtype
        model.vision_encoder.to(llm_dtype)
        model.perceiver.to(llm_dtype)
        model.lang_encoder.gated_cross_attn_layers.to(llm_dtype)
        model.multi_scale_pool.to(llm_dtype)
        model.memory_bank.to(llm_dtype)
        model.ssm_alignment_proj.to(llm_dtype)

        freeze_lm_embeddings = flam.get("freeze_lm_embeddings", False)

        instance = cls(
            device=device,
            backbone=backbone,
            model=model,
            text_tokenizer=text_tokenizer,
            freeze_lm_embeddings=freeze_lm_embeddings,
        )

        total_ssm = len(scales) * num_tokens_per_scale
        num_perceiver = proj_kw.get("num_latents", 64)
        print(
            f"FlamingoMamba: {num_perceiver} perceiver + {total_ssm} SSM memory "
            f"= {num_perceiver + total_ssm} total context tokens, "
            f"scales={scales}, cross_attn_every={cross_attn_every_n}"
        )

        return instance

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def tokenizer(self):
        return self.text_tokenizer

    # ------------------------------------------------------------------
    # BaseModel interface
    # ------------------------------------------------------------------

    def prepare_batch(
        self,
        batch: list[dict[str, Any]],
        training: bool = True,
        normalize: bool = False,
    ) -> dict[str, torch.Tensor]:
        patch_size = getattr(self.model.vision_encoder, "patch_size", 1)
        batch = extend_time_series_to_match_patch_size_and_aggregate(
            batch,
            patch_size=patch_size,
            normalize=normalize,
        )

        def pad_time_series(batch, max_length=None):
            time_series = [item["time_series"] for item in batch]
            if max_length is None:
                max_length = max(ts.shape[1] for ts in time_series)
            padded_series = []
            for ts in time_series:
                current_length = ts.shape[1]
                if current_length < max_length:
                    padding_shape = list(ts.shape)
                    padding_shape[1] = max_length - current_length
                    padding = torch.zeros(padding_shape, device=ts.device, dtype=ts.dtype)
                    padded = torch.cat([ts, padding], dim=1)
                else:
                    padded = ts[:, :max_length]
                padded_series.append(padded)
            return torch.stack(padded_series)

        cast_dtype = next(self.model.lang_encoder.parameters()).dtype
        tokenizer = self.text_tokenizer
        media_token_id = tokenizer(self.MEDIA_TOKEN, add_special_tokens=False)["input_ids"][-1]
        endofchunk_token_id = tokenizer(self.EOC_TOKEN, add_special_tokens=False)["input_ids"][-1]

        time_series = pad_time_series(batch).to(self.device, dtype=cast_dtype, non_blocking=True)

        text_inputs = []
        prompt_lengths = []

        for item in batch:
            prompt_text = item["pre_prompt"]
            for ts_text in item["time_series_text"]:
                prompt_text += (
                    f" {tokenizer.decode([media_token_id])} {ts_text} {tokenizer.decode([endofchunk_token_id])}"
                )
            if item["post_prompt"]:
                prompt_text += f" {item['post_prompt']}"

            if not training:
                text_inputs.append(prompt_text)
                continue

            prompt_tokens = tokenizer(prompt_text, add_special_tokens=False).input_ids
            prompt_lengths.append(len(prompt_tokens))
            full_text = prompt_text + f" {item['answer']}"
            text_inputs.append(full_text)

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

        labels = torch.full_like(input_ids, -100)
        for i, prompt_length in enumerate(prompt_lengths):
            non_padding_indices = torch.where(input_ids[i] != tokenizer.pad_token_id)[0]
            answer_indices = non_padding_indices[non_padding_indices >= prompt_length]
            if len(answer_indices) > 0:
                labels[i, answer_indices] = input_ids[i, answer_indices]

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
        # Flamingo expects (B, T, channels, seq_len) with T=1
        vision_x = time_series.unsqueeze(1)
        output = self.model(
            vision_x=vision_x,
            lang_x=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        return {"loss": output[0]}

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
                vision_x = time_series.unsqueeze(1)
                gen_ids = self.llm.generate(
                    vision_x=vision_x,
                    lang_x=input_ids,
                    attention_mask=attention_mask,
                    **generate_kwargs,
                )
                return gen_ids[:, input_ids.shape[1] :]
        finally:
            torch._dynamo.config.disable = original_disable

    def get_backbone_module(self) -> nn.Module:
        return self.model.lang_encoder

    def get_trainable_parameters(self) -> dict[str, list[nn.Parameter]]:
        groups: dict[str, list[nn.Parameter]] = {}
        if not getattr(self.model.vision_encoder, "freeze", False):
            groups["encoder"] = list(self.model.vision_encoder.parameters())
        groups["projector"] = list(self.model.perceiver.parameters())
        groups["cross_attention"] = list(self.model.lang_encoder.gated_cross_attn_layers.parameters())
        groups["memory_bank"] = list(self.model.memory_bank.parameters())
        groups["ssm_alignment"] = list(self.model.ssm_alignment_proj.parameters()) + list(
            self.model.multi_scale_pool.parameters()
        ) + [self.model.ssm_gate]
        if not self.freeze_lm_embeddings:
            groups["embeddings"] = list(self.model.lang_encoder.get_input_embeddings().parameters())
        return groups

    def get_eos_token(self) -> str:
        return self.EOC_TOKEN
