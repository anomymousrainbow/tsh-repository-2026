# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Qwen 3 backbone implementation."""

from typing import Any

from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from src.backbones.base import BaseBackbone


class QwenBackbone(BaseBackbone):
    """Backbone for Qwen 3 models (e.g., Qwen3-0.6B, Qwen3-4B).

    Handles tokenizer setup and model loading. Architecture-specific special
    tokens (e.g. Flamingo's ``<|endofchunk|>``) are added by the model, not here.
    """

    def __init__(self, model_id: str = "Qwen/Qwen3-0.6B", **kwargs: Any):
        super().__init__(model_id, **kwargs)
        self._model = None
        self._tokenizer = None

    def load_model(self, **kwargs: Any) -> PreTrainedModel:
        """Load the Qwen model from HuggingFace.

        Args:
            **kwargs: Passed to AutoModelForCausalLM.from_pretrained().
                Common options: device_map, torch_dtype, attn_implementation.

        Returns:
            The loaded Qwen model.
        """
        defaults = {
            "local_files_only": False,
            "trust_remote_code": True,
            "cache_dir": None,
            "attn_implementation": "eager",
        }
        defaults.update(kwargs)

        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, **defaults)

        # Resize embeddings if tokenizer has been loaded with extra tokens
        if self._tokenizer is not None:
            self._model.resize_token_embeddings(len(self._tokenizer))

        return self._model

    def load_tokenizer(self) -> PreTrainedTokenizer:
        """Load and configure the Qwen tokenizer.

        Qwen's tokenizer ships with a pad token (``<|endoftext|>``), so no
        special tokens need to be added. Architecture-specific special tokens
        are added by the model (e.g. Flamingo adds ``<|endofchunk|>``).

        Returns:
            Configured tokenizer.
        """
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            local_files_only=False,
            trust_remote_code=True,
            cache_dir=None,
        )

        # Qwen already has pad_token=<|endoftext|>, but guard just in case
        if self._tokenizer.pad_token is None:
            self._tokenizer.add_special_tokens({"pad_token": "<PAD>"})
            self._tokenizer.pad_token = "<PAD>"

        return self._tokenizer

    def get_prompt_template(self) -> str:
        """Return a simple prompt template for Qwen.

        Returns:
            Template string with {user} and {assistant} placeholders.
        """
        return "{user}{assistant}"

    def get_eos_token(self) -> str:
        """Return the native Qwen end-of-sequence token.

        Returns:
            The tokenizer's EOS token (``<|im_end|>`` for Qwen 3).
        """
        if self._tokenizer is not None:
            return self._tokenizer.eos_token
        return "<|im_end|>"  # Qwen 3 default

    @property
    def hidden_size(self) -> int:
        """Return the hidden dimension of the Qwen model."""
        if self._model is not None:
            config = self._model.config
            if hasattr(config, "hidden_size"):
                return config.hidden_size
        # Fallback defaults based on model name
        model_name = self.model_id.lower()
        if "4b" in model_name:
            return 2560
        return 1024  # Qwen3-0.6B default

    @property
    def num_layers(self) -> int:
        """Return the number of transformer layers."""
        if self._model is not None:
            config = self._model.config
            if hasattr(config, "num_hidden_layers"):
                return config.num_hidden_layers
        # Fallback defaults based on model name
        model_name = self.model_id.lower()
        if "4b" in model_name:
            return 36
        return 28  # Qwen3-0.6B default
