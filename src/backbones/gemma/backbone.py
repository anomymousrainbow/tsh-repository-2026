# SPDX-FileCopyrightText: 2026 Anonymous Authors
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Gemma 3 backbone implementation."""

from typing import Any

from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from src.backbones.base import BaseBackbone


class GemmaBackbone(BaseBackbone):
    """Backbone for Google Gemma 3 models (e.g., gemma-3-270m, gemma-3-1b-pt, gemma-3-4b-pt).

    Handles tokenizer setup and model loading. Architecture-specific special
    tokens (e.g. Flamingo's ``<|endofchunk|>``) are added by the model, not here.
    """

    def __init__(self, model_id: str = "google/gemma-3-1b-pt", **kwargs: Any):
        super().__init__(model_id, **kwargs)
        self._model = None
        self._tokenizer = None

    def load_model(self, **kwargs: Any) -> PreTrainedModel:
        """Load the Gemma model from HuggingFace.

        Args:
            **kwargs: Passed to AutoModelForCausalLM.from_pretrained().
                Common options: device_map, torch_dtype, attn_implementation.

        Returns:
            The loaded Gemma model.
        """
        defaults = {
            "local_files_only": False,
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
        """Load and configure the Gemma tokenizer.

        Gemma 3 ships with a built-in ``<pad>`` token (id=0), so no special
        tokens need to be added. Architecture-specific special tokens are added
        by the model (e.g. Flamingo adds ``<|endofchunk|>``).

        Returns:
            Configured tokenizer.
        """
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            local_files_only=False,
            cache_dir=None,
        )

        # Gemma 3 already has pad_token=<pad> (id=0), but guard just in case
        if self._tokenizer.pad_token is None:
            self._tokenizer.add_special_tokens({"pad_token": "<PAD>"})
            self._tokenizer.pad_token = "<PAD>"

        return self._tokenizer

    def get_prompt_template(self) -> str:
        """Return a simple prompt template for Gemma.

        Returns:
            Template string with {user} and {assistant} placeholders.
        """
        return "{user}{assistant}"

    def get_eos_token(self) -> str:
        """Return the native Gemma end-of-sequence token.

        Returns:
            The tokenizer's EOS token (``<eos>`` for Gemma 3).
        """
        if self._tokenizer is not None:
            return self._tokenizer.eos_token
        return "<eos>"  # Gemma 3 default

    @property
    def hidden_size(self) -> int:
        """Return the hidden dimension of the Gemma model."""
        if self._model is not None:
            config = self._model.config
            if hasattr(config, "hidden_size"):
                return config.hidden_size
        # Fallback defaults based on model name
        model_name = self.model_id.lower()
        if "4b" in model_name:
            return 2560
        if "270m" in model_name:
            return 640
        return 1152  # gemma-3-1b default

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
            return 34
        if "270m" in model_name:
            return 18
        return 26  # gemma-3-1b default
