# SPDX-License-Identifier: CC-BY-NC-4.0
"""
AFLEC — Agentic FLamingo with Encoder Classifier.

Extends OpenTSLMFlamingo with:
  - AFLEC special tokens (<think>, <bout>, <answer>)
  - Frozen HAR classifier for bout classification
  - Agentic generation loop: orchestrator emits <bout> tags, receives
    classifier results, and reasons to a final <answer>
  - Label masking for [Classifier results] blocks during SFT
"""

from __future__ import annotations

import logging
from typing import Any, TYPE_CHECKING

import torch
import torch._dynamo
import torch.nn as nn

from src.models.ts_llm.opentslm_flamingo.flamingo import OpenTSLMFlamingo
from src.models.ts_llm.aflec.bout_utils import (
    AFLEC_TOKENS,
    ANSWER_CLOSE,
    CLASSIFIER_RESULTS_HEADER,
    OracleClassifier,
    parse_bout_tags,
    format_classifier_results,
    format_chunk_results,
    bout_timestamps_to_sample_indices,
)
from src.models.ts_llm.aflec.har_classifier import HARClassifier

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from src.utils.config import ExperimentConfig


# Default source Hz of the accelerometer data in TS-Haystack
SOURCE_HZ = 100
# Target Hz for the HAR classifier (OxWearables encoder expects 30 Hz)
CLASSIFIER_HZ = 30


class AFLECModel(OpenTSLMFlamingo):
    """Agentic Flamingo with a frozen HAR classifier for bout classification.

    During SFT training, the model learns to produce multi-turn AFLEC traces.
    The [Classifier results] blocks in the training data are masked in labels
    so the model only learns to generate orchestrator turns.

    During inference, the model generates text, and when <bout> tags are
    detected, the classifier is called on the corresponding time series
    segments. Results are injected as text and generation continues.
    """

    def __init__(
        self,
        device: str,
        classifier_path: str | None = None,
        classifier_mode: str = "real",
        max_bout_queries: int = 3,
        max_new_tokens: int = 500,
        **flamingo_kwargs,
    ):
        super().__init__(device=device, **flamingo_kwargs)

        # Add AFLEC tokens as regular tokens (not special — survive skip_special_tokens).
        # Critically, CLASSIFIER_RESULTS_HEADER is in this list so it becomes
        # a single token.  This lets us add it to eos_token_id — generation
        # stops natively when the model emits it, just like tool-call tokens.
        self.text_tokenizer.add_tokens(AFLEC_TOKENS)
        self.model.lang_encoder.resize_token_embeddings(len(self.text_tokenizer))

        # Single-token IDs for EOS-based generation control
        self._classifier_header_id = self.text_tokenizer.encode(
            CLASSIFIER_RESULTS_HEADER, add_special_tokens=False
        )[0]
        self._answer_close_id = self.text_tokenizer.encode(
            ANSWER_CLOSE, add_special_tokens=False
        )[0]

        self.max_bout_queries = max_bout_queries
        self.max_new_tokens = max_new_tokens
        self.classifier_mode = classifier_mode  # "real" or "oracle"

        # Load frozen classifier (not needed in oracle mode)
        self.classifier: HARClassifier | None = None
        if classifier_path is not None and classifier_mode != "oracle":
            self.classifier = HARClassifier.load(classifier_path, device=device)
            for p in self.classifier.parameters():
                p.requires_grad = False

    @classmethod
    def from_config(cls, config: "ExperimentConfig", device: str) -> "AFLECModel":
        """Construct AFLEC model from config.

        Expects ``config.model.extra_kwargs`` to contain:
          - ``classifier.checkpoint_path``: path to trained HAR classifier
          - ``max_bout_queries``: max bout queries per generation (default 3)
        Plus all standard Flamingo config keys.
        """
        from src.backbones import get_backbone

        enc = dict(config.model.encoder)
        flam = config.model.extra_kwargs
        proj = dict(config.model.projector)

        encoder_type = enc.pop("type", "cnn_tokenizer")
        trained_patches = enc.pop("trained_patches", 2500)
        max_patches = enc.pop("max_patches", 3500)

        if "embed_dim" in enc:
            enc["output_dim"] = enc.pop("embed_dim")
        enc.pop("num_channels", None)

        encoder_kwargs = enc if enc else None

        backbone_cls = get_backbone(config.backbone.name)
        backbone = backbone_cls(model_id=config.backbone.model_id)

        projector_type = proj.pop("type", "perceiver_resampler")
        if "num_latents" not in proj:
            num_latents_compat = flam.get("num_latents")
            if num_latents_compat is not None:
                proj["num_latents"] = num_latents_compat
        projector_kwargs = proj if proj else None

        # AFLEC-specific config
        classifier_config = flam.get("classifier", {})
        classifier_path = classifier_config.get("checkpoint_path")
        classifier_mode = classifier_config.get("mode", "real")
        max_bout_queries = flam.get("max_bout_queries", 3)
        max_new_tokens = flam.get("max_new_tokens", 500)

        return cls(
            device=device,
            backbone=backbone,
            encoder=encoder_type,
            trained_patches=trained_patches,
            max_patches=max_patches,
            projector_type=projector_type,
            projector_kwargs=projector_kwargs,
            cross_attn_every_n_layers=flam.get("cross_attn_every_n_layers", 1),
            freeze_lm_embeddings=flam.get("freeze_lm_embeddings", False),
            encoder_kwargs=encoder_kwargs,
            classifier_path=classifier_path,
            classifier_mode=classifier_mode,
            max_bout_queries=max_bout_queries,
            max_new_tokens=max_new_tokens,
        )

    # ------------------------------------------------------------------
    # Training: mask [Classifier results] blocks in labels
    # ------------------------------------------------------------------

    def prepare_batch(
        self,
        batch: list[dict[str, Any]],
        training: bool = True,
        normalize: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Prepare batch with classifier-results label masking.

        Calls the parent Flamingo prepare_batch, then masks any
        [Classifier results] blocks in the labels so the model does not
        learn to predict classifier output text.

        When ``training=False``, also includes AFLEC metadata needed by
        ``generate()`` for the agentic bout loop (timestamps, needles, etc.).
        """
        result = super().prepare_batch(batch, training=training, normalize=normalize)

        if training and result["labels"] is not None:
            result["labels"] = self._mask_classifier_results(
                result["input_ids"], result["labels"]
            )

        if not training:
            # Forward metadata for agentic generation
            result["recording_start"] = [s.get("recording_time_start", "") for s in batch]
            result["recording_end"] = [s.get("recording_time_end", "") for s in batch]
            result["context_length"] = [s.get("context_length_samples", 0) for s in batch]
            result["needles"] = [s.get("needles", "[]") for s in batch]
            result["difficulty_config"] = [s.get("difficulty_config", "{}") for s in batch]

        return result

    def _mask_classifier_results(
        self, input_ids: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Mask classifier result *lines* in labels with -100.

        The ``[Classifier results]`` header token itself is NOT masked — the
        model must learn to emit it (it's the tool-call token).  Only the
        result lines that follow are masked, up to the next ``<think>`` or
        ``<answer>`` token.
        """
        header_id = self._classifier_header_id

        think_open_ids = self.text_tokenizer.encode(
            "<think>", add_special_tokens=False
        )
        answer_open_ids = self.text_tokenizer.encode(
            "<answer>", add_special_tokens=False
        )

        boundary_tokens = set()
        if think_open_ids:
            boundary_tokens.add(think_open_ids[0])
        if answer_open_ids:
            boundary_tokens.add(answer_open_ids[0])

        labels = labels.clone()
        batch_size, seq_len = input_ids.shape

        for b in range(batch_size):
            ids = input_ids[b].tolist()
            i = 0
            while i < seq_len:
                if ids[i] == header_id:
                    # Keep the header token learnable — mask only the
                    # result lines AFTER it until the next boundary.
                    j = i + 1
                    while j < seq_len and ids[j] not in boundary_tokens:
                        j += 1
                    labels[b, i + 1 : j] = -100
                    i = j
                else:
                    i += 1

        return labels

    # ------------------------------------------------------------------
    # Inference: agentic generation with classifier calls
    # ------------------------------------------------------------------

    def generate(
        self,
        time_series: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **generate_kwargs: Any,
    ) -> torch.Tensor:
        """Agentic generation with bout classification loop.

        For each sample in the batch, generates text iteratively:
        1. Generate until <answer> is found or <bout> tags are emitted
        2. If <bout> tags found: classify the corresponding TS segments,
           inject [Classifier results] text, continue generating
        3. Repeat up to max_bout_queries rounds

        Falls back to standard Flamingo generate if no classifier is loaded.

        Args:
            time_series: (B, channels, seq_len)
            input_ids: (B, prompt_len)
            attention_mask: (B, prompt_len)
            **generate_kwargs: max_new_tokens, temperature, etc.
                Also accepts recording_start, recording_end, context_length
                for timestamp-to-index conversion.

        Returns:
            Generated token IDs (B, max_generated_len), answer-only
            (prompt stripped). Shorter sequences are right-padded.
        """
        # Pop AFLEC-specific kwargs before passing to LLM generate
        recording_start = generate_kwargs.pop("recording_start", "")
        recording_end = generate_kwargs.pop("recording_end", "")
        context_length = generate_kwargs.pop("context_length", time_series.shape[2])
        # Oracle metadata (lists, one per batch element)
        sample_needles = generate_kwargs.pop("needles", None)
        sample_difficulty = generate_kwargs.pop("difficulty_config", None)

        has_classifier = self.classifier is not None or self.classifier_mode == "oracle"
        if not has_classifier:
            return super().generate(
                time_series, input_ids, attention_mask, **generate_kwargs
            )

        batch_size = time_series.shape[0]
        max_new_tokens = generate_kwargs.pop("max_new_tokens", self.max_new_tokens)

        # Process each sample independently (different turn counts)
        all_generated = []
        for b in range(batch_size):
            ts_b = time_series[b : b + 1]
            ids_b = input_ids[b : b + 1]
            mask_b = attention_mask[b : b + 1] if attention_mask is not None else None

            # Build per-sample oracle classifier if in oracle mode
            oracle = None
            if self.classifier_mode == "oracle" and sample_needles is not None:
                rec_start = recording_start[b] if isinstance(recording_start, list) else recording_start
                rec_end = recording_end[b] if isinstance(recording_end, list) else recording_end
                ctx_len = context_length[b] if isinstance(context_length, list) else context_length
                oracle = OracleClassifier(
                    needles=sample_needles[b],
                    difficulty_config=sample_difficulty[b] if sample_difficulty else "{}",
                    recording_time_start=rec_start,
                    recording_time_end=rec_end,
                    context_length_samples=ctx_len,
                )
            else:
                rec_start = recording_start[b] if isinstance(recording_start, list) else recording_start
                rec_end = recording_end[b] if isinstance(recording_end, list) else recording_end
                ctx_len = context_length[b] if isinstance(context_length, list) else context_length

            generated_ids = self._generate_single(
                ts_b, ids_b, mask_b,
                max_new_tokens=max_new_tokens,
                recording_start=rec_start,
                recording_end=rec_end,
                context_length=ctx_len,
                oracle=oracle,
                **generate_kwargs,
            )
            all_generated.append(generated_ids)

        # Pad to same length
        max_len = max(g.shape[1] for g in all_generated)
        pad_id = self.text_tokenizer.pad_token_id or 0
        padded = []
        for g in all_generated:
            if g.shape[1] < max_len:
                padding = torch.full(
                    (1, max_len - g.shape[1]), pad_id,
                    device=g.device, dtype=g.dtype,
                )
                g = torch.cat([g, padding], dim=1)
            padded.append(g)

        return torch.cat(padded, dim=0)

    def _generate_single(
        self,
        time_series: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        max_new_tokens: int = 500,
        recording_start: str = "",
        recording_end: str = "",
        context_length: int = 0,
        oracle: OracleClassifier | None = None,
        **generate_kwargs,
    ) -> torch.Tensor:
        """Generate for a single sample with agentic bout loop.

        ``[Classifier results]`` is a single token (added via ``add_tokens``).
        It is included in ``eos_token_id`` so HF generate stops natively when
        the model emits it — zero overhead, no custom StoppingCriteria.

        After generation stops we check the last token:
        - ``[Classifier results]`` → parse <bout> tags, call real classifier,
          inject results, resume generation.
        - ``</answer>`` or EOC → done.
        """
        original_disable = torch._dynamo.config.disable
        torch._dynamo.config.disable = True

        try:
            with torch.inference_mode():
                prompt_len = input_ids.shape[1]
                current_ids = input_ids
                current_mask = attention_mask
                model_tokens_generated = 0

                # Three EOS tokens: EOC, </answer>, [Classifier results]
                eos_ids = [
                    self.llm.eoc_token_id,
                    self._answer_close_id,
                    self._classifier_header_id,
                ]

                for _round in range(self.max_bout_queries + 1):
                    remaining = max_new_tokens - model_tokens_generated
                    if remaining <= 0:
                        break

                    # Condition cross-attention on the full time series
                    vision_x = time_series.unsqueeze(1)
                    self.llm._encode_vision_x(vision_x=vision_x)

                    gen_ids = self.llm.lang_encoder.generate(
                        current_ids,
                        attention_mask=current_mask,
                        eos_token_id=eos_ids,
                        max_new_tokens=remaining,
                    )

                    self.llm.lang_encoder.clear_conditioned_layers()

                    new_count = gen_ids.shape[1] - current_ids.shape[1]
                    model_tokens_generated += new_count

                    # Check what stopped generation
                    last_token = gen_ids[0, -1].item()
                    wants_classifier = last_token == self._classifier_header_id

                    _log.info(
                        "[AFLEC round=%d] new_tokens=%d, wants_classifier=%s",
                        _round, new_count, wants_classifier,
                    )

                    if not wants_classifier:
                        # Stopped at </answer>, EOC, or max_new_tokens — done
                        return gen_ids[:, prompt_len:]

                    # Strip the header token — we'll inject real results instead
                    gen_ids = gen_ids[:, :-1]
                    model_tokens_generated -= 1

                    # Decode new tokens to parse <bout> tags
                    new_tokens = gen_ids[:, current_ids.shape[1]:]
                    generated_text = self.text_tokenizer.decode(
                        new_tokens[0], skip_special_tokens=False
                    )

                    bouts = parse_bout_tags(generated_text)
                    _log.info("[AFLEC round=%d] bouts=%s", _round, bouts)

                    if not bouts or _round >= self.max_bout_queries:
                        return gen_ids[:, prompt_len:]

                    # Classify bouts
                    if oracle is not None:
                        results = self._classify_bouts_oracle(bouts, oracle)
                    else:
                        results = self._classify_bouts(
                            time_series, bouts,
                            recording_start, recording_end, context_length,
                        )

                    _log.info("[AFLEC round=%d] results=%s", _round, results)

                    if not results:
                        return gen_ids[:, prompt_len:]

                    # Inject real classifier results (header + result lines)
                    results_text = format_classifier_results(results)
                    results_tokens = self.text_tokenizer.encode(
                        "\n" + results_text + "\n",
                        add_special_tokens=False,
                        return_tensors="pt",
                    ).to(self.device)

                    current_ids = torch.cat([gen_ids, results_tokens], dim=1)
                    current_mask = torch.ones(
                        current_ids.shape, device=self.device, dtype=torch.long,
                    )

                # Exhausted rounds — return what we have
                return current_ids[:, prompt_len:]
        finally:
            torch._dynamo.config.disable = original_disable

    def _classify_bouts(
        self,
        time_series: torch.Tensor,
        bouts: list[tuple[str, str]],
        recording_start: str,
        recording_end: str,
        context_length: int,
    ) -> list[dict]:
        """Classify bout segments using the HAR classifier.

        Args:
            time_series: (1, channels, seq_len) full recording at SOURCE_HZ
            bouts: List of (start_timestamp, end_timestamp) string pairs
            recording_start: Recording start timestamp
            recording_end: Recording end timestamp
            context_length: Number of samples in the recording

        Returns:
            List of result dicts with keys: start, end, label, confidence
        """
        all_results = []

        for start_ts, end_ts in bouts:
            try:
                s_idx, e_idx = bout_timestamps_to_sample_indices(
                    start_ts, end_ts, recording_start, recording_end, context_length,
                )
            except Exception:
                continue

            # Extract bout segment
            bout_data = time_series[0, :, s_idx:e_idx]  # (channels, L)
            if bout_data.shape[1] == 0:
                continue

            # Downsample from SOURCE_HZ to CLASSIFIER_HZ
            bout_30hz = self._downsample(bout_data, SOURCE_HZ, CLASSIFIER_HZ)

            # Classify
            chunk_results = self.classifier.classify_bout(bout_30hz)
            results = format_chunk_results(start_ts, end_ts, chunk_results)
            all_results.extend(results)

        return all_results

    @staticmethod
    def _classify_bouts_oracle(
        bouts: list[tuple[str, str]],
        oracle: OracleClassifier,
    ) -> list[dict]:
        """Classify bouts using ground-truth labels from sample metadata.

        Args:
            bouts: List of (start_timestamp, end_timestamp) string pairs.
            oracle: OracleClassifier built from sample needles/difficulty_config.

        Returns:
            List of result dicts with keys: start, end, label, confidence.
            If a bout spans multiple activities, one entry per activity is returned.
        """
        results = []
        for start_ts, end_ts in bouts:
            labels = oracle.classify_bout(start_ts, end_ts)
            for label, confidence in labels:
                results.append({
                    "start": start_ts,
                    "end": end_ts,
                    "label": label,
                    "confidence": confidence,
                })
        return results

    @staticmethod
    def _downsample(
        data: torch.Tensor, source_hz: int, target_hz: int
    ) -> torch.Tensor:
        """Downsample time series by striding.

        Args:
            data: (channels, L) tensor at source_hz
            source_hz: Source sampling rate
            target_hz: Target sampling rate

        Returns:
            (channels, L') tensor at target_hz
        """
        if source_hz == target_hz:
            return data
        stride = source_hz // target_hz
        return data[:, ::stride]

    # ------------------------------------------------------------------
    # Parameter management
    # ------------------------------------------------------------------

    def state_dict(self, *args, **kwargs):
        """Exclude frozen classifier from state dict.

        The classifier is loaded from its own checkpoint and is never
        trained, so there is no reason to duplicate its weights in every
        AFLEC checkpoint.  This also prevents state-dict mismatches when
        switching between oracle and real-classifier modes.
        """
        full = super().state_dict(*args, **kwargs)
        return {k: v for k, v in full.items() if not k.startswith("classifier.")}

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        """Load state dict, ignoring missing classifier keys."""
        # Filter out classifier keys that may have been saved by older
        # checkpoints (before the state_dict exclusion above).
        filtered = {k: v for k, v in state_dict.items() if not k.startswith("classifier.")}
        return super().load_state_dict(filtered, strict=False, **kwargs)

    def get_trainable_parameters(self) -> dict[str, list[nn.Parameter]]:
        """Return trainable parameters (classifier is always frozen)."""
        return super().get_trainable_parameters()
