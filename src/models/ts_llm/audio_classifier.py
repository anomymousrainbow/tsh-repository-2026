# SPDX-License-Identifier: CC-BY-NC-4.0
"""
Audio chunk classifier — AST (Audio Spectrogram Transformer) body + 12-way head.

Vocabulary unifies every audio_haystack class we need to predict at the chunk
level so the LLM pre-pass uses one classifier for both event-style tasks
(``existence``, ``localization``, ...) and anomaly-style tasks
(``anomaly_detection``, ``anomaly_localization``):

    9 UrbanSound8K foreground classes (the ones audio_haystack uses)
    + 2 anomaly classes ("crying_baby", "glass_breaking")
    + 1 "background" class for chunks dominated by the residential background loop

Default backbone: ``Adam-ousse/ast-urbansound8k-finetuned-fold10``. AST's body
was originally fine-tuned from ``MIT/ast-finetuned-audioset-10-10-0.4593`` on
AudioSet (527 classes including baby cry / glass breaking), so the body
already knows the anomaly sounds — only the head needs retraining.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ASTForAudioClassification, AutoFeatureExtractor


SOURCE_HZ = 16_000
AST_DEFAULT_MODEL_ID = "Adam-ousse/ast-urbansound8k-finetuned-fold10"

AUDIO_CLASS_NAMES: List[str] = [
    "air_conditioner",
    "car_horn",
    "children_playing",
    "dog_bark",
    "drilling",
    "engine_idling",
    "jackhammer",
    "siren",
    "street_music",
    "crying_baby",
    "glass_breaking",
    "background",
]

ANOMALY_CLASS_NAMES = {"crying_baby", "glass_breaking"}
BACKGROUND_CLASS = "background"


def default_class_names() -> List[str]:
    return list(AUDIO_CLASS_NAMES)


class AudioASTClassifier(nn.Module):
    """AST body + linear head for chunk-level audio classification.

    Input:  raw 16 kHz mono waveform chunks (any length up to ~10 s; the AST
            feature extractor pads/truncates to 1024 mel frames).
    Output: (B, num_classes) logits.

    The AST body is loaded from a HuggingFace checkpoint and (by default)
    frozen. Only the swapped-in classification head is trained.
    """

    def __init__(
        self,
        num_classes: int = len(AUDIO_CLASS_NAMES),
        class_names: Sequence[str] = AUDIO_CLASS_NAMES,
        ast_model_id: str = AST_DEFAULT_MODEL_ID,
        freeze_body: bool = True,
        device: str = "cpu",
    ):
        super().__init__()
        assert len(class_names) == num_classes
        self.num_classes = int(num_classes)
        self.class_names = list(class_names)
        self.ast_model_id = ast_model_id
        self.freeze_body = bool(freeze_body)

        # Load the AST classification model. We replace `classifier.dense` so
        # the LayerNorm still gets the body's pretrained scale.
        self.ast = ASTForAudioClassification.from_pretrained(ast_model_id)
        hidden = self.ast.config.hidden_size
        self.ast.classifier.dense = nn.Linear(hidden, self.num_classes)
        # Sync config so HF utilities (id2label etc.) stay coherent.
        self.ast.config.num_labels = self.num_classes
        self.ast.config.id2label = {i: n for i, n in enumerate(self.class_names)}
        self.ast.config.label2id = {n: i for i, n in enumerate(self.class_names)}

        if self.freeze_body:
            for p in self.ast.parameters():
                p.requires_grad = False
            for p in self.ast.classifier.parameters():
                p.requires_grad = True

        self.feature_extractor = AutoFeatureExtractor.from_pretrained(ast_model_id)
        self.to(device)

    @property
    def head_parameters(self):
        return self.ast.classifier.parameters()

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        """Run the AST forward on pre-extracted mel features.

        ``input_values`` is the tensor returned by the AST feature extractor
        (shape ``(B, 1024, 128)`` after padding/truncation). The body runs
        under ``no_grad`` when frozen so we don't waste activations.
        """
        if self.freeze_body:
            with torch.no_grad():
                pooled = self.body_forward(input_values)
            return self.head_forward(pooled)
        return self.ast(input_values=input_values).logits

    def body_forward(self, input_values: torch.Tensor) -> torch.Tensor:
        """Run only the AST body — returns the (B, hidden) pooler output.

        Used by the feature-cache precompute step so the frozen 86 M-param
        body is only run once per chunk (not once per epoch).
        """
        return self.ast.audio_spectrogram_transformer(
            input_values=input_values
        ).pooler_output

    def head_forward(self, pooled: torch.Tensor) -> torch.Tensor:
        """Run only the AST classifier head on cached pooler features."""
        return self.ast.classifier(pooled)

    @property
    def hidden_size(self) -> int:
        return int(self.ast.config.hidden_size)

    @torch.no_grad()
    def prepare_batch(
        self,
        waveforms: Sequence[np.ndarray] | torch.Tensor,
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        """Run the AST feature extractor on a list/batch of 1D waveforms.

        Accepts a list of float32 ndarrays or a (B, L) tensor. Returns the
        ``input_values`` tensor on ``device`` (defaults to model device).
        """
        if isinstance(waveforms, torch.Tensor):
            waveforms = [w.detach().cpu().numpy() for w in waveforms]
        else:
            waveforms = [np.asarray(w, dtype=np.float32) for w in waveforms]
        enc = self.feature_extractor(
            waveforms, sampling_rate=SOURCE_HZ, return_tensors="pt", padding=True,
        )
        target_device = device if device is not None else next(self.parameters()).device
        return enc["input_values"].to(target_device)

    @torch.no_grad()
    def classify_chunks(
        self,
        waveforms: Sequence[np.ndarray],
        batch_size: int = 32,
    ) -> Tuple[List[str], List[float], np.ndarray]:
        """End-to-end batched inference: waveform chunks → (labels, confs, probs)."""
        self.eval()
        all_probs: List[np.ndarray] = []
        for i in range(0, len(waveforms), batch_size):
            chunk = waveforms[i:i + batch_size]
            input_values = self.prepare_batch(chunk)
            logits = self.forward(input_values)
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
        if not all_probs:
            return [], [], np.zeros((0, self.num_classes), dtype=np.float32)
        probs_arr = np.concatenate(all_probs, axis=0)
        idx = probs_arr.argmax(axis=-1)
        labels = [self.class_names[int(k)] for k in idx]
        confs = [float(probs_arr[r, idx[r]]) for r in range(len(idx))]
        return labels, confs, probs_arr

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "num_classes": self.num_classes,
            "class_names": self.class_names,
            "ast_model_id": self.ast_model_id,
            "freeze_body": self.freeze_body,
            "head_state_dict": self.ast.classifier.state_dict(),
        }
        if not self.freeze_body:
            state["body_state_dict"] = {
                k: v for k, v in self.ast.state_dict().items()
                if not k.startswith("classifier.")
            }
        torch.save(state, path)
        print(f"AudioASTClassifier saved to {path}")

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str = "cpu",
        freeze_body: bool = True,
    ) -> "AudioASTClassifier":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = cls(
            num_classes=ckpt["num_classes"],
            class_names=ckpt["class_names"],
            ast_model_id=ckpt.get("ast_model_id", AST_DEFAULT_MODEL_ID),
            freeze_body=freeze_body,
            device=device,
        )
        model.ast.classifier.load_state_dict(ckpt["head_state_dict"])
        if "body_state_dict" in ckpt:
            body_state = {
                f"audio_spectrogram_transformer.{k}" if not k.startswith("audio_spectrogram_transformer.") else k: v
                for k, v in ckpt["body_state_dict"].items()
            }
            missing, unexpected = model.ast.load_state_dict(body_state, strict=False)
            # Only the head keys should be missing here.
            unexpected_non_head = [k for k in unexpected if not k.startswith("classifier.")]
            if unexpected_non_head:
                print(f"  warning: unexpected keys when loading body: {unexpected_non_head[:5]}")
        model.to(device)
        model.eval()
        return model
