# SPDX-License-Identifier: CC-BY-NC-4.0
"""
Group Relative Policy Optimization (GRPO) for AFLEC.

For each prompt, generates ``group_size`` completions using the agentic loop
(with real classifier calls), scores them with a reward function, and updates
the policy using clipped policy-gradient loss with a KL penalty against a
frozen reference model.

Reference:
    Shao et al. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning
    in Open Language Models" (2024) — Section 3.2
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.ts_llm.aflec.bout_utils import (
    extract_answer_tag,
    parse_bout_tags,
)
from src.datasets.ts_haystack.utils.answer_evaluation import (
    evaluate_answer as evaluate_answer_fn,
)


# ---------------------------------------------------------------------------
# Reward function
# ---------------------------------------------------------------------------


def aflec_reward(
    prediction: str,
    sample: dict,
    weights: dict[str, float] | None = None,
) -> float:
    """Compute reward for a single AFLEC completion.

    Args:
        prediction: Full generated text (multi-turn with classifier results)
        sample: Dataset sample dict with ground truth
        weights: Reward component weights

    Returns:
        Scalar reward value
    """
    if weights is None:
        weights = {
            "answer_correct": 1.0,
            "format_valid": 0.2,
            "classifier_used": 0.1,
            "efficiency_penalty": 0.05,
        }

    reward = 0.0

    # Correctness: does <answer> match ground truth?
    extracted = extract_answer_tag(prediction)
    if extracted is not None:
        ground_truth = sample.get("direct_answer") or sample.get("answer", "")
        answer_type = sample.get("answer_type", "category")
        eval_result = evaluate_answer_fn(ground_truth, extracted, answer_type, iou_threshold=0.25)
        if eval_result.get("correct", False):
            reward += weights.get("answer_correct", 1.0)

    # Format: valid <think>/<answer> structure?
    has_think = "<think>" in prediction and "</think>" in prediction
    has_answer = "<answer>" in prediction and "</answer>" in prediction
    if has_think and has_answer:
        reward += weights.get("format_valid", 0.2)

    # Classifier used: at least one <bout> query?
    bouts = parse_bout_tags(prediction)
    if bouts:
        reward += weights.get("classifier_used", 0.1)

    # Efficiency: penalize excessive bout queries
    n_bouts = len(bouts)
    if n_bouts > 2:
        reward -= weights.get("efficiency_penalty", 0.05) * (n_bouts - 2)

    return reward


# ---------------------------------------------------------------------------
# GRPO Trainer
# ---------------------------------------------------------------------------


class GRPOTrainer:
    """Group Relative Policy Optimization trainer for AFLEC.

    For each prompt:
    1. Generates ``group_size`` completions from the policy model
    2. Scores each with the reward function
    3. Computes within-group advantages (normalized rewards)
    4. Updates the policy with clipped policy-gradient loss + KL penalty

    Args:
        policy_model: The AFLEC model being trained
        ref_model: Frozen copy of the policy (for KL penalty)
        reward_fn: Function(prediction, sample) -> float
        group_size: Number of completions per prompt
        kl_coeff: Weight of the KL divergence penalty
        clip_range: PPO-style clipping range for policy ratio
        temperature: Sampling temperature for group generation
        max_new_tokens: Max tokens per completion
    """

    def __init__(
        self,
        policy_model: nn.Module,
        ref_model: nn.Module,
        reward_fn: Callable = aflec_reward,
        group_size: int = 4,
        kl_coeff: float = 0.1,
        clip_range: float = 0.2,
        temperature: float = 0.7,
        max_new_tokens: int = 1000,
        reward_weights: dict[str, float] | None = None,
    ):
        self.policy = policy_model
        self.ref = ref_model
        self.reward_fn = reward_fn
        self.group_size = group_size
        self.kl_coeff = kl_coeff
        self.clip_range = clip_range
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.reward_weights = reward_weights

    @torch.no_grad()
    def generate_group(
        self, batch: dict[str, torch.Tensor], samples: list[dict],
    ) -> tuple[list[list[str]], list[list[torch.Tensor]]]:
        """Generate group_size completions per prompt.

        Args:
            batch: Prepared batch dict (time_series, input_ids, attention_mask)
            samples: Original dataset samples for metadata

        Returns:
            (texts, token_ids): texts[b][g] is the decoded string,
            token_ids[b][g] is the generated token IDs tensor
        """
        self.policy.eval()
        batch_size = batch["time_series"].shape[0]

        all_texts = [[] for _ in range(batch_size)]
        all_ids = [[] for _ in range(batch_size)]

        for _g in range(self.group_size):
            gen_ids = self.policy.generate(
                batch["time_series"],
                batch["input_ids"],
                batch["attention_mask"],
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=True,
            )

            for b in range(batch_size):
                text = self.policy.text_tokenizer.decode(
                    gen_ids[b], skip_special_tokens=False,
                )
                all_texts[b].append(text)
                all_ids[b].append(gen_ids[b])

        return all_texts, all_ids

    def compute_advantages(self, rewards: torch.Tensor) -> torch.Tensor:
        """Compute within-group normalized advantages.

        Args:
            rewards: (B, group_size) reward values

        Returns:
            (B, group_size) advantages (zero-mean, unit-variance within group)
        """
        mean = rewards.mean(dim=1, keepdim=True)
        std = rewards.std(dim=1, keepdim=True).clamp(min=1e-8)
        return (rewards - mean) / std

    def _compute_logprobs(
        self,
        model: nn.Module,
        time_series: torch.Tensor,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        gen_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-token log probabilities for generated tokens.

        Args:
            model: Policy or reference model
            time_series: (1, channels, seq_len)
            prompt_ids: (1, prompt_len) prompt token IDs
            prompt_mask: (1, prompt_len) attention mask
            gen_ids: (gen_len,) generated token IDs

        Returns:
            (gen_len,) log probabilities
        """
        # Build full input: prompt + generated
        full_ids = torch.cat([prompt_ids[0], gen_ids]).unsqueeze(0)
        full_mask = torch.ones_like(full_ids)

        # Forward pass
        vision_x = time_series.unsqueeze(1)
        output = model.model(
            vision_x=vision_x,
            lang_x=full_ids,
            attention_mask=full_mask,
        )

        # output is (loss, logits) or just logits depending on labels
        logits = output[1] if isinstance(output, tuple) and len(output) > 1 else output
        if isinstance(logits, tuple):
            logits = logits[0]

        # Extract logits for the generated portion
        prompt_len = prompt_ids.shape[1]
        gen_logits = logits[0, prompt_len - 1 : -1]  # (gen_len, vocab)

        log_probs = F.log_softmax(gen_logits, dim=-1)
        token_logprobs = log_probs.gather(1, gen_ids.unsqueeze(1)).squeeze(1)

        return token_logprobs

    def train_step(
        self,
        batch: dict[str, torch.Tensor],
        samples: list[dict],
        optimizer: torch.optim.Optimizer,
    ) -> dict[str, float]:
        """Single GRPO training step.

        Args:
            batch: Prepared batch (time_series, input_ids, attention_mask)
            samples: Original dataset samples
            optimizer: The optimizer

        Returns:
            Dict with loss, mean_reward, kl metrics
        """
        batch_size = batch["time_series"].shape[0]

        # 1. Generate group completions
        all_texts, all_ids = self.generate_group(batch, samples)

        # 2. Compute rewards
        rewards = torch.zeros(batch_size, self.group_size, device=batch["time_series"].device)
        for b in range(batch_size):
            for g in range(self.group_size):
                rewards[b, g] = self.reward_fn(
                    all_texts[b][g], samples[b], self.reward_weights,
                )

        # 3. Compute advantages
        advantages = self.compute_advantages(rewards)

        # 4. Compute policy gradient loss
        self.policy.train()
        total_loss = torch.tensor(0.0, device=batch["time_series"].device, requires_grad=True)
        total_kl = 0.0
        n_valid = 0

        for b in range(batch_size):
            ts_b = batch["time_series"][b : b + 1]
            ids_b = batch["input_ids"][b : b + 1]
            mask_b = batch["attention_mask"][b : b + 1]

            for g in range(self.group_size):
                gen_ids = all_ids[b][g]
                if gen_ids.numel() == 0:
                    continue

                # Policy log-probs (with gradients)
                policy_logprobs = self._compute_logprobs(
                    self.policy, ts_b, ids_b, mask_b, gen_ids,
                )

                # Reference log-probs (no gradients)
                with torch.no_grad():
                    ref_logprobs = self._compute_logprobs(
                        self.ref, ts_b, ids_b, mask_b, gen_ids,
                    )

                # Per-token advantage (broadcast scalar)
                adv = advantages[b, g]

                # Policy gradient with clipping
                ratio = torch.exp(policy_logprobs - ref_logprobs.detach())
                clipped_ratio = ratio.clamp(1 - self.clip_range, 1 + self.clip_range)
                pg_loss = -torch.min(ratio * adv, clipped_ratio * adv).mean()

                # KL penalty
                kl = (ref_logprobs.detach() - policy_logprobs).mean()
                total_kl += kl.item()

                total_loss = total_loss + pg_loss + self.kl_coeff * kl
                n_valid += 1

        if n_valid > 0:
            total_loss = total_loss / n_valid

        # Backward + step
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        return {
            "loss": total_loss.item(),
            "mean_reward": rewards.mean().item(),
            "max_reward": rewards.max().item(),
            "kl": total_kl / max(n_valid, 1),
            "advantage_std": advantages.std().item(),
        }
