from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


def behavior_cloning_loss(
    logits: torch.Tensor, actions: torch.Tensor, valid_steps: torch.Tensor
) -> torch.Tensor:
    if logits.shape[:2] != actions.shape or actions.shape != valid_steps.shape:
        raise ValueError("BC logits/actions/mask shapes are inconsistent")
    losses = F.cross_entropy(logits.flatten(0, 1), actions.flatten(), reduction="none")
    weights = valid_steps.flatten().to(losses.dtype)
    return (losses * weights).sum() / weights.sum().clamp_min(1)


def group_normalized_advantages(returns: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    if returns.ndim != 1 or returns.numel() < 2:
        raise ValueError("GRPO returns must be a vector with at least two trajectories")
    return (returns - returns.mean()) / (returns.std(unbiased=False) + epsilon)


@dataclass(slots=True)
class GRPOLossOutput:
    loss: torch.Tensor
    surrogate: torch.Tensor
    kl: torch.Tensor
    clip_fraction: torch.Tensor


def grpo_loss(
    current_logits: torch.Tensor,
    reference_logits: torch.Tensor,
    actions: torch.Tensor,
    valid_steps: torch.Tensor,
    old_action_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_ratio: float,
    kl_beta: float,
) -> GRPOLossOutput:
    """Negative Eq. (27), normalized by each trajectory length before group averaging."""

    if current_logits.shape != reference_logits.shape:
        raise ValueError("Current and reference logits must have identical shape")
    group, steps, _ = current_logits.shape
    expected = (group, steps)
    if (
        actions.shape != expected
        or valid_steps.shape != expected
        or old_action_log_probs.shape != expected
    ):
        raise ValueError("GRPO action/log-prob/mask shapes are inconsistent")
    if advantages.shape != (group,):
        raise ValueError("There must be one advantage per trajectory")
    current_log_distribution = current_logits.log_softmax(-1)
    current_distribution = current_log_distribution.exp()
    reference_log_distribution = reference_logits.log_softmax(-1)
    current_action_log_probs = current_log_distribution.gather(-1, actions.unsqueeze(-1)).squeeze(
        -1
    )
    ratio = torch.exp(current_action_log_probs - old_action_log_probs)
    expanded_advantage = advantages[:, None]
    unclipped = ratio * expanded_advantage
    clipped_ratio = ratio.clamp(1 - clip_ratio, 1 + clip_ratio)
    clipped = clipped_ratio * expanded_advantage
    surrogate = torch.minimum(unclipped, clipped)
    kl = torch.sum(
        current_distribution * (current_log_distribution - reference_log_distribution), dim=-1
    )
    mask = valid_steps.to(current_logits.dtype)
    lengths = mask.sum(-1).clamp_min(1)
    objective_by_trajectory = ((surrogate - kl_beta * kl) * mask).sum(-1) / lengths
    objective = objective_by_trajectory.mean()
    surrogate_mean = ((surrogate * mask).sum(-1) / lengths).mean()
    kl_mean = ((kl * mask).sum(-1) / lengths).mean()
    clipped_values = (ratio != clipped_ratio).to(mask.dtype)
    clip_fraction = (clipped_values * mask).sum() / mask.sum().clamp_min(1)
    return GRPOLossOutput(
        loss=-objective,
        surrogate=surrogate_mean.detach(),
        kl=kl_mean.detach(),
        clip_fraction=clip_fraction.detach(),
    )
