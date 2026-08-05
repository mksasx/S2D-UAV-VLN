from __future__ import annotations

import torch

from s2d_uav.config import load_config
from s2d_uav.losses import group_normalized_advantages, grpo_loss
from s2d_uav.rewards import CompositeReward
from s2d_uav.types import RewardSignals


def test_composite_reward_matches_bounded_revised_definition() -> None:
    config = load_config("configs/smoke.yaml").reward
    reward = CompositeReward(config)
    embedding = torch.tensor([1.0, 0.0])
    signals = RewardSignals(
        previous_distance=10.0,
        next_distance=8.0,
        initial_distance=10.0,
        action=0,
        stop_action=6,
        next_image_embedding=embedding,
        instruction_embedding=embedding,
        next_pose=torch.tensor([3.0, 0.0, 0.0, 0.0]),
        previous_poses=[],
        previous_image_embeddings=[],
    )
    result = reward(signals)
    assert abs(result.progress - 0.2) < 1e-6
    assert abs(result.semantic - config.semantic_weight) < 1e-6
    assert result.goal == 0
    assert -config.deviation_weight <= result.deviation <= 0
    assert result.total == result.progress + result.goal + result.semantic + result.path


def test_grpo_zero_change_has_zero_mean_surrogate_and_kl() -> None:
    torch.manual_seed(1)
    logits = torch.randn(3, 2, 4, requires_grad=True)
    actions = torch.tensor([[0, 1], [1, 2], [2, 3]])
    mask = torch.ones(3, 2, dtype=torch.bool)
    old = logits.detach().log_softmax(-1).gather(-1, actions[..., None]).squeeze(-1)
    advantages = group_normalized_advantages(torch.tensor([1.0, 2.0, 3.0]))
    result = grpo_loss(logits, logits.detach(), actions, mask, old, advantages, 0.2, 0.02)
    assert abs(float(result.surrogate)) < 1e-6
    assert abs(float(result.kl)) < 1e-6
    result.loss.backward()
    assert logits.grad is not None
