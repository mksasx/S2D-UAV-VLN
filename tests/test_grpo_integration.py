from __future__ import annotations

import math

import torch

from s2d_uav.config import load_config
from s2d_uav.envs.toy import make_env
from s2d_uav.models.policy import SemanticDecisionPolicy
from s2d_uav.rewards import SharedSpaceRewardEncoder
from s2d_uav.rollout import RolloutCollector
from s2d_uav.trainers import GRPOTrainer


def test_online_rollout_and_grpo_update_close_the_gradient_loop() -> None:
    torch.manual_seed(5)
    config = load_config(
        "configs/smoke.yaml",
        [
            "training.grpo_group_size=2",
            "training.max_rollout_steps=2",
            "runtime.device=cpu",
        ],
    )
    device = torch.device("cpu")
    policy = SemanticDecisionPolicy(config)
    reward_encoder = SharedSpaceRewardEncoder(config.model.hidden_dim)
    collector = RolloutCollector(config, policy, reward_encoder, make_env, device)
    trajectories = collector.collect_group(seed=11)
    assert len(trajectories) == 2
    assert {trajectory.episode_id for trajectory in trajectories} == {"toy-11"}
    trainer = GRPOTrainer(config, policy, collector, device)
    before = policy.action_decoder.action_head.weight.detach().clone()
    metrics = trainer._update(trajectories)
    after = policy.action_decoder.action_head.weight.detach()
    assert all(math.isfinite(value) for value in metrics.values())
    assert not torch.equal(before, after)
