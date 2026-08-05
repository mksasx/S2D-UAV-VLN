from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from s2d_uav.config import load_config
from s2d_uav.envs.base import EnvObservation, EnvStep, NavigationEnv
from s2d_uav.evaluation import evaluate_policy
from s2d_uav.metrics import episode_metrics
from s2d_uav.protocols import AERIALVLN_ACTIONS, OPENFLY_ACTIONS, get_protocol


def test_official_configs_pin_action_order_horizon_and_threshold() -> None:
    aerial = load_config("configs/aerialvln.yaml")
    openfly = load_config("configs/openfly.yaml")
    assert tuple(aerial.data.actions) == AERIALVLN_ACTIONS
    assert aerial.evaluation.max_steps == 500
    assert tuple(openfly.data.actions) == OPENFLY_ACTIONS
    assert openfly.evaluation.max_steps == 100
    with pytest.raises(ValueError, match="official action order"):
        load_config("configs/aerialvln.yaml", ["data.actions=[STOP,MOVE_FORWARD]"])


def test_protocols_follow_paper_stop_and_inclusive_boundary_semantics() -> None:
    for protocol_name in ("aerialvln", "openfly"):
        no_stop = episode_metrics(
            protocol_name,
            [30.0, 20.0],
            False,
            20.0,
            get_protocol(protocol_name),
            True,
        )
        stopped = episode_metrics(
            protocol_name,
            [30.0, 20.0],
            True,
            20.0,
            get_protocol(protocol_name),
            True,
        )
        assert no_stop.success == 0 and no_stop.oracle_success == 1
        assert stopped.success == 1 and stopped.oracle_success == 1


class CountingEnv(NavigationEnv):
    def __init__(self, actions: list[str]) -> None:
        self.actions = actions
        self.steps = 0
        self.closed = False

    @property
    def action_names(self) -> list[str]:
        return self.actions

    def observation(self) -> EnvObservation:
        return EnvObservation(
            rgb=torch.zeros(3, 8, 8),
            depth=torch.ones(1, 8, 8),
            pose=torch.zeros(4),
            instruction="continue",
            episode_id="count",
            distance_to_goal=10.0,
            intrinsics=torch.eye(3),
        )

    def reset(self, seed: int | None = None, episode_id: str | None = None) -> EnvObservation:
        del seed, episode_id
        return self.observation()

    def step(self, action: int) -> EnvStep:
        del action
        self.steps += 1
        return EnvStep(self.observation(), terminated=False)

    def close(self) -> None:
        self.closed = True


class GreedyFakePolicy:
    def eval(self):
        return self

    def new_states(self, batch_size: int):
        return [object() for _ in range(batch_size)]

    def forward_step(self, batch, state):
        del state
        logits = torch.zeros(batch.rgb.shape[0], len(batch.action_mask[0]) if batch.action_mask is not None else 7)
        return SimpleNamespace(
            logits=logits,
            loc_active=torch.zeros(batch.rgb.shape[0], dtype=torch.bool),
            loc_frontier_ids=[None] * batch.rgb.shape[0],
        )


def test_evaluation_horizon_is_independent_from_training_rollout() -> None:
    config = load_config(
        "configs/smoke.yaml",
        ["training.max_rollout_steps=1", "evaluation.max_steps=3"],
    )
    created: list[CountingEnv] = []

    def factory(config, seed, episode_id):
        del seed, episode_id
        env = CountingEnv(config.data.actions)
        created.append(env)
        return env

    evaluate_policy(config, GreedyFakePolicy(), factory, torch.device("cpu"), 1)
    assert created[0].steps == 3
    assert created[0].closed
