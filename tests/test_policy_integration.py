from __future__ import annotations

import torch

from s2d_uav.config import load_config
from s2d_uav.envs.base import observation_to_batch
from s2d_uav.envs.toy import ToyUAVEnv
from s2d_uav.models.policy import SemanticDecisionPolicy
from s2d_uav.perception import GroundingResult, SparseGroundingProvider


class CountingGrounder(SparseGroundingProvider):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(
        self,
        rgb: torch.Tensor,
        instruction: str,
        cached_boxes: torch.Tensor,
        cached_labels: list[str],
    ) -> GroundingResult:
        del rgb, instruction
        self.calls += 1
        return GroundingResult(cached_boxes, cached_labels)


def test_policy_unroll_has_history_and_backward_path() -> None:
    torch.manual_seed(2)
    config = load_config("configs/smoke.yaml")
    grounder = CountingGrounder()
    policy = SemanticDecisionPolicy(config, sparse_grounding_provider=grounder)
    env = ToyUAVEnv(config)
    observation = env.reset(seed=2)
    states = policy.new_states(1)
    outputs = []
    for _ in range(3):
        batch = observation_to_batch(observation, config.data.proposal_dim, torch.device("cpu"))
        output = policy.forward_step(batch, states)
        outputs.append(output)
        observation = env.step(env.expert_action()).observation
    assert outputs[0].selected_history == [[]]
    assert len(outputs[1].selected_history[0]) == 1
    assert len(outputs[2].selected_history[0]) == 2
    assert grounder.calls == 3  # zero frames, then Top-1, then Top-2
    assert "[ACTION CONTRACT]" in outputs[0].navigation_prompts[0]
    assert outputs[0].structured_prompts == [""]
    assert "[FRAME rank=1" in outputs[1].structured_prompts[0]
    assert "box_xyxy=" in outputs[1].structured_prompts[0]
    assert outputs[0].loc_contexts[0].startswith("[LOC]")
    loss = sum(output.logits.square().mean() for output in outputs)
    loss.backward()
    assert policy.semantic_spatial.object_projection.weight.grad is not None
    assert policy.dta.query.weight.grad is not None
