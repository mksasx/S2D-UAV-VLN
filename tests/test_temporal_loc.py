from __future__ import annotations

from collections import deque

import torch

from s2d_uav.models.loc import LocalOptimumCognition
from s2d_uav.models.temporal import DynamicTemporalAggregation, HistoryItem, PolicyState
from s2d_uav.models.topology import DynamicTopology, TopologyNode


def _state(hidden: int, values: list[float]) -> PolicyState:
    state = PolicyState(DynamicTopology(1.0, 3.0, 4), history_size=14)
    for index, value in enumerate(values):
        vector = torch.full((hidden,), value, requires_grad=True)
        state.append(HistoryItem(index, vector, f"frame {index}", [], torch.zeros(0, 5)))
    return state


def test_dta_uses_full_history_and_topk_is_detached_routing() -> None:
    torch.manual_seed(0)
    hidden = 8
    dta = DynamicTemporalAggregation(hidden, keyframes=2)
    state = _state(hidden, [0.1, 0.5, 1.0])
    current = torch.randn(1, hidden, requires_grad=True)
    instruction = torch.randn(1, hidden, requires_grad=True)
    filtered, context, weights, selected = dta(current, instruction, [state])
    assert weights[0].shape == (3,)
    assert len(selected[0]) == 2
    assert torch.allclose(weights[0].sum(), torch.tensor(1.0))
    (filtered.sum() + context.sum()).backward()
    assert current.grad is not None
    assert all(item.state.grad is not None for item in state.history)


def test_loc_activates_only_after_stagnation_and_selects_score_maximum() -> None:
    hidden = 4
    topology = DynamicTopology(1.0, 3.0, 4)
    topology.nodes = [
        TopologyNode("visited", torch.tensor([0.0, 0.0, 0.0]), torch.zeros(hidden), True),
        TopologyNode("near", torch.tensor([1.0, 0.0, 0.0]), torch.zeros(hidden), False),
        TopologyNode("far", torch.tensor([2.0, 0.0, 0.0]), torch.zeros(hidden), False),
    ]
    topology.edges = {0: {1: 1.0, 2: 2.0}, 1: {0: 1.0}, 2: {0: 2.0}}
    topology.current_index = 0
    topology.current_frontiers = [1, 2]
    topology.step = 5
    topology.explored_history = deque([{"visited"}] * 5)
    state = PolicyState(topology, 14)
    instruction = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    features = [torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.8, 0.2, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])]
    module = LocalOptimumCognition(hidden, 1e-6)
    cue, active, identifiers = module(instruction, [state], features)
    assert active.tolist() == [True]
    assert identifiers == [
        "near"
    ]  # equal-weight distance penalty outweighs the small semantic gain
    assert cue.shape == (1, hidden)
