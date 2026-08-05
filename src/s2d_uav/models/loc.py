from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .temporal import PolicyState


class LocalOptimumCognition(nn.Module):
    def __init__(self, hidden_dim: int, epsilon: float) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)
        )
        self.epsilon = epsilon

    def forward(
        self,
        instruction: torch.Tensor,
        states: list[PolicyState],
        graph_features: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, list[str | None]]:
        cues, active, selected_ids = [], [], []
        for row, (state, features) in enumerate(zip(states, graph_features, strict=True)):
            topology = state.topology
            if not topology.stagnated() or not topology.current_frontiers:
                cues.append(instruction[row].new_zeros(instruction.shape[-1]))
                active.append(False)
                selected_ids.append(None)
                continue
            frontier_indices = topology.current_frontiers
            frontier_features = features[frontier_indices]
            semantic = (
                1 + F.cosine_similarity(frontier_features, instruction[row][None], dim=-1)
            ) / 2
            distance_map = topology.shortest_distances()
            distances = instruction.new_tensor(
                [distance_map.get(index, float("inf")) for index in frontier_indices]
            )
            finite = torch.isfinite(distances)
            if not finite.any():
                cues.append(instruction[row].new_zeros(instruction.shape[-1]))
                active.append(False)
                selected_ids.append(None)
                continue
            # Unreachable candidates receive normalized distance 1 and cannot win a tie.
            finite_values = distances[finite]
            minimum, maximum = finite_values.min(), finite_values.max()
            normalized = (distances - minimum) / (maximum - minimum + self.epsilon)
            normalized = torch.where(finite, normalized, torch.ones_like(normalized))
            winner = int((semantic - normalized).argmax())
            node_index = frontier_indices[winner]
            cues.append(self.encoder(features[node_index]))
            active.append(True)
            selected_ids.append(topology.nodes[node_index].identifier)
        return (
            torch.stack(cues),
            torch.tensor(active, dtype=torch.bool, device=instruction.device),
            selected_ids,
        )
