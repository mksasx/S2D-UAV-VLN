from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(slots=True)
class TopologyNode:
    identifier: str
    position: torch.Tensor
    semantic: torch.Tensor
    explored: bool


@dataclass(slots=True)
class DynamicTopology:
    merge_radius: float
    edge_radius: float
    loc_window: int
    nodes: list[TopologyNode] = field(default_factory=list)
    edges: dict[int, dict[int, float]] = field(default_factory=dict)
    current_index: int | None = None
    current_frontiers: list[int] = field(default_factory=list)
    explored_history: deque[set[str]] = field(default_factory=deque)
    step: int = 0

    def _nearest(self, position: torch.Tensor, candidates: list[int]) -> tuple[int | None, float]:
        if not candidates:
            return None, float("inf")
        distances = [
            torch.linalg.vector_norm(self.nodes[index].position - position).item()
            for index in candidates
        ]
        offset = min(range(len(distances)), key=distances.__getitem__)
        return candidates[offset], distances[offset]

    def _add_edge(self, left: int, right: int) -> None:
        if left == right:
            return
        distance = torch.linalg.vector_norm(
            self.nodes[left].position - self.nodes[right].position
        ).item()
        self.edges.setdefault(left, {})[right] = distance
        self.edges.setdefault(right, {})[left] = distance

    def update(
        self,
        pose: torch.Tensor,
        current_semantic: torch.Tensor,
        frontier_positions: torch.Tensor,
        frontier_semantics: torch.Tensor,
        frontier_ids: list[str],
    ) -> None:
        position = pose[:3]
        current, distance = self._nearest(position, list(range(len(self.nodes))))
        previous = self.current_index
        if current is None or distance > self.merge_radius:
            current = len(self.nodes)
            self.nodes.append(
                TopologyNode(
                    f"visited:{self.step}", position.clone(), current_semantic, explored=True
                )
            )
            self.edges[current] = {}
        else:
            node = self.nodes[current]
            node.position = (node.position + position) / 2
            node.semantic = (node.semantic + current_semantic) / 2
            node.explored = True
        self.current_index = current
        if previous is not None:
            self._add_edge(previous, current)

        by_id = {node.identifier: index for index, node in enumerate(self.nodes)}
        self.current_frontiers = []
        for offset, identifier in enumerate(frontier_ids):
            if identifier in by_id:
                index = by_id[identifier]
                node = self.nodes[index]
                node.position = frontier_positions[offset]
                node.semantic = frontier_semantics[offset]
            else:
                index = len(self.nodes)
                self.nodes.append(
                    TopologyNode(
                        identifier,
                        frontier_positions[offset],
                        frontier_semantics[offset],
                        explored=False,
                    )
                )
                self.edges[index] = {}
                by_id[identifier] = index
            if not self.nodes[index].explored:
                self.current_frontiers.append(index)
                self._add_edge(current, index)

        # Preserve local metric connectivity without requiring privileged global coordinates.
        for index in range(len(self.nodes)):
            if index != current:
                distance = torch.linalg.vector_norm(self.nodes[index].position - position).item()
                if distance <= self.edge_radius:
                    self._add_edge(current, index)
        explored_ids = {node.identifier for node in self.nodes if node.explored}
        self.explored_history.append(explored_ids)
        while len(self.explored_history) > self.loc_window + 1:
            self.explored_history.popleft()
        self.step += 1

    def stagnated(self) -> bool:
        if self.step < self.loc_window or len(self.explored_history) < self.loc_window + 1:
            return False
        return not (self.explored_history[-1] - self.explored_history[0])

    def shortest_distances(self) -> dict[int, float]:
        if self.current_index is None:
            return {}
        result = {self.current_index: 0.0}
        queue = [(0.0, self.current_index)]
        while queue:
            distance, node = heapq.heappop(queue)
            if distance > result[node]:
                continue
            for neighbor, weight in self.edges.get(node, {}).items():
                candidate = distance + weight
                if candidate < result.get(neighbor, float("inf")):
                    result[neighbor] = candidate
                    heapq.heappush(queue, (candidate, neighbor))
        return result


class GraphConvolution(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.self_projection = nn.Linear(hidden_dim, hidden_dim)
        self.neighbor_projection = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        degree = adjacency.sum(-1, keepdim=True).clamp_min(1)
        neighbors = adjacency @ features / degree
        return self.norm(
            F.gelu(self.self_projection(features) + self.neighbor_projection(neighbors))
        )


class TopologyEncoder(nn.Module):
    def __init__(self, hidden_dim: int, layers: int) -> None:
        super().__init__()
        self.position_projection = nn.Sequential(nn.Linear(3, hidden_dim), nn.Tanh())
        self.layers = nn.ModuleList(GraphConvolution(hidden_dim) for _ in range(layers))

    def forward(self, topology: DynamicTopology) -> torch.Tensor:
        if not topology.nodes:
            raise ValueError("Topology must contain at least the current node")
        features = torch.stack(
            [node.semantic + self.position_projection(node.position) for node in topology.nodes]
        )
        adjacency = features.new_zeros((len(topology.nodes), len(topology.nodes)))
        adjacency.fill_diagonal_(1)
        for left, neighbors in topology.edges.items():
            for right in neighbors:
                adjacency[left, right] = 1
        for layer in self.layers:
            features = layer(features, adjacency)
        return features


class VisualTopologyFusion(nn.Module):
    def __init__(self, hidden_dim: int, heads: int) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(hidden_dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, grounded: torch.Tensor, graph_features: list[torch.Tensor]) -> torch.Tensor:
        width = max(item.shape[0] for item in graph_features)
        padded = grounded.new_zeros((len(graph_features), width, grounded.shape[-1]))
        mask = torch.ones((len(graph_features), width), dtype=torch.bool, device=grounded.device)
        for row, features in enumerate(graph_features):
            padded[row, : features.shape[0]] = features
            mask[row, : features.shape[0]] = False
        attended, _ = self.attention(grounded[:, None], padded, padded, key_padding_mask=mask)
        return self.norm(grounded + attended[:, 0])
