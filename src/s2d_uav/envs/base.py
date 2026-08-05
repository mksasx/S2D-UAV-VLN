from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import torch

from ..types import FrontierBatch, StepBatch


@dataclass(slots=True)
class EnvObservation:
    rgb: torch.Tensor
    depth: torch.Tensor
    pose: torch.Tensor
    instruction: str
    episode_id: str
    distance_to_goal: float
    intrinsics: torch.Tensor
    camera_to_body: torch.Tensor = field(default_factory=lambda: torch.eye(4))
    proposal_boxes: torch.Tensor = field(default_factory=lambda: torch.zeros(0, 4))
    proposal_features: torch.Tensor = field(default_factory=lambda: torch.zeros(0, 1))
    proposal_labels: list[str] = field(default_factory=list)
    frontier_positions: torch.Tensor = field(default_factory=lambda: torch.zeros(0, 3))
    frontier_features: torch.Tensor = field(default_factory=lambda: torch.zeros(0, 1))
    frontier_ids: list[str] = field(default_factory=list)
    action_mask: torch.Tensor | None = None


@dataclass(slots=True)
class EnvStep:
    observation: EnvObservation
    terminated: bool
    truncated: bool = False
    info: dict[str, Any] = field(default_factory=dict)


class NavigationEnv(ABC):
    @abstractmethod
    def reset(self, seed: int | None = None, episode_id: str | None = None) -> EnvObservation: ...

    @abstractmethod
    def step(self, action: int) -> EnvStep: ...

    @property
    @abstractmethod
    def action_names(self) -> list[str]: ...

    def close(self) -> None:
        """Release simulator resources. Stateless environments need no override."""
        return None



def observation_to_batch(
    observation: EnvObservation,
    proposal_dim: int,
    device: torch.device,
) -> StepBatch:
    proposal_count = observation.proposal_boxes.shape[0]
    frontier_count = observation.frontier_positions.shape[0]
    proposal_features = observation.proposal_features
    frontier_features = observation.frontier_features
    if proposal_count and proposal_features.shape != (proposal_count, proposal_dim):
        raise ValueError(
            f"Proposal features must be [{proposal_count},{proposal_dim}], "
            f"got {tuple(proposal_features.shape)}"
        )
    if frontier_count and frontier_features.shape != (frontier_count, proposal_dim):
        raise ValueError(
            f"Frontier features must be [{frontier_count},{proposal_dim}], "
            f"got {tuple(frontier_features.shape)}"
        )
    if proposal_count == 0:
        proposal_features = torch.zeros(1, proposal_dim)
        proposal_boxes = torch.zeros(1, 4)
        proposal_mask = torch.zeros(1, dtype=torch.bool)
    else:
        proposal_boxes = observation.proposal_boxes
        proposal_mask = torch.ones(proposal_count, dtype=torch.bool)
    if frontier_count == 0:
        frontier_features = torch.zeros(1, proposal_dim)
        frontier_positions = torch.zeros(1, 3)
        frontier_mask = torch.zeros(1, dtype=torch.bool)
    else:
        frontier_positions = observation.frontier_positions
        frontier_mask = torch.ones(frontier_count, dtype=torch.bool)
    return StepBatch(
        rgb=observation.rgb[None],
        depth=observation.depth[None],
        pose=observation.pose[None],
        intrinsics=observation.intrinsics[None],
        camera_to_body=observation.camera_to_body[None],
        proposal_boxes=proposal_boxes[None],
        proposal_features=proposal_features[None],
        proposal_mask=proposal_mask[None],
        proposal_labels=[observation.proposal_labels],
        frontiers=FrontierBatch(
            positions=frontier_positions[None],
            features=frontier_features[None],
            mask=frontier_mask[None],
            ids=[observation.frontier_ids],
        ),
        instructions=[observation.instruction],
        episode_ids=[observation.episode_id],
        active=torch.ones(1, dtype=torch.bool),
        action_mask=observation.action_mask[None] if observation.action_mask is not None else None,
    ).to(device)
