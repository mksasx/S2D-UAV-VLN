from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass(slots=True)
class FrontierBatch:
    positions: torch.Tensor  # [B, F, 3]
    features: torch.Tensor  # [B, F, D]
    mask: torch.Tensor  # [B, F]
    ids: list[list[str]] = field(default_factory=list)

    def to(self, device: torch.device) -> FrontierBatch:
        return FrontierBatch(
            positions=self.positions.to(device),
            features=self.features.to(device),
            mask=self.mask.to(device),
            ids=self.ids,
        )


@dataclass(slots=True)
class StepBatch:
    rgb: torch.Tensor  # [B, 3, H, W], normalized to [0, 1]
    depth: torch.Tensor  # [B, 1, H, W], metric depth
    pose: torch.Tensor  # [B, 4] = local x, y, z, yaw
    intrinsics: torch.Tensor  # [B, 3, 3]
    camera_to_body: torch.Tensor  # [B, 4, 4]
    proposal_boxes: torch.Tensor  # [B, K, 4], xyxy pixels
    proposal_features: torch.Tensor  # [B, K, D]
    proposal_mask: torch.Tensor  # [B, K]
    proposal_labels: list[list[str]]
    frontiers: FrontierBatch
    instructions: list[str]
    episode_ids: list[str]
    active: torch.Tensor  # [B]
    action_mask: torch.Tensor | None = None  # [B, A], True for reachable actions

    def to(self, device: torch.device) -> StepBatch:
        return StepBatch(
            rgb=self.rgb.to(device),
            depth=self.depth.to(device),
            pose=self.pose.to(device),
            intrinsics=self.intrinsics.to(device),
            camera_to_body=self.camera_to_body.to(device),
            proposal_boxes=self.proposal_boxes.to(device),
            proposal_features=self.proposal_features.to(device),
            proposal_mask=self.proposal_mask.to(device),
            proposal_labels=self.proposal_labels,
            frontiers=self.frontiers.to(device),
            instructions=self.instructions,
            episode_ids=self.episode_ids,
            active=self.active.to(device),
            action_mask=self.action_mask.to(device) if self.action_mask is not None else None,
        )


@dataclass(slots=True)
class TrajectoryBatch:
    rgb: torch.Tensor  # [B, T, 3, H, W]
    depth: torch.Tensor  # [B, T, 1, H, W]
    pose: torch.Tensor  # [B, T, 4]
    intrinsics: torch.Tensor  # [B, T, 3, 3]
    camera_to_body: torch.Tensor  # [B, T, 4, 4]
    proposal_boxes: torch.Tensor  # [B, T, K, 4]
    proposal_features: torch.Tensor  # [B, T, K, D]
    proposal_mask: torch.Tensor  # [B, T, K]
    proposal_labels: list[list[list[str]]]
    frontier_positions: torch.Tensor  # [B, T, F, 3]
    frontier_features: torch.Tensor  # [B, T, F, D]
    frontier_mask: torch.Tensor  # [B, T, F]
    frontier_ids: list[list[list[str]]]
    actions: torch.Tensor  # [B, T]
    valid_steps: torch.Tensor  # [B, T]
    instructions: list[str]
    episode_ids: list[str]
    distances: torch.Tensor  # [B, T]
    action_mask: torch.Tensor  # [B, T, A]

    def step(self, time: int) -> StepBatch:
        labels = [episode[time] if time < len(episode) else [] for episode in self.proposal_labels]
        frontier_ids = [
            episode[time] if time < len(episode) else [] for episode in self.frontier_ids
        ]
        return StepBatch(
            rgb=self.rgb[:, time],
            depth=self.depth[:, time],
            pose=self.pose[:, time],
            intrinsics=self.intrinsics[:, time],
            camera_to_body=self.camera_to_body[:, time],
            proposal_boxes=self.proposal_boxes[:, time],
            proposal_features=self.proposal_features[:, time],
            proposal_mask=self.proposal_mask[:, time],
            proposal_labels=labels,
            frontiers=FrontierBatch(
                positions=self.frontier_positions[:, time],
                features=self.frontier_features[:, time],
                mask=self.frontier_mask[:, time],
                ids=frontier_ids,
            ),
            instructions=self.instructions,
            episode_ids=self.episode_ids,
            active=self.valid_steps[:, time],
            action_mask=self.action_mask[:, time],
        )

    @property
    def batch_size(self) -> int:
        return self.rgb.shape[0]

    @property
    def steps(self) -> int:
        return self.rgb.shape[1]

    def to(self, device: torch.device) -> TrajectoryBatch:
        values: dict[str, Any] = {}
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            values[name] = value.to(device) if isinstance(value, torch.Tensor) else value
        return TrajectoryBatch(**values)


@dataclass(slots=True)
class PolicyOutput:
    logits: torch.Tensor  # [B, A]
    context_tokens: torch.Tensor  # [B, S, D]
    context_mask: torch.Tensor  # [B, S]
    history_weights: list[torch.Tensor]
    selected_history: list[list[int]]
    loc_active: torch.Tensor  # [B]
    loc_frontier_ids: list[str | None]
    structured_prompts: list[str]
    navigation_prompts: list[str]
    loc_contexts: list[str]


@dataclass(slots=True)
class RewardSignals:
    previous_distance: float
    next_distance: float
    initial_distance: float
    action: int
    stop_action: int
    next_image_embedding: torch.Tensor
    instruction_embedding: torch.Tensor
    next_pose: torch.Tensor
    previous_poses: list[torch.Tensor]
    previous_image_embeddings: list[torch.Tensor]


@dataclass(slots=True)
class RewardBreakdown:
    total: float
    progress: float
    goal: float
    semantic: float
    path: float
    revisit: float
    deviation: float
