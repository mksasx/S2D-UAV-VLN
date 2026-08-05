from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch

from ..config import ProjectConfig
from ..data.io import deterministic_feature
from .base import EnvObservation, EnvStep, NavigationEnv


@dataclass(slots=True)
class ToyEpisode:
    episode_id: str
    color_name: str
    color: torch.Tensor
    goal: torch.Tensor


class ToyUAVEnv(NavigationEnv):
    """Deterministic 3D navigation task used only for integration tests."""

    def __init__(self, config: ProjectConfig, max_steps: int | None = None) -> None:
        self.config = config
        self.max_steps = max_steps or config.training.max_rollout_steps
        self._position = torch.zeros(3)
        self._episode = self._make_episode("toy-0")
        self._steps = 0
        self._done = False

    @property
    def action_names(self) -> list[str]:
        return self.config.data.actions

    @staticmethod
    def _make_episode(episode_id: str) -> ToyEpisode:
        digest = hashlib.blake2b(episode_id.encode(), digest_size=4).digest()
        colors = [
            ("red", torch.tensor([1.0, 0.05, 0.05])),
            ("green", torch.tensor([0.05, 1.0, 0.05])),
            ("blue", torch.tensor([0.05, 0.05, 1.0])),
        ]
        color_name, color = colors[digest[0] % len(colors)]
        goal = torch.tensor(
            [3.0 + digest[1] % 3, float(int(digest[2] % 5) - 2), float(int(digest[3] % 3) - 1)]
        )
        return ToyEpisode(episode_id, color_name, color, goal)

    def reset(self, seed: int | None = None, episode_id: str | None = None) -> EnvObservation:
        if episode_id is None:
            episode_id = f"toy-{0 if seed is None else seed % 10000}"
        self._episode = self._make_episode(episode_id)
        self._position = torch.zeros(3)
        self._steps = 0
        self._done = False
        return self._observation()

    def _distance(self, position: torch.Tensor | None = None) -> float:
        return torch.linalg.vector_norm(
            (position if position is not None else self._position) - self._episode.goal
        ).item()

    def _move_for(self, action_name: str) -> torch.Tensor:
        mapping = {
            "FORWARD": torch.tensor([1.0, 0.0, 0.0]),
            "BACKWARD": torch.tensor([-1.0, 0.0, 0.0]),
            "LEFT": torch.tensor([0.0, -1.0, 0.0]),
            "RIGHT": torch.tensor([0.0, 1.0, 0.0]),
            "UP": torch.tensor([0.0, 0.0, 1.0]),
            "DOWN": torch.tensor([0.0, 0.0, -1.0]),
        }
        return mapping.get(action_name, torch.zeros(3))

    def expert_action(self) -> int:
        delta = self._episode.goal - self._position
        if self._distance() <= self.config.reward.success_radius:
            return self.action_names.index("STOP")
        priorities = [
            (abs(float(delta[0])), "FORWARD" if delta[0] >= 0 else "BACKWARD"),
            (abs(float(delta[1])), "RIGHT" if delta[1] >= 0 else "LEFT"),
            (abs(float(delta[2])), "UP" if delta[2] >= 0 else "DOWN"),
        ]
        _, action = max(priorities)
        return self.action_names.index(action)

    def _observation(self) -> EnvObservation:
        height, width = self.config.data.image_size
        distance = self._distance()
        intensity = max(0.15, 1 - distance / 12)
        rgb = self._episode.color[:, None, None].expand(3, height, width).clone() * intensity
        # A contrasting horizon makes the visual branch depend on geometry as well as color.
        rgb[:, : height // 3] *= 0.35
        depth = torch.full((1, height, width), max(distance, 0.05))
        pose = torch.cat([self._position.clone(), torch.zeros(1)])
        focal = float(max(height, width))
        intrinsics = torch.tensor(
            [[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]],
            dtype=torch.float32,
        )
        box = torch.tensor([[width * 0.25, height * 0.25, width * 0.75, height * 0.8]])
        label = f"{self._episode.color_name} target"
        feature = deterministic_feature(label, self.config.data.proposal_dim)[None]
        frontier_positions, frontier_features, frontier_ids = [], [], []
        for action_name in self.action_names:
            if action_name == "STOP":
                continue
            candidate = self._position + self._move_for(action_name)
            frontier_positions.append(candidate)
            frontier_features.append(
                deterministic_feature(
                    label if self._distance(candidate) < distance else f"away {action_name}",
                    self.config.data.proposal_dim,
                )
            )
            frontier_ids.append(
                "frontier:" + ":".join(f"{value:.0f}" for value in candidate.tolist())
            )
        return EnvObservation(
            rgb=rgb.clamp(0, 1),
            depth=depth,
            pose=pose,
            instruction=f"Fly to the {self._episode.color_name} target and stop nearby.",
            episode_id=self._episode.episode_id,
            distance_to_goal=distance,
            intrinsics=intrinsics,
            proposal_boxes=box,
            proposal_features=feature,
            proposal_labels=[label],
            frontier_positions=torch.stack(frontier_positions),
            frontier_features=torch.stack(frontier_features),
            frontier_ids=frontier_ids,
        )

    def step(self, action: int) -> EnvStep:
        if self._done:
            raise RuntimeError("step() called after episode termination")
        if not 0 <= action < len(self.action_names):
            raise ValueError(f"Invalid action id: {action}")
        action_name = self.action_names[action]
        self._position += self._move_for(action_name)
        self._steps += 1
        stopped = action_name == "STOP"
        truncated = self._steps >= self.max_steps and not stopped
        self._done = stopped or truncated
        observation = self._observation()
        return EnvStep(
            observation=observation,
            terminated=stopped,
            truncated=truncated,
            info={
                "stopped": stopped,
                "success": stopped
                and observation.distance_to_goal <= self.config.reward.success_radius,
            },
        )


def make_env(
    config: ProjectConfig,
    seed: int = 0,
    episode_id: str | None = None,
) -> ToyUAVEnv:
    del seed, episode_id
    return ToyUAVEnv(config)
