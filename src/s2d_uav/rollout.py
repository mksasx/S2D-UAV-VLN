from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch.distributions import Categorical

from .config import ProjectConfig
from .envs.base import EnvObservation, NavigationEnv, observation_to_batch
from .models.policy import SemanticDecisionPolicy
from .rewards import CompositeReward, RewardEncoder
from .types import RewardBreakdown, RewardSignals

EnvFactory = Callable[[ProjectConfig, int, str | None], NavigationEnv]


@dataclass(slots=True)
class RolloutTrajectory:
    episode_id: str
    instruction: str
    observations: list[EnvObservation] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    old_action_log_probs: list[float] = field(default_factory=list)
    rewards: list[RewardBreakdown] = field(default_factory=list)
    distances: list[float] = field(default_factory=list)
    discounted_return: float = 0.0
    stopped: bool = False


class RolloutCollector:
    def __init__(
        self,
        config: ProjectConfig,
        policy: SemanticDecisionPolicy,
        reward_encoder: RewardEncoder,
        env_factory: EnvFactory,
        device: torch.device,
    ) -> None:
        self.config = config
        self.policy = policy
        self.reward_encoder = reward_encoder.to(device).eval()
        self.env_factory = env_factory
        self.device = device
        self.stop_action = config.data.actions.index("STOP")

    @torch.no_grad()
    def collect_group(self, seed: int, episode_id: str | None = None) -> list[RolloutTrajectory]:
        trajectories = []
        shared_episode_id = episode_id
        was_training = self.policy.training
        self.policy.eval()
        for member in range(self.config.training.grpo_group_size):
            member_seed = seed + member
            env = self.env_factory(self.config, member_seed, shared_episode_id)
            try:
                if env.action_names != self.config.data.actions:
                    raise ValueError("Environment action order differs from data.actions")
                initial = env.reset(seed=member_seed, episode_id=shared_episode_id)
                if shared_episode_id is None:
                    shared_episode_id = initial.episode_id
                trajectory = self._collect_one(env, initial)
            finally:
                env.close()
            trajectories.append(trajectory)
        self.policy.train(was_training)
        return trajectories

    def _collect_one(self, env: NavigationEnv, initial: EnvObservation) -> RolloutTrajectory:
        state = self.policy.new_states(1)
        reward_function = CompositeReward(self.config.reward)
        reward_function.reset()
        instruction_embedding = self.reward_encoder.encode_texts(
            [initial.instruction], self.device
        )[0]
        current = initial
        poses = [current.pose]
        image_embeddings = [
            self.reward_encoder.encode_images(current.rgb[None].to(self.device))[0].cpu()
        ]
        result = RolloutTrajectory(
            episode_id=initial.episode_id,
            instruction=initial.instruction,
            distances=[initial.distance_to_goal],
        )
        for _ in range(self.config.training.max_rollout_steps):
            step_batch = observation_to_batch(current, self.config.data.proposal_dim, self.device)
            output = self.policy.forward_step(step_batch, state)
            distribution = Categorical(logits=output.logits[0])
            action = int(distribution.sample())
            transition = env.step(action)
            next_observation = transition.observation
            next_embedding = self.reward_encoder.encode_images(
                next_observation.rgb[None].to(self.device)
            )[0]
            signals = RewardSignals(
                previous_distance=current.distance_to_goal,
                next_distance=next_observation.distance_to_goal,
                initial_distance=initial.distance_to_goal,
                action=action,
                stop_action=self.stop_action,
                next_image_embedding=next_embedding,
                instruction_embedding=instruction_embedding,
                next_pose=next_observation.pose.to(self.device),
                previous_poses=[pose.to(self.device) for pose in poses[:-1]],
                previous_image_embeddings=[
                    embedding.to(self.device) for embedding in image_embeddings[:-1]
                ],
            )
            reward = reward_function(signals)
            result.observations.append(current)
            result.actions.append(action)
            result.old_action_log_probs.append(
                float(distribution.log_prob(torch.tensor(action, device=self.device)))
            )
            result.rewards.append(reward)
            result.distances.append(next_observation.distance_to_goal)
            poses.append(next_observation.pose)
            image_embeddings.append(next_embedding.cpu())
            current = next_observation
            if transition.terminated or transition.truncated:
                result.stopped = bool(transition.info.get("stopped", action == self.stop_action))
                break
        result.discounted_return = sum(
            (self.config.reward.gamma**time) * reward.total
            for time, reward in enumerate(result.rewards)
        )
        return result
