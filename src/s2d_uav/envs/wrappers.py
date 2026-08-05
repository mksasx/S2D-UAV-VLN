from __future__ import annotations

from dataclasses import replace

import torch

from .base import EnvObservation, EnvStep, NavigationEnv


class GaussianRGBNoiseEnv(NavigationEnv):
    """Channel-independent N(0, sigma^2) noise in [0,1] RGB space; depth is untouched."""

    def __init__(self, env: NavigationEnv, sigma: float, seed: int) -> None:
        if sigma < 0:
            raise ValueError("Gaussian noise sigma must be non-negative")
        self.env = env
        self.sigma = sigma
        self.generator = torch.Generator(device="cpu").manual_seed(seed)

    @property
    def action_names(self) -> list[str]:
        return self.env.action_names

    def _perturb(self, observation: EnvObservation) -> EnvObservation:
        if self.sigma == 0:
            return observation
        noise = torch.randn(
            observation.rgb.shape,
            generator=self.generator,
            dtype=observation.rgb.dtype,
            device="cpu",
        ).to(observation.rgb.device)
        return replace(observation, rgb=(observation.rgb + self.sigma * noise).clamp(0, 1))

    def reset(self, seed: int | None = None, episode_id: str | None = None) -> EnvObservation:
        return self._perturb(self.env.reset(seed=seed, episode_id=episode_id))

    def step(self, action: int) -> EnvStep:
        transition = self.env.step(action)
        return replace(transition, observation=self._perturb(transition.observation))

    def close(self) -> None:
        self.env.close()
