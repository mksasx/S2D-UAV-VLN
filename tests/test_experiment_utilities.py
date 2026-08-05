from __future__ import annotations

import json

import torch

from s2d_uav.aggregate import aggregate_seed_files
from s2d_uav.config import load_config
from s2d_uav.envs.toy import ToyUAVEnv
from s2d_uav.envs.wrappers import GaussianRGBNoiseEnv


def test_noise_wrapper_is_seeded_clipped_and_does_not_touch_depth() -> None:
    config = load_config("configs/smoke.yaml")
    clean_env = ToyUAVEnv(config)
    clean = clean_env.reset(seed=4, episode_id="same")
    noisy_env = GaussianRGBNoiseEnv(ToyUAVEnv(config), sigma=0.1, seed=99)
    noisy = noisy_env.reset(seed=4, episode_id="same")
    repeated_env = GaussianRGBNoiseEnv(ToyUAVEnv(config), sigma=0.1, seed=99)
    repeated = repeated_env.reset(seed=4, episode_id="same")
    assert torch.equal(noisy.rgb, repeated.rgb)
    assert not torch.equal(clean.rgb, noisy.rgb)
    assert torch.equal(clean.depth, noisy.depth)
    assert noisy.rgb.min() >= 0 and noisy.rgb.max() <= 1


def test_seed_aggregation_uses_sample_standard_deviation(tmp_path) -> None:
    paths = []
    for index, ne in enumerate((1.0, 3.0, 5.0)):
        path = tmp_path / f"seed{index}.json"
        path.write_text(
            json.dumps({"episodes": 10, "ne": ne, "sr": 50 + index, "osr": 60 + index}),
            encoding="utf-8",
        )
        paths.append(path)
    result = aggregate_seed_files(paths)
    assert result["ddof"] == 1
    assert result["metrics"]["ne"]["mean"] == 3.0
    assert result["metrics"]["ne"]["sample_std"] == 2.0
