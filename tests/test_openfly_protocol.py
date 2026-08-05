from __future__ import annotations

import json

import numpy as np
import pytest

from s2d_uav.config import load_config
from s2d_uav.cli import _resolve_evaluation_episode_count
from s2d_uav.envs.factory import ConfiguredEnvFactory
from s2d_uav.envs.openfly import OpenFlyNavigationEnv, OpenFlyRenderer


class ArrayRenderer(OpenFlyRenderer):
    def render(
        self, pose: np.ndarray, pitch_degrees: float
    ) -> tuple[np.ndarray, np.ndarray]:
        del pose, pitch_degrees
        return np.zeros((8, 8, 3), dtype=np.uint8), np.ones((8, 8), dtype=np.float32)


def test_openfly_adapter_requires_stop_and_uses_inclusive_radius() -> None:
    config = load_config("configs/openfly.yaml")
    episode = {
        "episode_id": "boundary",
        "image_path": "env_airsim_16/example.png",
        "gpt_instruction": "Stop at the target.",
        "pos": [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
        "yaw": [0.0],
    }
    env = OpenFlyNavigationEnv(config, episode, ArrayRenderer(), 0)
    observation = env.reset()
    assert observation.distance_to_goal == pytest.approx(20.0)
    transition = env.step(0)
    assert transition.info["paper_metrics"] == {
        "navigation_error": pytest.approx(20.0),
        "success": 1.0,
        "oracle_success": 1.0,
    }


def _openfly_manifest(config) -> list[dict[str, str]]:
    return [
        {
            "episode_id": f"{scene}-{index}",
            "image_path": f"{scene}/episode-{index}.png",
        }
        for scene in config.evaluation.simulator.required_scenes
        for index in range(30)
    ]


def test_complete_openfly_manifest_accepts_all_240_official_test_episodes(tmp_path) -> None:
    config = load_config("configs/openfly.yaml")
    manifest = tmp_path / "eval_test.json"
    manifest.write_text(json.dumps(_openfly_manifest(config)), encoding="utf-8")
    config.evaluation.manifest = str(manifest)
    assert ConfiguredEnvFactory().evaluation_episode_count(config) == 240


def test_complete_openfly_manifest_rejects_missing_scene(tmp_path) -> None:
    config = load_config("configs/openfly.yaml")
    records = _openfly_manifest(config)
    missing_scene = config.evaluation.simulator.required_scenes[-1]
    records = [record for record in records if not record["image_path"].startswith(missing_scene)]
    records.extend(records[:30])
    manifest = tmp_path / "eval_test_missing_scene.json"
    manifest.write_text(json.dumps(records), encoding="utf-8")
    config.evaluation.manifest = str(manifest)
    with pytest.raises(ValueError, match="scene coverage"):
        ConfiguredEnvFactory().evaluation_episode_count(config)


def test_complete_openfly_evaluation_cannot_silently_run_a_subset() -> None:
    config = load_config("configs/openfly.yaml")
    assert _resolve_evaluation_episode_count(config, None, 240) == 240
    with pytest.raises(ValueError, match="requires exactly 240"):
        _resolve_evaluation_episode_count(config, 100, 240)
