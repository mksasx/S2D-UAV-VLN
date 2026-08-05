from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..config import ProjectConfig
from ..data.io import read_json_records
from ..utils import import_callable
from .aerialvln import AerialVLNSidecarEnv
from .base import NavigationEnv
from .openfly import (
    OpenFlyAirSimRenderer,
    OpenFlyNavigationEnv,
    OpenFlyRenderer,
    make_openfly_renderer,
    openfly_scene_family,
)
from .toy import make_env as make_toy_env


class ConfiguredEnvFactory:
    """Resolve external plugins or built-in official-protocol adapters lazily."""

    def __init__(self, spec: str | None = None) -> None:
        self.external: Callable[..., NavigationEnv] | None = import_callable(spec) if spec else None
        self._openfly_records: list[dict[str, Any]] | None = None
        self._openfly_renderer: OpenFlyRenderer | None = None
        self._openfly_scene: str | None = None

    def _manifest_path(self, config: ProjectConfig) -> Path:
        value = Path(config.evaluation.manifest)
        if value.is_absolute():
            return value
        candidates = [
            Path(config.data.root) / value,
            Path(config.evaluation.simulator.root) / value,
            value,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"OpenFly evaluation manifest {value} was not found under data.root, "
            "simulator.root, or the current directory"
        )

    def _openfly_episode(
        self, config: ProjectConfig, seed: int, episode_id: str | None
    ) -> tuple[dict[str, Any], int]:
        if self._openfly_records is None:
            self._openfly_records = read_json_records(self._manifest_path(config))
            scene_filter = config.evaluation.simulator.scene_filter
            if scene_filter:
                self._openfly_records = [
                    record
                    for record in self._openfly_records
                    if scene_filter in str(record.get("image_path", "")).split("/")[0]
                ]
            simulator = config.evaluation.simulator
            if simulator.require_complete_test_set:
                actual_scenes = {
                    str(record.get("image_path", "")).split("/")[0]
                    for record in self._openfly_records
                }
                expected_scenes = set(simulator.required_scenes)
                missing = sorted(expected_scenes - actual_scenes)
                extra = sorted(actual_scenes - expected_scenes)
                if missing or extra:
                    raise ValueError(
                        "OpenFly test manifest scene coverage differs from the pinned complete "
                        f"protocol (missing={missing}, extra={extra})"
                    )
                if len(self._openfly_records) != simulator.expected_episode_count:
                    raise ValueError(
                        "OpenFly test manifest episode count differs from the pinned complete "
                        f"protocol: expected {simulator.expected_episode_count}, got "
                        f"{len(self._openfly_records)}"
                    )
                scene_counts = Counter(
                    str(record.get("image_path", "")).split("/")[0]
                    for record in self._openfly_records
                )
                wrong_counts = {
                    scene: scene_counts[scene]
                    for scene in sorted(expected_scenes)
                    if scene_counts[scene] != simulator.expected_episodes_per_scene
                }
                if wrong_counts:
                    raise ValueError(
                        "OpenFly test manifest per-scene counts differ from the pinned "
                        f"complete protocol: expected {simulator.expected_episodes_per_scene}, "
                        f"got {wrong_counts}"
                    )
                unsupported = sorted(
                    scene
                    for scene in actual_scenes
                    if openfly_scene_family(scene) not in {"airsim", "ue"}
                )
                if unsupported:
                    raise ValueError(
                        "The built-in complete-test adapter cannot render scenes "
                        f"{unsupported}; provide an explicit external adapter"
                    )
        if not self._openfly_records:
            raise ValueError("OpenFly evaluation manifest is empty")
        if episode_id is not None:
            for index, record in enumerate(self._openfly_records):
                identifier = str(record.get("episode_id", f"openfly-{index:06d}"))
                if identifier == str(episode_id):
                    return record, index
            raise KeyError(f"Unknown OpenFly episode_id: {episode_id}")
        index = (seed - config.seed) % len(self._openfly_records)
        return self._openfly_records[index], index

    def evaluation_episode_count(self, config: ProjectConfig) -> int | None:
        if self.external is not None or config.evaluation.simulator.backend not in {
            "openfly",
            "openfly_airsim",
        }:
            return None
        self._openfly_episode(config, config.seed, None)
        return len(self._openfly_records or [])

    def __call__(
        self, config: ProjectConfig, seed: int, episode_id: str | None
    ) -> NavigationEnv:
        if self.external is not None:
            try:
                return self.external(config=config, seed=seed, episode_id=episode_id)
            except TypeError as error:
                raise TypeError(
                    "Environment factory must accept keyword arguments config, seed, and "
                    "episode_id"
                ) from error
        backend = config.evaluation.simulator.backend
        if backend == "toy":
            return make_toy_env(config=config, seed=seed, episode_id=episode_id)
        if backend == "external":
            raise ValueError("simulator.backend=external requires --env-factory module:function")
        if backend == "aerialvln_sidecar":
            return AerialVLNSidecarEnv(config)
        if backend in {"openfly", "openfly_airsim"}:
            record, index = self._openfly_episode(config, seed, episode_id)
            scene = str(record.get("image_path", "")).split("/")[0]
            if not scene:
                raise ValueError(f"OpenFly episode {index} has no image_path scene prefix")
            if self._openfly_renderer is None or scene != self._openfly_scene:
                if self._openfly_renderer is not None:
                    self._openfly_renderer.close()
                if backend == "openfly_airsim":
                    if openfly_scene_family(scene) != "airsim":
                        raise ValueError(
                            f"openfly_airsim cannot render non-AirSim scene {scene!r}; use "
                            "simulator.backend=openfly for the complete test set"
                        )
                    self._openfly_renderer = OpenFlyAirSimRenderer(
                        scene, config.evaluation.simulator
                    )
                else:
                    self._openfly_renderer = make_openfly_renderer(
                        scene, config.evaluation.simulator
                    )
                self._openfly_scene = scene
            return OpenFlyNavigationEnv(config, record, self._openfly_renderer, index)
        raise ValueError(f"Unsupported simulator backend: {backend}")

    def close(self) -> None:
        if self._openfly_renderer is not None:
            self._openfly_renderer.close()
            self._openfly_renderer = None
            self._openfly_scene = None
