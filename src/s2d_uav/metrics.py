from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .protocols import BenchmarkProtocol, get_protocol


@dataclass(slots=True)
class EpisodeMetrics:
    episode_id: str
    navigation_error: float
    success: float
    oracle_success: float
    stopped: bool
    episode_ended: bool
    steps: int


@dataclass(slots=True)
class AggregateMetrics:
    episodes: int
    ne: float
    sr: float
    osr: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def episode_metrics(
    episode_id: str,
    distances: list[float],
    stopped: bool,
    success_radius: float,
    protocol: BenchmarkProtocol | str = "generic",
    episode_ended: bool = True,
) -> EpisodeMetrics:
    if not distances:
        raise ValueError("At least one distance is required")
    resolved = get_protocol(protocol) if isinstance(protocol, str) else protocol
    return EpisodeMetrics(
        episode_id=episode_id,
        navigation_error=float(distances[-1]),
        success=float(
            resolved.is_success(
                distances[-1],
                success_radius,
                stopped=stopped,
                episode_ended=episode_ended,
            )
        ),
        oracle_success=float(
            any(resolved.within_success_radius(distance, success_radius) for distance in distances)
        ),
        stopped=stopped,
        episode_ended=episode_ended,
        steps=max(0, len(distances) - 1),
    )


def aggregate_metrics(episodes: list[EpisodeMetrics]) -> AggregateMetrics:
    if not episodes:
        raise ValueError("Cannot aggregate an empty episode list")
    return AggregateMetrics(
        episodes=len(episodes),
        ne=float(np.mean([item.navigation_error for item in episodes])),
        sr=100 * float(np.mean([item.success for item in episodes])),
        osr=100 * float(np.mean([item.oracle_success for item in episodes])),
    )
