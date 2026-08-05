from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

AERIALVLN_ACTIONS = (
    "STOP",
    "MOVE_FORWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "GO_UP",
    "GO_DOWN",
    "MOVE_LEFT",
    "MOVE_RIGHT",
)

# OpenFly's reference evaluator uses integer IDs rather than symbolic names.  These
# names make its two longer forward actions unambiguous while preserving that ID order.
OPENFLY_ACTIONS = (
    "STOP",
    "MOVE_FORWARD_3M",
    "TURN_LEFT_30DEG",
    "TURN_RIGHT_30DEG",
    "GO_UP_3M",
    "GO_DOWN_3M",
    "MOVE_LEFT_3M",
    "MOVE_RIGHT_3M",
    "MOVE_FORWARD_6M",
    "MOVE_FORWARD_9M",
)

ProtocolName = Literal["generic", "aerialvln", "openfly"]


@dataclass(frozen=True, slots=True)
class BenchmarkProtocol:
    name: ProtocolName
    action_names: tuple[str, ...] | None
    max_steps: int | None
    success_radius: float | None
    distance_dimensions: Literal["adapter", "xy", "xyz"]
    threshold_inclusive: bool
    success_requires_stop: bool
    success_requires_episode_end: bool

    def within_success_radius(self, distance: float, radius: float) -> bool:
        return distance <= radius if self.threshold_inclusive else distance < radius

    def is_success(
        self,
        distance: float,
        radius: float,
        *,
        stopped: bool,
        episode_ended: bool,
    ) -> bool:
        return (
            self.within_success_radius(distance, radius)
            and (stopped or not self.success_requires_stop)
            and (episode_ended or not self.success_requires_episode_end)
        )


_PROTOCOLS: dict[ProtocolName, BenchmarkProtocol] = {
    "generic": BenchmarkProtocol(
        name="generic",
        action_names=None,
        max_steps=None,
        success_radius=None,
        distance_dimensions="adapter",
        threshold_inclusive=True,
        success_requires_stop=True,
        success_requires_episode_end=False,
    ),
    "aerialvln": BenchmarkProtocol(
        name="aerialvln",
        action_names=AERIALVLN_ACTIONS,
        max_steps=500,
        success_radius=20.0,
        # The camera-ready paper is the project contract: NE is the adapter's
        # terminal straight-line distance, SR requires STOP within 20 m, and
        # OSR records entering that same inclusive radius at any step.
        distance_dimensions="adapter",
        threshold_inclusive=True,
        success_requires_stop=True,
        success_requires_episode_end=False,
    ),
    "openfly": BenchmarkProtocol(
        name="openfly",
        action_names=OPENFLY_ACTIONS,
        max_steps=100,
        success_radius=20.0,
        distance_dimensions="adapter",
        threshold_inclusive=True,
        success_requires_stop=True,
        success_requires_episode_end=False,
    ),
}


def get_protocol(name: ProtocolName | str) -> BenchmarkProtocol:
    try:
        return _PROTOCOLS[name]  # type: ignore[index]
    except KeyError as error:
        raise ValueError(f"Unknown evaluation protocol {name!r}") from error


def validate_official_protocol(
    name: ProtocolName | str,
    actions: list[str],
    max_steps: int,
    success_radius: float,
) -> None:
    protocol = get_protocol(name)
    if protocol.action_names is not None and tuple(actions) != protocol.action_names:
        raise ValueError(
            f"{protocol.name} requires official action order "
            f"{list(protocol.action_names)}, got {actions}"
        )
    if protocol.max_steps is not None and max_steps != protocol.max_steps:
        raise ValueError(
            f"{protocol.name} official evaluation requires max_steps={protocol.max_steps}, "
            f"got {max_steps}; use protocol=generic for a non-official ablation"
        )
    if protocol.success_radius is not None and success_radius != protocol.success_radius:
        raise ValueError(
            f"{protocol.name} official evaluation requires success_radius="
            f"{protocol.success_radius}, got {success_radius}; use protocol=generic for a "
            "non-official ablation"
        )
