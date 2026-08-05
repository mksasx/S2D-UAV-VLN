from __future__ import annotations

import time
from contextlib import suppress
from multiprocessing.connection import Client, Connection
from typing import Any

from ..config import ProjectConfig
from ..protocols import AERIALVLN_ACTIONS
from .adapters import observation_from_payload
from .base import EnvObservation, EnvStep, NavigationEnv


class AerialVLNSidecarEnv(NavigationEnv):
    """Trusted-localhost client for the official AirVLN environment sidecar."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self._connection: Connection | None = None
        simulator = config.evaluation.simulator
        deadline = time.monotonic() + simulator.connect_timeout
        last_error: OSError | None = None
        while time.monotonic() < deadline:
            try:
                self._connection = Client(
                    (simulator.host, simulator.port), authkey=simulator.authkey.encode()
                )
                break
            except OSError as error:
                last_error = error
                time.sleep(0.25)
        else:
            raise ConnectionError(
                f"Could not connect to AerialVLN sidecar at "
                f"{simulator.host}:{simulator.port} within {simulator.connect_timeout}s"
            ) from last_error

    @property
    def action_names(self) -> list[str]:
        return list(AERIALVLN_ACTIONS)

    def _request(self, command: str, **values: Any) -> dict[str, Any]:
        if self._connection is None:
            raise RuntimeError("AerialVLN sidecar connection is closed")
        self._connection.send({"command": command, **values})
        response = self._connection.recv()
        if not isinstance(response, dict):
            raise RuntimeError("Malformed response from AerialVLN sidecar")
        if response.get("error"):
            raise RuntimeError(f"AerialVLN sidecar error:\n{response['error']}")
        return response

    def reset(self, seed: int | None = None, episode_id: str | None = None) -> EnvObservation:
        response = self._request("reset", seed=seed, episode_id=episode_id)
        split = response["observation"].get("split")
        if split != self.config.evaluation.split:
            raise ValueError(
                f"AerialVLN sidecar split is {split!r}, but config requests "
                f"{self.config.evaluation.split!r}"
            )
        return observation_from_payload(response["observation"], self.config)

    def step(self, action: int) -> EnvStep:
        if not 0 <= action < len(AERIALVLN_ACTIONS):
            raise ValueError(f"Invalid AerialVLN action id: {action}")
        response = self._request("step", action=action)
        return EnvStep(
            observation=observation_from_payload(response["observation"], self.config),
            terminated=bool(response["terminated"]),
            truncated=bool(response.get("truncated", False)),
            info=dict(response.get("info", {})),
        )

    def close(self) -> None:
        connection, self._connection = self._connection, None
        if connection is None:
            return
        with suppress(BrokenPipeError, EOFError, OSError):
            connection.send({"command": "disconnect"})
        connection.close()

    def __del__(self) -> None:
        self.close()
