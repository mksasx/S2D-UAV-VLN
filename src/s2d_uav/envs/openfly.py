from __future__ import annotations

import io
import math
import subprocess
import time
from abc import ABC, abstractmethod
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ProjectConfig, SimulatorConfig
from ..protocols import OPENFLY_ACTIONS
from .adapters import observation_from_payload
from .base import EnvObservation, EnvStep, NavigationEnv


def apply_openfly_action(pose: np.ndarray, action: int) -> np.ndarray:
    """Official OpenFly train/eval.py 10-action kinematics."""
    if pose.shape != (4,):
        raise ValueError("OpenFly pose must contain x, y, z, yaw")
    if not 0 <= action < len(OPENFLY_ACTIONS):
        raise ValueError(f"Invalid OpenFly action id: {action}")
    result = pose.astype(np.float64, copy=True)
    x, y, z, yaw = result
    if action in {1, 8, 9}:
        distance = {1: 3.0, 8: 6.0, 9: 9.0}[action]
        x += distance * math.cos(yaw)
        y += distance * math.sin(yaw)
    elif action == 2:
        yaw += math.radians(30)
    elif action == 3:
        yaw -= math.radians(30)
    elif action == 4:
        z += 3.0
    elif action == 5:
        z -= 3.0
    elif action == 6:
        x -= 3.0 * math.sin(yaw)
        y += 3.0 * math.cos(yaw)
    elif action == 7:
        x += 3.0 * math.sin(yaw)
        y -= 3.0 * math.cos(yaw)
    yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
    return np.asarray([x, y, z, yaw], dtype=np.float64)


class OpenFlyRenderer(ABC):
    @abstractmethod
    def render(self, pose: np.ndarray, pitch_degrees: float) -> tuple[np.ndarray, np.ndarray | None]: ...

    def close(self) -> None:
        return None


class OpenFlyAirSimRenderer(OpenFlyRenderer):
    def __init__(self, scene: str, config: SimulatorConfig) -> None:
        try:
            import airsim
        except ImportError as error:
            raise RuntimeError(
                "OpenFly AirSim rendering requires the AirSim Python package; "
                "install the simulator environment described in docs/benchmark_protocols.md"
            ) from error
        self.airsim = airsim
        self.process: subprocess.Popen | None = None
        self.client = None
        try:
            if config.launch:
                scene_dir = Path(config.root) / "envs" / "airsim" / scene
                start_script = scene_dir / "LinuxNoEditor" / "start.sh"
                if not start_script.is_file():
                    raise FileNotFoundError(f"OpenFly scene launcher not found: {start_script}")
                self.process = subprocess.Popen(
                    ["bash", str(start_script)],
                    cwd=scene_dir,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.STDOUT,
                )
                time.sleep(config.scene_startup_seconds)
            self.client = airsim.MultirotorClient()
            self.client.confirmConnection()
            self.client.enableApiControl(True)
            self.client.armDisarm(True)
        except BaseException:
            self.close()
            raise

    def render(self, pose: np.ndarray, pitch_degrees: float) -> tuple[np.ndarray, np.ndarray]:
        if self.client is None:
            raise RuntimeError("OpenFly AirSim renderer is closed")
        airsim = self.airsim
        x, y, z, yaw = pose.tolist()
        target = airsim.Pose(
            airsim.Vector3r(x, -y, -z),
            airsim.to_quaternion(math.radians(pitch_degrees), 0, -yaw),
        )
        self.client.moveByVelocityBodyFrameAsync(0, 0, 0, 0.02)
        self.client.simSetVehiclePose(target, True)
        responses = self.client.simGetImages(
            [
                airsim.ImageRequest("front_custom", airsim.ImageType.Scene, False, False),
                airsim.ImageRequest(
                    "front_custom", airsim.ImageType.DepthPlanar, True, False
                ),
            ]
        )
        rgb_response, depth_response = responses
        rgb_flat = np.frombuffer(rgb_response.image_data_uint8, dtype=np.uint8)
        pixels = rgb_response.height * rgb_response.width
        if not pixels or rgb_flat.size not in {pixels * 3, pixels * 4}:
            raise RuntimeError("OpenFly AirSim returned an empty or malformed RGB frame")
        rgb = rgb_flat.reshape(rgb_response.height, rgb_response.width, -1)[..., :3]
        depth = np.asarray(depth_response.image_data_float, dtype=np.float32)
        depth = depth.reshape(depth_response.height, depth_response.width)
        return rgb, depth

    def close(self) -> None:
        client, self.client = self.client, None
        if client is not None:
            with suppress(Exception):
                client.enableApiControl(False)
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)


class OpenFlyUnrealCVRenderer(OpenFlyRenderer):
    """Render the UE scenes included in the pinned official OpenFly test manifest."""

    def __init__(self, scene: str, config: SimulatorConfig) -> None:
        try:
            from unrealcv import Client
        except ImportError as error:
            raise RuntimeError(
                "OpenFly UE rendering requires the unrealcv Python package; install the "
                "official OpenFly environment described in docs/benchmark_protocols.md"
            ) from error
        self.process: subprocess.Popen | None = None
        self.client = Client((config.host, config.port))
        try:
            if config.launch:
                scene_dir = Path(config.root) / "envs" / "ue" / scene
                start_script = scene_dir / "CitySample.sh"
                if not start_script.is_file():
                    raise FileNotFoundError(f"OpenFly UE scene launcher not found: {start_script}")
                unrealcv_ini = (
                    scene_dir / "City_UE52" / "Binaries" / "Linux" / "unrealcv.ini"
                )
                if not unrealcv_ini.is_file():
                    raise FileNotFoundError(
                        f"OpenFly UnrealCV configuration not found: {unrealcv_ini}"
                    )
                ini_lines = unrealcv_ini.read_text(encoding="utf-8").splitlines()
                if not any(line.startswith("Port=") for line in ini_lines):
                    raise ValueError(f"OpenFly UnrealCV configuration has no Port=: {unrealcv_ini}")
                unrealcv_ini.write_text(
                    "\n".join(
                        f"Port={config.port}" if line.startswith("Port=") else line
                        for line in ini_lines
                    )
                    + "\n",
                    encoding="utf-8",
                )
                self.process = subprocess.Popen(
                    ["bash", str(start_script)],
                    cwd=scene_dir,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.STDOUT,
                )
                time.sleep(config.scene_startup_seconds)
            deadline = time.monotonic() + config.connect_timeout
            while time.monotonic() < deadline:
                if self.client.connect():
                    break
                time.sleep(0.25)
            else:
                raise ConnectionError(
                    f"Could not connect to OpenFly UnrealCV at {config.host}:{config.port} "
                    f"within {config.connect_timeout}s"
                )
            self.client.request("vset /cameras/spawn")
            self.client.request("vset /camera/1/size 1920 1080")
        except BaseException:
            self.close()
            raise

    def render(self, pose: np.ndarray, pitch_degrees: float) -> tuple[np.ndarray, np.ndarray]:
        from PIL import Image

        x, y, z, yaw = pose.tolist()
        location = f"{x * 100.0} {-y * 100.0} {z * 100.0}"
        rotation = f"{pitch_degrees} {-math.degrees(yaw)} 0"
        self.client.request(f"vset /camera/1/location {location}")
        self.client.request(f"vset /camera/1/rotation {rotation}")
        rgb_payload = self.client.request("vget /camera/1/lit png")
        depth_payload = self.client.request("vget /camera/1/depth npy")
        if not isinstance(rgb_payload, (bytes, bytearray)):
            raise RuntimeError("OpenFly UnrealCV returned a malformed RGB payload")
        if not isinstance(depth_payload, (bytes, bytearray)):
            raise RuntimeError("OpenFly UnrealCV returned a malformed depth payload")
        rgb = np.asarray(Image.open(io.BytesIO(rgb_payload)).convert("RGB"))
        # Unreal Engine world units are centimetres; the policy geometry expects metres.
        depth = np.asarray(np.load(io.BytesIO(depth_payload)), dtype=np.float32) / 100.0
        return rgb, depth

    def close(self) -> None:
        with suppress(Exception):
            self.client.disconnect()
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)


def openfly_scene_family(scene: str) -> str:
    if scene.startswith("env_airsim_"):
        return "airsim"
    if scene.startswith("env_ue_"):
        return "ue"
    if scene.startswith("env_gs_"):
        return "gs"
    if scene.startswith("env_game_"):
        return "gtav"
    raise ValueError(f"Unsupported OpenFly scene prefix: {scene!r}")


def make_openfly_renderer(scene: str, config: SimulatorConfig) -> OpenFlyRenderer:
    family = openfly_scene_family(scene)
    if family == "airsim":
        return OpenFlyAirSimRenderer(scene, config)
    if family == "ue":
        return OpenFlyUnrealCVRenderer(scene, config)
    raise RuntimeError(
        f"OpenFly scene {scene!r} requires the {family} renderer, which is not part of the "
        "pinned official test manifest supported by the built-in full-test adapter"
    )


class OpenFlyNavigationEnv(NavigationEnv):
    def __init__(
        self,
        config: ProjectConfig,
        episode: dict[str, Any],
        renderer: OpenFlyRenderer,
        episode_index: int,
    ) -> None:
        self.config = config
        self.episode = episode
        self.renderer = renderer
        self.episode_id = str(episode.get("episode_id", f"openfly-{episode_index:06d}"))
        positions = np.asarray(episode["pos"], dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] < 3 or len(positions) < 2:
            raise ValueError(f"OpenFly episode {self.episode_id} has invalid pos trajectory")
        self.start = positions[0, :3]
        self.goal = positions[-1, :3]
        yaw_values = episode.get("yaw", [0.0])
        self.initial_yaw = float(yaw_values[0])
        self.pitch = -45.0 if "high" in str(episode.get("image_path", "")) else 0.0
        self.pose = np.zeros(4, dtype=np.float64)
        self.steps = 0
        self.done = False
        self.oracle_success = False

    @property
    def scene(self) -> str:
        return str(self.episode.get("image_path", "")).split("/")[0]

    @property
    def action_names(self) -> list[str]:
        return list(OPENFLY_ACTIONS)

    def _distance(self) -> float:
        return float(np.linalg.norm(self.pose[:3] - self.goal))

    def _observation(self) -> EnvObservation:
        rgb, depth = self.renderer.render(self.pose, self.pitch)
        return observation_from_payload(
            {
                "rgb": rgb,
                "depth": depth,
                "pose": self.pose,
                "instruction": self.episode["gpt_instruction"],
                "episode_id": self.episode_id,
                "distance_to_goal": self._distance(),
            },
            self.config,
        )

    def reset(self, seed: int | None = None, episode_id: str | None = None) -> EnvObservation:
        del seed
        if episode_id is not None and str(episode_id) != self.episode_id:
            raise ValueError(f"Factory selected {self.episode_id}, requested {episode_id}")
        self.pose = np.asarray([*self.start, self.initial_yaw], dtype=np.float64)
        self.steps = 0
        self.done = False
        self.oracle_success = self._distance() <= self.config.evaluation.success_radius
        return self._observation()

    def step(self, action: int) -> EnvStep:
        if self.done:
            raise RuntimeError("step() called after OpenFly episode termination")
        self.pose = apply_openfly_action(self.pose, action)
        self.steps += 1
        stopped = action == 0
        truncated = self.steps >= self.config.evaluation.max_steps and not stopped
        self.done = stopped or truncated
        observation = self._observation()
        inside_radius = observation.distance_to_goal <= self.config.evaluation.success_radius
        success = stopped and inside_radius
        self.oracle_success = self.oracle_success or inside_radius
        return EnvStep(
            observation=observation,
            terminated=stopped,
            truncated=truncated,
            info={
                "stopped": stopped,
                "scene": self.scene,
                "termination_reason": "stop" if stopped else "horizon" if truncated else None,
                "paper_metrics": {
                    "navigation_error": observation.distance_to_goal,
                    "success": float(success),
                    "oracle_success": float(self.oracle_success),
                },
            },
        )
