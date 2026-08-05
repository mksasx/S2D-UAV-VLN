from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..config import ProjectConfig
from .base import EnvObservation


def camera_intrinsics(
    image_size: tuple[int, int], horizontal_fov_degrees: float
) -> torch.Tensor:
    height, width = image_size
    focal = width / (2 * math.tan(math.radians(horizontal_fov_degrees) / 2))
    return torch.tensor(
        [
            [focal, 0.0, (width - 1) / 2],
            [0.0, focal, (height - 1) / 2],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )


def _rgb_tensor(value: Any, size: tuple[int, int], rgb_order: str) -> torch.Tensor:
    array = np.asarray(value)
    if array.ndim != 3 or array.shape[-1] not in {3, 4}:
        raise ValueError(f"Simulator RGB must be HWC with 3/4 channels, got {array.shape}")
    array = array[..., :3]
    if rgb_order == "bgr":
        array = array[..., ::-1]
    array = np.ascontiguousarray(array, dtype=np.float32)
    if array.max(initial=0) > 1.5:
        array /= 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    return F.interpolate(tensor[None], size=size, mode="bilinear", align_corners=False)[0]


def _depth_tensor(value: Any | None, size: tuple[int, int]) -> torch.Tensor:
    if value is None:
        return torch.full((1, *size), float("nan"))
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 3:
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"Simulator depth must be HW/HW1, got {array.shape}")
    tensor = torch.from_numpy(np.ascontiguousarray(array))[None, None]
    return F.interpolate(tensor, size=size, mode="nearest")[0]


def observation_from_payload(
    payload: dict[str, Any], config: ProjectConfig
) -> EnvObservation:
    simulator = config.evaluation.simulator
    rgb = _rgb_tensor(payload["rgb"], config.data.image_size, simulator.rgb_order)
    # Never back-project visualization/normalized depth as though it were meters.
    depth_value = payload.get("depth") if payload.get("depth_is_metric", True) else None
    depth = _depth_tensor(depth_value, config.data.image_size)
    intrinsics_value = payload.get("intrinsics")
    intrinsics = (
        torch.as_tensor(intrinsics_value, dtype=torch.float32)
        if intrinsics_value is not None
        else camera_intrinsics(config.data.image_size, simulator.camera_hfov_deg)
    )
    if intrinsics.shape != (3, 3):
        raise ValueError(f"Simulator intrinsics must be 3x3, got {tuple(intrinsics.shape)}")
    pose = torch.as_tensor(payload["pose"], dtype=torch.float32)
    if pose.shape != (4,):
        raise ValueError(f"Simulator pose must be [x,y,z,yaw], got {tuple(pose.shape)}")
    action_mask = payload.get("action_mask")
    return EnvObservation(
        rgb=rgb,
        depth=depth,
        pose=pose,
        instruction=str(payload["instruction"]),
        episode_id=str(payload["episode_id"]),
        distance_to_goal=float(payload["distance_to_goal"]),
        intrinsics=intrinsics,
        camera_to_body=torch.as_tensor(
            payload.get("camera_to_body", torch.eye(4)), dtype=torch.float32
        ),
        proposal_boxes=torch.zeros(0, 4),
        proposal_features=torch.zeros(0, config.data.proposal_dim),
        proposal_labels=[],
        frontier_positions=torch.zeros(0, 3),
        frontier_features=torch.zeros(0, config.data.proposal_dim),
        frontier_ids=[],
        action_mask=(
            torch.as_tensor(action_mask, dtype=torch.bool) if action_mask is not None else None
        ),
    )
