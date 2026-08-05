from __future__ import annotations

import torch


def landmark_spatial_codes(
    depth: torch.Tensor,
    boxes: torch.Tensor,
    proposal_mask: torch.Tensor,
    intrinsics: torch.Tensor,
    camera_to_body: torch.Tensor,
    sensor_range: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Implement Eq. (4) using median valid in-box aligned depth.

    Camera coordinates are x-right, y-down, z-forward. `camera_to_body` must map
    homogeneous camera points to the body axes used by the paper.
    """

    if depth.ndim != 4 or depth.shape[1] != 1:
        raise ValueError(f"depth must be [B,1,H,W], got {tuple(depth.shape)}")
    batch, _, height, width = depth.shape
    if boxes.shape[:2] != proposal_mask.shape or boxes.shape[-1] != 4:
        raise ValueError("boxes/mask shapes are inconsistent")
    codes = depth.new_zeros((*proposal_mask.shape, 5))
    valid_depth = torch.zeros_like(proposal_mask)
    for row in range(batch):
        for proposal in torch.where(proposal_mask[row])[0].tolist():
            x1, y1, x2, y2 = boxes[row, proposal]
            left = max(0, min(width - 1, int(torch.floor(x1).item())))
            right = max(left + 1, min(width, int(torch.ceil(x2).item())))
            top = max(0, min(height - 1, int(torch.floor(y1).item())))
            bottom = max(top + 1, min(height, int(torch.ceil(y2).item())))
            patch = depth[row, 0, top:bottom, left:right]
            usable = patch[torch.isfinite(patch) & (patch > 0)]
            if usable.numel() == 0:
                continue
            metric_depth = usable.median()
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            fx, fy = intrinsics[row, 0, 0], intrinsics[row, 1, 1]
            cx, cy = intrinsics[row, 0, 2], intrinsics[row, 1, 2]
            camera_point = torch.stack(
                [
                    (center_x - cx) * metric_depth / fx.clamp_min(1e-6),
                    (center_y - cy) * metric_depth / fy.clamp_min(1e-6),
                    metric_depth,
                    metric_depth.new_ones(()),
                ]
            )
            body_point = camera_to_body[row] @ camera_point
            xyz = body_point[:3]
            bearing = torch.atan2(xyz[0], xyz[2])
            area = ((x2 - x1).clamp_min(0) * (y2 - y1).clamp_min(0)) / (width * height)
            codes[row, proposal] = torch.stack(
                [
                    bearing.sin(),
                    bearing.cos(),
                    (xyz.norm() / sensor_range).clamp(0, 1),
                    (xyz[1] / sensor_range).clamp(-1, 1),
                    area.clamp_min(0).sqrt().clamp(0, 1),
                ]
            )
            valid_depth[row, proposal] = True
    return codes, valid_depth
