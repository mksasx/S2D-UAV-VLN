from __future__ import annotations

import torch

from s2d_uav.models.geometry import landmark_spatial_codes


def test_spatial_code_uses_median_depth_and_normalized_box_area() -> None:
    depth = torch.full((1, 1, 10, 10), 4.0)
    boxes = torch.tensor([[[2.0, 2.0, 8.0, 8.0], [0.0, 0.0, 2.0, 2.0]]])
    mask = torch.tensor([[True, True]])
    intrinsics = torch.tensor([[[10.0, 0.0, 5.0], [0.0, 10.0, 5.0], [0.0, 0.0, 1.0]]])
    transform = torch.eye(4)[None]
    depth[:, :, :2, :2] = float("nan")
    codes, valid = landmark_spatial_codes(depth, boxes, mask, intrinsics, transform, 10.0)
    assert valid.tolist() == [[True, False]]
    assert torch.allclose(codes[0, 0, :4], torch.tensor([0.0, 1.0, 0.4, 0.0]), atol=1e-5)
    assert torch.allclose(codes[0, 0, 4], torch.tensor(0.6), atol=1e-5)
    assert codes[0, 1].eq(0).all()
