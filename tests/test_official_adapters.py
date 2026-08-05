from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from s2d_uav.envs.openfly import apply_openfly_action
from s2d_uav.perception import _oriented_boxes_to_xyxy


def test_openfly_kinematics_match_reference_action_ids() -> None:
    origin = np.zeros(4)
    assert np.allclose(apply_openfly_action(origin, 1), [3, 0, 0, 0])
    assert np.allclose(apply_openfly_action(origin, 8), [6, 0, 0, 0])
    assert np.allclose(apply_openfly_action(origin, 9), [9, 0, 0, 0])
    assert np.allclose(apply_openfly_action(origin, 6), [0, 3, 0, 0])
    assert math.isclose(apply_openfly_action(origin, 2)[3], math.radians(30))


def test_oriented_boxes_are_enclosed_before_depth_backprojection() -> None:
    boxes = torch.tensor([[10.0, 10.0, 4.0, 2.0, math.pi / 2]])
    converted = _oriented_boxes_to_xyxy(boxes)
    assert torch.allclose(converted, torch.tensor([[9.0, 8.0, 11.0, 12.0]]), atol=1e-5)


def test_xview_converter_emits_dota_quadrilaterals(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    for name in ("one.tif", "two.tif"):
        (images / name).write_bytes(b"test-image-placeholder")
    geojson = tmp_path / "annotations.geojson"
    geojson.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "properties": {
                            "image_id": name,
                            "type_id": 11,
                            "bounds_imcoords": "1,2,5,7",
                        }
                    }
                    for name in ("one.tif", "two.tif")
                ],
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "converted"
    subprocess.run(
        [
            sys.executable,
            "scripts/convert_xview_to_dota.py",
            "--geojson",
            str(geojson),
            "--images",
            str(images),
            "--output",
            str(output),
            "--val-fraction",
            "0.5",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    annotations = list(output.glob("*/annfiles/*.txt"))
    assert len(annotations) == 2
    assert all(
        path.read_text(encoding="utf-8").strip()
        == "1 2 5 2 5 7 1 7 fixed_wing_aircraft 0"
        for path in annotations
    )
