from __future__ import annotations

from pathlib import Path

import pytest

from s2d_uav.prompts import TEMPLATE_NAMES, PromptCatalog


def test_release_templates_match_packaged_runtime_assets() -> None:
    catalog = PromptCatalog.load()
    release_root = Path("prompts")
    assert set(catalog.templates) == set(TEMPLATE_NAMES)
    for name in TEMPLATE_NAMES:
        assert release_root.joinpath(f"{name}.txt").read_text(encoding="utf-8") == (
            catalog.templates[name]
        )


def test_prompt_rendering_is_strict_and_protocol_aware() -> None:
    catalog = PromptCatalog.load("prompts")
    aerial = catalog.navigation_contract(
        "aerialvln",
        [
            "STOP",
            "MOVE_FORWARD",
            "TURN_LEFT",
            "TURN_RIGHT",
            "GO_UP",
            "GO_DOWN",
            "MOVE_LEFT",
            "MOVE_RIGHT",
        ],
    )
    assert "0:STOP" in aerial
    assert "straight-line distance" in aerial
    assert "requires STOP" in aerial
    with pytest.raises(ValueError, match="arguments mismatch"):
        catalog.render("grounding_query")


def test_landmark_template_exposes_region_and_five_dimensional_spatial_cue() -> None:
    catalog = PromptCatalog.load()
    prompt = catalog.render(
        "landmark",
        label="tower",
        x1="1.0",
        y1="2.0",
        x2="3.0",
        y2="4.0",
        sin_b="0.100",
        cos_b="0.995",
        range_norm="0.250",
        vertical_norm="0.020",
        box_scale="0.120",
    )
    assert "category=tower" in prompt
    assert "box_xyxy=[1.0,2.0,3.0,4.0]" in prompt
    assert all(
        field in prompt
        for field in ("sin_b", "cos_b", "range_norm", "vertical_norm", "box_scale")
    )
